"""PROP-126 設計レビュー 1 巡の反映 (.venv、CPU 数分): 段 1 の線の床と誤って止まる確率 (R5)・守りとの重なり (B2)・f* (B4)。
入力は段 0 の分子 × seed の表 data/processed/p126/s0/rows.parquet (β″_abs = arm b2_abs、8 seed) と段 0 と同じ基準・群。学び直しはしない。
  (1) seed の床: 同じ腕 (β″_abs) の 8 seed を 4 本ずつ 2 組に分けた 35 通りの差の SD → 8 vs 8 は × 1/√2。
      量 = J-c1np・J-c1x・MM2-A の both 群の正味 (分子相当)、守り (θ = 1) を掛けた J-c1np の both 群、D3 の cell (C1・C2a・C2b)・
      C2b の合意して誤る分子の正味 (分子相当)・D3・D3_x2a (= 0.2·C1 + 0.3·C2b)
  (2) 分子の bootstrap の SE (効き目の型 2 通り): (A) both 群の分子ごとの損に比例して戻る (B) 守りと同じ形 (守り − C の分子ごとの差) を δ に縮める
  (3) 誤って止まる確率 P(観測 < 線 | 真の戻り δ) = Φ((線 − δ)/σ)、σ² = 床_8v8² + SE_分子(δ)²
  (4) 守り (θ = 1、全分子) の 4 群の戻り (J-c1np・J-c1x・MM2-A) と守りの後の both 群の残り
  (5) f* = 腕が v5 と並ぶ C1 の割合 (D(f) = f·ΔC1 + (1−f)·ΔC2 = 0)、ΔC1 = J-c1np / J の平均、ΔC2 = C2b / (C2a + C2b)/2
出力: experiments/evidence/p126-r5/r5.json (集計だけ)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p126_r5.py
"""
import itertools, json, os, sys, zlib

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p126_s0 as S0  # noqa: E402
import p124_s0 as S4  # noqa: E402
import p119_score as PS  # noqa: E402

PR = S0.PR
EV = os.path.join(ROOT, 'experiments/evidence/p126-r5')
NB, BSEED = 2000, 20261103
MM2A = S0.MM2A


def main():
    os.makedirs(EV, exist_ok=True)
    C = pd.read_parquet(os.path.join(PR, 'p126/s0/rows.parquet'))
    C = C[C.arm == 'b2_abs'].copy()
    seeds = sorted(C.seed.unique()); assert len(seeds) == 8, seeds
    C['rr_c'] = S0.cap_rr(C.r_c); C['rr_g'] = S0.cap_rr(C['g_1'])
    FL = S0.load_lanes()
    MI = {l: S0.mol_info(F) for l, F in FL.items()}
    B = S4.bases()
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet')); S1['molecule_id'] = S1.molecule_id.astype(str)
    S0.NS = 8

    # 分子 (lane, molecule_id) × seed の RR の行列 (C と守り)
    W = {col: C.pivot_table(index=['lane', 'molecule_id'], columns='seed', values=col) for col in ('rr_c', 'rr_g')}
    for w in W.values():
        assert w.notna().all().all(), '欠けた seed'

    # 量の定義 = (lane, molecule_id) の集合と基準と単位
    def jset(l, g=None, base='v5jp'):
        b = B[(l, base)]
        mi = MI[l]
        ids = [m for m in b.index if m in mi.index and (g is None or mi.loc[m, 'g4'] == g)]
        idx = pd.MultiIndex.from_tuples([(l, m) for m in ids])
        idx = idx[idx.isin(W['rr_c'].index)]
        return idx, b.reindex([m for _, m in idx]).values

    sets = {}
    sets['jc1np_both'] = jset('j_c1np', 'both')
    sets['jc1np_all'] = jset('j_c1np')
    sets['jc1x_both'] = jset('j_c1x', 'both')
    sets['jc1x_all'] = jset('j_c1x')
    ib, bb = [], []
    for l in MM2A:
        i, b = jset(l, 'both', 'v5'); ib.append(i); bb.append(b)
    sets['mm2a_both'] = (ib[0].append(ib[1:]), np.concatenate(bb))
    cells = {}
    for c in ('C1', 'C2a', 'C2b'):
        s = S1[PS.cell_mask(S1, c)]
        idx = pd.MultiIndex.from_arrays([s.lane.values, s.molecule_id.values])
        keep = idx.isin(W['rr_c'].index); assert keep.all(), (c, '表に無い分子', (~keep).sum())
        cells[c] = (idx, s.base.values)
        aw = np.array([bool(MI[l].loc[m, 'agree_wrong']) if m in MI[l].index else False for l, m in idx])
        if c == 'C2b':
            sets['c2b_agree_wrong'] = (idx[aw], s.base.values[aw])
    n_cell = {c: len(v[0]) for c, v in cells.items()}

    def qsum(key, col, S):
        idx, base = sets[key]
        return float((W[col].loc[idx, S].mean(axis=1).values - base).sum())

    def cmean(c, col, S):
        idx, base = cells[c]
        return float((W[col].loc[idx, S].mean(axis=1).values - base).mean())

    def d3(col, S, x2a=False):
        m = {c: cmean(c, col, S) for c in cells}
        return 0.2 * m['C1'] + (0 if x2a else 0.3 * m['C2a']) + 0.3 * m['C2b']

    Q = {f'{k}|{col}': (lambda S, k=k, col=col: qsum(k, col, S)) for k in sets for col in ('rr_c', 'rr_g')}
    for c in cells:
        for col in ('rr_c', 'rr_g'):
            Q[f'cell_{c}|{col}'] = lambda S, c=c, col=col: cmean(c, col, S)
    for col in ('rr_c', 'rr_g'):
        Q[f'D3|{col}'] = lambda S, col=col: d3(col, S)
        Q[f'D3_x2a|{col}'] = lambda S, col=col: d3(col, S, True)

    # (1) seed の床
    splits = [s for s in itertools.combinations(seeds, 4) if seeds[0] in s]
    assert len(splits) == 35
    floor = {}
    full = {k: f(seeds) for k, f in Q.items()}
    for k, f in Q.items():
        d = np.array([f(list(a)) - f([x for x in seeds if x not in a]) for a in splits])
        floor[k] = dict(full=full[k], sd_4v4=float(d.std(ddof=1)), floor_8v8=float(d.std(ddof=1) / np.sqrt(2)), max_abs_4v4=float(np.abs(d).max()))

    # (2) 分子の bootstrap の SE (J-c1np の both 群)
    rng = np.random.default_rng(BSEED)
    idx, base = sets['jc1np_both']
    D1 = W['rr_c'].loc[idx].values - base[:, None]            # 分子 × seed の d1
    L = np.minimum(D1, 0).mean(axis=1)                         # 分子ごとの損 (seed の平均)
    Gd = (W['rr_g'].loc[idx].values - W['rr_c'].loc[idx].values).mean(axis=1)   # 守り − C
    n = len(L)
    bi = rng.integers(0, n, (NB, n))
    se_unit = dict(A_per_loss=float((-L)[bi].sum(axis=1).std() / (-L).sum()),     # δ = 1 分子相当あたりの SE (比例)
                   B_guard=float(Gd[bi].sum(axis=1).std() / Gd.sum()))
    fl = floor['jc1np_both|rr_c']['floor_8v8']; flg = floor['jc1np_both|rr_g']['floor_8v8']
    lines = {'G1_3.3': 3.3, 'G1_2floor': 2 * fl}
    deltas = [1.0, 2.0, 3.3, 5.0, 8.0]
    pstop = {}
    for tmpl, u in se_unit.items():
        for lk, Lv in lines.items():
            pstop[f'{tmpl}|{lk}'] = {str(dv): float(norm.cdf((Lv - dv) / np.sqrt(fl ** 2 + (u * dv) ** 2))) for dv in deltas}
    # G1′ (守りを掛けた腕どうし): 守りの後の both 群の残りに対し
    resid = -floor['jc1np_both|rr_g']['full']
    lines_p = {'G1p_2floor': 2 * flg, 'G1p_half_resid': resid / 2}
    pstop_p = {}
    for lk, Lv in lines_p.items():
        pstop_p[f'A_per_loss|{lk}'] = {str(dv): float(norm.cdf((Lv - dv) / np.sqrt(flg ** 2 + (se_unit['A_per_loss'] * dv) ** 2)))
                                       for dv in [0.5, 1.0, 1.5, 2.0, 3.0]}

    # (4) 守りの 4 群の戻り (全分子、8 seed)
    def four(l, base):
        b = B[(l, base)]; mi = MI[l]
        idx = pd.MultiIndex.from_tuples([(l, m) for m in b.index if m in mi.index])
        idx = idx[idx.isin(W['rr_c'].index)]
        g = mi.reindex([m for _, m in idx]).g4.values
        dc = W['rr_c'].loc[idx].mean(axis=1).values - b.reindex([m for _, m in idx]).values
        dg = W['rr_g'].loc[idx].mean(axis=1).values - b.reindex([m for _, m in idx]).values
        return {gg: dict(n=int((g == gg).sum()), net_C=float(dc[g == gg].sum()), net_guard=float(dg[g == gg].sum()),
                         back=float((dg - dc)[g == gg].sum())) for gg in S0.G4}
    guard4 = {l: four(l, 'v5jp') for l in ('j_c1np', 'j_c1x')}
    gm = [four(l, 'v5') for l in MM2A]
    guard4['mm2a'] = {gg: {k: (sum(x[gg][k] for x in gm)) for k in ('n', 'net_C', 'net_guard', 'back')} for gg in S0.G4}

    # (5) f* (全分子・読む半分)
    half = lambda m: zlib.crc32(str(m).encode()) % 2

    def deltas_vs_base(col, hs):
        o = {}
        for c in cells:
            idx_, b_ = cells[c]
            k = np.array([half(m) in hs for _, m in idx_])
            o[c] = float((W[col].loc[idx_[k]].mean(axis=1).values - b_[k]).mean())
        for l, key in (('j_c1np', 'jc1np_all'), ('j_c1x', 'jc1x_all')):
            idx_, b_ = sets[key]
            k = np.array([half(m) in hs for _, m in idx_])
            o[l] = float((W[col].loc[idx_[k]].mean(axis=1).values - b_[k]).mean())
        return o

    def fstar(dc1, dc2):
        if dc1 >= 0:
            return 1.0
        if dc2 <= 0:
            return 0.0
        return float(dc2 / (dc2 - dc1))
    fs = {}
    for arm, col in (('b2_abs', 'rr_c'), ('b2_abs_guard', 'rr_g')):
        for hl, hs in (('all', (0, 1)), ('read', (1,))):
            o = deltas_vs_base(col, hs)
            jm = (o['j_c1np'] + o['j_c1x']) / 2
            c2m = (o['C2a'] + o['C2b']) / 2
            fs[f'{arm}|{hl}'] = dict(d=o, fstar={'c1np|c2b': fstar(o['j_c1np'], o['C2b']), 'c1np|c2mean': fstar(o['j_c1np'], c2m),
                                                 'jmean|c2b': fstar(jm, o['C2b']), 'jmean|c2mean': fstar(jm, c2m)})
    # 検算: 全分子の β″_abs − v5_J−′ (J-c1np) が p124 の −0.110 と合う
    chk = fs['b2_abs|all']['d']['j_c1np']
    assert abs(chk - (-0.110)) < 0.002, ('J-c1np の β″_abs − v5_J−′ が p124 と違う', chk)
    assert abs(guard4['j_c1np']['both']['net_C'] - (-11.1)) < 0.1, guard4['j_c1np']['both']

    out = dict(inputs='data/processed/p126/s0/rows.parquet (b2_abs, 8 seed) + p126_s0 の基準・群', n_cell=n_cell,
               n_sets={k: int(len(v[0])) for k, v in sets.items()}, floor=floor, se_unit_mol_boot=se_unit,
               lines=lines, pstop_G1=pstop, guard_resid_both=resid, lines_G1p=lines_p, pstop_G1p=pstop_p,
               guard_four=guard4, fstar=fs, check_jc1np=chk,
               note='床は同じ腕の seed の差だけ (列の違う腕どうしの仕様の揺れを含まない → 下限)。P(止まる) は正規近似')
    json.dump(out, open(os.path.join(EV, 'r5.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    show = ['jc1np_both|rr_c', 'jc1np_both|rr_g', 'jc1x_both|rr_c', 'mm2a_both|rr_c', 'c2b_agree_wrong|rr_c', 'cell_C2b|rr_c',
            'cell_C2a|rr_c', 'cell_C1|rr_c', 'D3|rr_c', 'D3_x2a|rr_c', 'jc1np_all|rr_c']
    for k in show:
        print(k, {a: round(b, 4) for a, b in floor[k].items()})
    print('se_unit', se_unit); print('lines', lines); print(json.dumps(pstop, indent=0)); print('resid', resid, lines_p, pstop_p)
    print(json.dumps(guard4, indent=0)); print(json.dumps(fs, indent=0))


if __name__ == '__main__':
    main()
