"""PROP-127 設計レビュー 1 巡の反映 (B4、.venv、CPU 数分、学び直しなし): 第 2 段の読み方 (論点 7) の材料。

入力は PROP-126 段 0 の分子 × seed の表 (data/processed/p126/s0/rows.parquet の b2_abs、8 seed、守り θ = 1 は g_1) と
同じ基準 (J = v5_J−′ = p124_s0.bases の v5jp、9 lane の cell = p119/s1_per_mol_final の base = v5)。腕 = β″_abs + 守り (rr_g の seed 平均)。
  (1) f* (腕が v5 と並ぶ C1 の割合) の塊 bootstrap CI: 2 層 (C1 と C2b だけ、PROP-126 r5 の定義) を読む半分・全分子で。
      塊 = C2a・C2b は p114_map の cl (s1 の cl 列)、J-c1np・J-c1x は正解の SMILES の Morgan2 Tanimoto ≥ 0.85 の連結 (p110_panel.clusters、
      正解の行が無い分子は 1 分子で 1 塊)。層ごとに独立に塊を引き、同じ引きを腕どうしで共有 (paired)
  (2) test の割合に直した f*_test(f3, r) = (1 − f3)·ΔC2(r) / (ΔC2(r) − ΔC1)、ΔC2(r) = r·ΔC2a + (1 − r)·ΔC2b、
      f3 (C3 の割合、差 0) ∈ {0.1, 0.2, 0.3} × r (C2 のうち C2a の割合) ∈ {0, 0.2, 0.5, 0.8} × ΔC1 ∈ {J-c1np, J の平均} の点と CI
  (3) D(f) = f·ΔC1 + (1 − f3 − f)·ΔC2(r) を f ∈ {0.10, 0.17, C1 の上側 = 0.17 / (1 − q)} で (対 v5、test の分子あたり)
  (4) PROP-014 の w と C の系列の C1 の定義の差: C1 (正解の構造が train にある) の分子のうち、正解の lib
      (同極性・中性質量 ±10 ppm の train の参照との照合の最大、p117 の特徴、参照なしは 0) が 0.194 未満の割合 q
      (PROP-014 の w はこの分子を c2 側に数える → C1 の割合 ≈ w / (1 − q))。J-c1np・J-c1x・MM2-A の C1 で
出力: experiments/evidence/p127-r1/r1.json (集計だけ。分子ごとの表は書かない)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p127_r1.py
"""
from __future__ import annotations

import json
import os
import sys
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p119_score as PS  # noqa: E402
import p124_s0 as S4  # noqa: E402

PR = S4.PR
EV = os.path.join(ROOT, 'experiments/evidence/p127-r1')
NB, BSEED = 4000, 20261103
TH_W = 0.194                     # PROP-014 の θ (正解の lib_max ≥ θ を class 1 とした)
W_PT, W_HI = 0.10, 0.17          # PROP-014 の w の点と上側 (doc §1 の前提条件表)
F3S, RS = (0.1, 0.2, 0.3), (0.0, 0.2, 0.5, 0.8)
JPATH = {'j_c1np': os.path.join(PR, 'p122/featc/j_c1np.parquet'), 'j_c1x': os.path.join(PR, 'p123/featc/j_c1x.parquet')}
MM2A = ['mm2a_0', 'mm2a_1', 'mm2a_2']


def cap_rr(pos):
    pos = np.asarray(pos, float)
    return np.where((pos >= 1) & (pos <= 25), 1.0 / np.maximum(pos, 1), 0.0)


def half(m):
    return zlib.crc32(str(m).encode()) % 2


def j_clusters(l, mids):
    from p110_panel import clusters
    F = pd.read_parquet(JPATH[l], columns=['molecule_id', 'y', 'smiles', 'mkey'])
    F['molecule_id'] = F.molecule_id.astype(str)
    Y = F[F.y].drop_duplicates('molecule_id').set_index('molecule_id')
    have = [m for m in mids if m in Y.index]
    root, n_edge = clusters(Y.loc[have, 'mkey'].tolist(), Y.loc[have, 'smiles'].tolist(), Y.loc[have, 'mkey'].tolist())
    cl = {m: f'{l}_{r}' for m, r in zip(have, root)}
    miss = [m for m in mids if m not in cl]
    for m in miss:
        cl[m] = f'{l}_solo_{m}'
    return cl, dict(n=len(mids), n_cl=len(set(cl.values())), no_truth_row=len(miss), n_edge=int(n_edge))


class Boot:
    """塊の bootstrap: 塊ごとの和と数 (腕の間で同じ引きを共有)"""
    def __init__(self, groups, seed):
        self.u, self.inv = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
        self.idx = np.random.default_rng(seed).integers(0, len(self.u), (NB, len(self.u)))
        self.c = np.bincount(self.inv, minlength=len(self.u)).astype(float)

    def mean(self, d):
        s = np.bincount(self.inv, weights=np.asarray(d, float), minlength=len(self.u))
        return s[self.idx].sum(-1) / self.c[self.idx].sum(-1)


def ci(b):
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def fstar(dc1, dc2, scale=1.0):
    dc1, dc2 = np.asarray(dc1, float), np.asarray(dc2, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        f = scale * dc2 / (dc2 - dc1)
    f = np.where(dc1 >= 0, scale, np.where(dc2 <= 0, 0.0, f))
    return f


def main():
    os.makedirs(EV, exist_ok=True)
    R = pd.read_parquet(os.path.join(PR, 'p126/s0/rows.parquet'))
    R = R[R.arm == 'b2_abs']
    assert R.seed.nunique() == 8, R.seed.unique()
    g = R.assign(rr=cap_rr(R['g_1'].values)).groupby(['lane', 'molecule_id']).rr.mean()
    c = R.assign(rr=cap_rr(R.r_c.values)).groupby(['lane', 'molecule_id']).rr.mean()
    out = compute(g, c, check=True)
    out.pop('_L')
    json.dump(out, open(os.path.join(EV, 'r1.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    show(out)


def compute(g, c, check=False, inputs=None):
    """g・c: (lane, molecule_id) の Series (守り込みの RR・C の RR)。J の分子は c の index に居る分子。check = PROP-126 の値の検算"""
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'))
    S1['molecule_id'] = S1.molecule_id.astype(str)
    B = S4.bases()

    # 層ごとの (分子の Δ (守り込み − v5)、Δ (C − v5)、塊、半分)
    L = {}
    for cl_ in ('C2a', 'C2b', 'C1'):
        s = S1[PS.cell_mask(S1, cl_)]
        key = list(zip(s.lane, s.molecule_id))
        gv, cv = g.reindex(key).values, c.reindex(key).values
        assert not np.isnan(gv).any() and not np.isnan(cv).any(), (cl_, 'RR が無い分子')
        L[cl_] = pd.DataFrame(dict(m=s.molecule_id.values, dg=gv - s.base.values, dc=cv - s.base.values, cl=s.cl.values.astype(str),
                                   h=[half(m) for m in s.molecule_id]))
    cl_info = {}
    for l in ('j_c1np', 'j_c1x'):
        b = B[(l, 'v5jp')]
        b = b[b.index.isin(set(c.loc[l].index))]
        key = [(l, m) for m in b.index]
        gv, cv = g.reindex(key).values, c.reindex(key).values
        assert not np.isnan(gv).any()
        cl, cl_info[l] = j_clusters(l, list(b.index))
        L[l] = pd.DataFrame(dict(m=b.index.values, dg=gv - b.values, dc=cv - b.values, cl=[cl[m] for m in b.index],
                                 h=[half(m) for m in b.index]))
    # 検算: PROP-126 の値 (守り込み − v5_J−′ の J-c1np 読む半分 −0.0827、C2b 読む半分 +0.0401: reviewer の再計算)
    chk = dict(jc1np_read=float(L['j_c1np'][L['j_c1np'].h == 1].dg.mean()), c2b_read=float(L['C2b'][L['C2b'].h == 1].dg.mean()))
    if check:
        assert abs(chk['jc1np_read'] - (-0.0827)) < 0.001 and abs(chk['c2b_read'] - 0.0401) < 0.001, chk

    out = dict(inputs=inputs or 'data/processed/p126/s0/rows.parquet (b2_abs 8 seed、g_1 = 守り θ = 1) − v5 (J は v5_J−′)', nb=NB, bseed=BSEED,
               clusters=dict(cl_info, note='C2a・C2b・C1 は s1 の cl (p114_map)、J は正解の SMILES の Tanimoto ≥ 0.85 の連結'), check=chk)
    res = {}
    for hl, hs in (('read', (1,)), ('all', (0, 1))):
        bd = {}
        pt = {}
        for i, (k, D) in enumerate(L.items()):
            x = D[D.h.isin(hs)]
            bt = Boot(x.cl.values, BSEED + i)
            bd[k] = dict(dg=bt.mean(x.dg.values), dc=bt.mean(x.dc.values))
            pt[k] = dict(dg=float(x.dg.mean()), dc=float(x.dc.mean()), n=int(len(x)), n_cl=int(len(set(x.cl))),
                         dg_ci=ci(bd[k]['dg']), dc_ci=ci(bd[k]['dc']))
        r = dict(layer=pt)
        for arm in ('dg', 'dc'):
            c1 = {'c1np': (pt['j_c1np'][arm], bd['j_c1np'][arm]),
                  'jmean': ((pt['j_c1np'][arm] + pt['j_c1x'][arm]) / 2, (bd['j_c1np'][arm] + bd['j_c1x'][arm]) / 2)}
            a = {}
            for cn, (p1, b1) in c1.items():
                # (1) 2 層 (C1 と C2b)
                a[f'two_layer|{cn}|c2b'] = dict(pt=float(fstar(p1, pt['C2b'][arm])), ci=ci(fstar(b1, bd['C2b'][arm])))
                # (2) test の割合
                for f3 in F3S:
                    for rr in RS:
                        p2 = rr * pt['C2a'][arm] + (1 - rr) * pt['C2b'][arm]
                        b2 = rr * bd['C2a'][arm] + (1 - rr) * bd['C2b'][arm]
                        a[f'test|{cn}|f3={f3}|r={rr}'] = dict(pt=float(fstar(p1, p2, 1 - f3)), ci=ci(fstar(b1, b2, 1 - f3)))
            r[f'fstar_{arm}'] = a
        res[hl] = r
    # (4) 定義の差 q
    q = {}
    for l in ('j_c1np', 'j_c1x'):
        F = pd.read_parquet(JPATH[l], columns=['molecule_id', 'y', 'lib'])
        F['molecule_id'] = F.molecule_id.astype(str)
        mids = set(L[l].m)
        t = F[F.y & F.molecule_id.isin(mids)].groupby('molecule_id').lib.max()
        q[l] = dict(n=len(mids), n_truth_row=int(len(t)), q_lt=float((t.fillna(0) < TH_W).mean()), q_zero=float((t.fillna(0) <= 0).mean()),
                    truth_lib_q=[float(x) for x in np.percentile(t.fillna(0), [10, 25, 50])])
    mm = []
    s = S1[PS.cell_mask(S1, 'C1')]
    for l in MM2A:
        F = pd.read_parquet(os.path.join(PR, 'p120/feat', f'{l}.parquet'), columns=['molecule_id', 'y', 'lib'])
        F['molecule_id'] = F.molecule_id.astype(str)
        mids = set(s.molecule_id[s.lane == l])
        t = F[F.y & F.molecule_id.isin(mids)].groupby('molecule_id').lib.max()
        mm.append((len(mids), t))
    tt = pd.concat([t for _, t in mm])
    q['mm2a_C1'] = dict(n=int(sum(n for n, _ in mm)), n_truth_row=int(len(tt)), q_lt=float((tt.fillna(0) < TH_W).mean()),
                        q_zero=float((tt.fillna(0) <= 0).mean()), truth_lib_q=[float(x) for x in np.percentile(tt.fillna(0), [10, 25, 50])])
    qnp = max(q['j_c1np']['q_lt'], q['j_c1x']['q_lt'])
    c1_hi = W_HI / (1 - qnp)
    out['def_gap'] = dict(theta=TH_W, q=q, q_np_max=qnp, c1_frac_point=W_PT / (1 - qnp), c1_frac_hi=c1_hi,
                          note='q = 正解の構造が train にあるが同極性・±10 ppm の参照との照合 < 0.194 の割合 (PROP-014 は c2 側)。'
                               '正解の行が集合に無い分子は数えない (J はほぼ全分子に行がある)。lib は p117 の特徴 (PROP-014 の lib_cos とは版が違う近似)')
    # (3) D(f) (守り込み − v5、test の分子あたり)
    dtab = {}
    for hl in ('read', 'all'):
        pt = res[hl]['layer']
        for cn in ('c1np', 'jmean'):
            p1 = pt['j_c1np']['dg'] if cn == 'c1np' else (pt['j_c1np']['dg'] + pt['j_c1x']['dg']) / 2
            for f3 in F3S:
                for rr in RS:
                    p2 = rr * pt['C2a']['dg'] + (1 - rr) * pt['C2b']['dg']
                    dtab[f'{hl}|{cn}|f3={f3}|r={rr}'] = {f'f={f:.3f}': float(f * p1 + (1 - f3 - f) * p2) for f in (W_PT, W_HI, c1_hi)}
    out['D_of_f'] = dtab
    out['res'] = res
    # (B) の線: f* の CI 下端 (表の最も厳しい組) > C1 の割合の上側
    lo_tab = {}
    for hl in ('read', 'all'):
        a = res[hl]['fstar_dg']
        lo_tab[hl] = {k: v['ci'][0] for k, v in a.items() if k.startswith('test|')}
    strict = {hl: min(v.items(), key=lambda kv: kv[1]) for hl, v in lo_tab.items()}
    out['line_B'] = dict(rule='f* の CI 下端 (test の割合、表の最も厳しい組) > C1 の割合の上側 (w の上側 0.17 / (1 − q))',
                         c1_hi=c1_hi, strictest={hl: dict(cell=k, lo=v, holds=bool(v > c1_hi)) for hl, (k, v) in strict.items()},
                         grid_lo=lo_tab,
                         holds_cells_read=int(sum(v > c1_hi for v in lo_tab['read'].values())), n_cells=len(lo_tab['read']))
    out['_L'] = L
    return out


def show(out):
    out.pop('_L', None)
    chk, cl_info, res, dtab = out['check'], out['clusters'], out['res'], out['D_of_f']
    # 表示
    print('check', chk, 'clusters', cl_info)
    for hl in ('read', 'all'):
        print(f'--- {hl}')
        for k, v in res[hl]['layer'].items():
            print(f'  {k:7s} n {v["n"]:4d} cl {v["n_cl"]:4d}  守り込み−v5 {v["dg"]:+.4f} {np.round(v["dg_ci"], 4)}  C−v5 {v["dc"]:+.4f}')
        for k, v in res[hl]['fstar_dg'].items():
            if k.startswith('two') or ('f3=0.2' in k) or ('f3=0.3' in k and 'r=0.2' in k):
                print(f'  {k:32s} {v["pt"]:.3f} [{v["ci"][0]:.3f}, {v["ci"][1]:.3f}]')
    print('def_gap', json.dumps(out['def_gap'], ensure_ascii=False, default=float))
    print('line_B', json.dumps({k: v for k, v in out['line_B'].items() if k != 'grid_lo'}, ensure_ascii=False, default=float))
    for k in ('read|c1np|f3=0.2|r=0.5', 'read|jmean|f3=0.2|r=0.5', 'all|c1np|f3=0.2|r=0.5', 'read|c1np|f3=0.3|r=0.2'):
        print('D(f)', k, {a: round(b, 4) for a, b in dtab[k].items()})


if __name__ == '__main__':
    main()
