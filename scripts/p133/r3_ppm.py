"""PROP-133 段 1 の後段 ③ (.venv_fwd、CPU 数分): 天然物型の非 timsTOF の試す問いの e1 の 2 列 (mass_ppm・mass_ppm_rank) を、
enveda-180 の試す問いの前駆体の誤差で引き直して書き換える (論点 7、腕 X = D_T + ③)。

規則 (値の前に固定、EV1・H・守り・enveda-180 の行は書き換えない):
  対象 = panel hx の kind ∈ {c1q, c1s, c2a, c2b} ∧ 問いの spectrum が全部 timsTOF でない (K5 (a) を選び直し後の panel で数え直した 5,455 問い、p133/k5/resel/hx_ppm.parquet の tims。
         11-09: 旧の p133/k5/hx_ppm.parquet (6,221) は選び直し前の panel で、足した 667 問いが入っていなかった)
  引く分布 = kind ∈ {e180c1, e180c2b} (enveda-180 の試す問い、全部 timsTOF) の問いの誤差 mDa = ppm × 単同位体質量 / 1000
  生成器 = g2 (p133-g3b): 対象の問いの極性 (pos / neg / mix) × 質量の bin (0・250・350・450・600・5000 Da、正解の単同位体質量) の
           セルから mDa を 1 つ引く。セルの単位が MIN_CELL (20) 未満なら同じ極性の全質量、それも空なら全部から
           (g3b の g2 は空のときだけ同じ極性へ。pos の 450-600 Da が 2 単位しかなく 516 問いが 2 つの値になるので線を足した、値を見る前に決めた)。乱数 = default_rng(crc32(f'{問い}#p133r3'))
  新しい誤差 ppm′ = mDa / 1000 / 質量 × 1e6、ずらし δ = ppm′ − 今の誤差 ppm (K5 (a) の式 = (質量 − target) / 質量 × 1e6)
  書き換え = 注入の rec の窓の全候補の mass_ppm に δ を足し、mass_ppm_rank を |ppm| の順で割り直す (p111_ppm.shift_window、K5 (c) で
           本物の前駆体のずらしを再現すると確かめた式) → 表の行 (ok の印) へ delta_tab と同じ対応で写す
  確かめ: 書き換え前の表の 2 列 = rec の M の 2 列 (ビット)・正解の候補の rec の mass_ppm と K5 (a) の ppm の差 (符号の向き)
出力: <dir>/feat/hx_r3.parquet (git 外、表 <dir>/feat/hx.parquet と同じ行の順: molecule_id・key・e1__mass_ppm・e1__mass_ppm_rank・r3)
      experiments/evidence/p133-s1/r3.json (smoke は <dir> の evidence 名を変える)
usage: scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p133/r3_ppm.py [--dir p133] [--ev experiments/evidence/p133-s1/r3.json]
"""
import argparse, glob, json, os, pickle, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
NAT = ('c1q', 'c1s', 'c2a', 'c2b'); SRC = ('e180c1', 'e180c2b')
MB = [0, 250, 350, 450, 600, 5000]
MIN_CELL = 20
N_TARGET_PANEL = 5455


def shift_window(M, jp, jr, delta):
    """scripts/p111_ppm.py:55 の写し (import が重いので、z_k5bc.py と同じ)。窓の全候補の mass_ppm に delta を足し、mass_ppm_rank を |ppm'| の順で割り直す"""
    M = M.copy()
    M[:, jp] = M[:, jp] + delta
    n = len(M)
    if n > 1:
        a = np.round(np.abs(M[:, jp].astype(np.float64)), 4)
        o = np.lexsort((M[:, jr], a))
        rk = np.empty(n, np.float32); rk[o] = np.arange(n) / (n - 1)
        M[:, jr] = rk
    return M


def summ(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), median=round(float(np.median(x)), 3), q05_25_75_95=[round(float(v), 3) for v in np.quantile(x, [.05, .25, .75, .95])],
                frac_abs_lt005=round(float((np.abs(x) < 0.05).mean()), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='p133')
    ap.add_argument('--ev', default='experiments/evidence/p133-s1/r3.json')
    a = ap.parse_args()
    D = os.path.join(PR, a.dir)
    out = os.path.join(D, 'feat', 'hx_r3.parquet')
    assert not os.path.exists(out), f'{out} が既にある'
    Q = pd.read_parquet(os.path.join(PR, 'p133/k5/resel/hx_ppm.parquet'))
    Q.index = Q.index.astype(str)
    _pm = pd.read_parquet(os.path.join(PR, 'p133/hx/panel/meta.parquet'), columns=['molecule_id', 'kind']); _pm['molecule_id'] = _pm.molecule_id.astype(str)
    assert set(Q.index) == set(_pm.molecule_id), ('K5 (a) の表と今の panel の問いが違う', len(set(_pm.molecule_id) - set(Q.index)), len(set(Q.index) - set(_pm.molecule_id)))
    tg = Q[Q.kind.isin(NAT) & ~Q.tims.astype(bool)]
    assert len(tg) == N_TARGET_PANEL, (len(tg), 'K5 (a) の対象の数と違う')
    S = Q[Q.kind.isin(SRC)]
    assert S.tims.astype(bool).all() and np.isfinite(S.ppm).all() and (S.ppm.abs() < 10).all()
    S = S.assign(mda=S.ppm * S.mono / 1000.0)
    S['b'] = np.searchsorted(MB, S.mono.values, 'right') - 1
    cell = {(p, b): g.mda.values for (p, b), g in S.groupby(['pol', 'b'])}
    bypol = {p: g.mda.values for p, g in S.groupby('pol')}
    allm = S.mda.values
    HM = pd.read_parquet(os.path.join(PR, 'p133/hx/panel/meta.parquet'), columns=['molecule_id', 'key']); HM['molecule_id'] = HM.molecule_id.astype(str)
    tkey = dict(zip(HM.molecule_id, HM.key))
    T = pd.read_parquet(os.path.join(D, 'feat', 'hx.parquet'), columns=['molecule_id', 'key', 'e1_ok', 'y', 'e1__mass_ppm', 'e1__mass_ppm_rank'])
    T['molecule_id'] = T.molecule_id.astype(str)
    fs = sorted(glob.glob(os.path.join(D, 'hfeat', 'hx_up1', 'c*of*.pkl')))
    assert fs, '注入の出力が無い'
    n = int(os.path.basename(fs[0]).split('of')[1].split('.')[0]); assert len(fs) == n, ('chunk が揃っていない', len(fs), n)
    newp = T.e1__mass_ppm.values.astype(np.float32).copy(); newr = T.e1__mass_ppm_rank.values.astype(np.float32).copy()
    flag = np.zeros(len(T), bool)
    idx = T.groupby('molecule_id', sort=False).indices
    tset = set(tg.index)
    st = dict(q_target_in_table=0, q_rewritten=0, rows_rewritten=0, fallback_pol=0, fallback_all=0, identity_bad=0,
              truth_in_rec=0, truth_ppm_absdiff=[], delta=[], ppm_before=[], ppm_after=[], truth_rank_before=[], truth_rank_after=[],
              cell_n={f'{p}:{MB[b]}-{MB[b + 1]}': int(len(v)) for (p, b), v in cell.items()})
    by_cell = {}
    cols = None
    for f in fs:
        d = pickle.load(open(f, 'rb'))
        cols = cols or d['meta']['cols']; assert d['meta']['cols'] == cols
        jp, jr = cols.index('mass_ppm'), cols.index('mass_ppm_rank')
        for q, r in d['rec'].items():
            if q not in tset or q not in idx:
                continue
            st['q_target_in_table'] += 1
            ok = np.asarray(r['ok'], bool); ii = idx[q]; M = np.asarray(r['M'])
            assert len(ok) == len(ii) and int(ok.sum()) == M.shape[0], (q, len(ok), len(ii), M.shape)
            jj = ii[ok]
            if not len(jj):
                continue
            # 書き換え前の表の 2 列 = rec の M (delta_tab が写した値そのもの)
            same = np.array_equal(newp[jj], M[:, jp].astype(np.float32), equal_nan=True) and np.array_equal(newr[jj], M[:, jr].astype(np.float32), equal_nan=True)
            st['identity_bad'] += int(not same)
            qq = tg.loc[q]
            b = int(np.searchsorted(MB, qq.mono, 'right') - 1)
            pool = cell.get((qq.pol, b))
            if pool is None or len(pool) < MIN_CELL:
                pool = bypol.get(qq.pol); st['fallback_pol'] += 1
                if pool is None or not len(pool):
                    pool = allm; st['fallback_all'] += 1
            rng = np.random.default_rng(zlib.crc32(f'{q}#p133r3'.encode()))
            mda = float(pool[rng.integers(len(pool))])
            ppm2 = mda / 1000.0 / float(qq.mono) * 1e6
            delta = ppm2 - float(qq.ppm)
            M2 = shift_window(M.astype(np.float32), jp, jr, np.float32(delta))
            ks = list(r['key']); tk = tkey[q]
            if tk in ks:
                i = ks.index(tk)
                st['truth_in_rec'] += 1; st['truth_ppm_absdiff'].append(abs(float(M[i, jp]) - float(qq.ppm)))
                st['ppm_before'].append(float(M[i, jp])); st['ppm_after'].append(float(M2[i, jp]))
                st['truth_rank_before'].append(float(M[i, jr])); st['truth_rank_after'].append(float(M2[i, jr]))
            st['delta'].append(delta)
            newp[jj] = M2[:, jp]; newr[jj] = M2[:, jr]; flag[jj] = True
            st['q_rewritten'] += 1; st['rows_rewritten'] += int(len(jj))
            k = f'{qq.pol}:{MB[b]}-{MB[b + 1]}'; by_cell[k] = by_cell.get(k, 0) + 1
    assert st['identity_bad'] == 0, ('書き換え前の表の 2 列が rec と違う', st['identity_bad'])
    assert st['q_rewritten'] > 0 and flag.any(), '書き換えた問いが 0 (配線切れ)'
    ad = np.asarray(st['truth_ppm_absdiff'])
    assert len(ad) and np.median(ad) < 0.05, ('正解の rec の mass_ppm と K5 (a) の ppm の向き・式が違う', float(np.median(ad)) if len(ad) else None)
    # 対象でない問いの行は 1 bit も変えない
    keep = ~flag
    assert np.array_equal(newp[keep], T.e1__mass_ppm.values[keep].astype(np.float32), equal_nan=True)
    O = T[['molecule_id', 'key']].copy(); O['e1__mass_ppm'] = newp; O['e1__mass_ppm_rank'] = newr; O['r3'] = flag
    O.to_parquet(out, index=False)
    rep = dict(prop='PROP-133', stage='段 1 後段 ③ の書き換え', dir=a.dir, n_target_panel=len(tg), n_source=int(len(S)),
               source_ppm=summ(S.ppm), source_mda=summ(S.mda),
               q_target_in_table=st['q_target_in_table'], q_rewritten=st['q_rewritten'], rows_rewritten=st['rows_rewritten'],
               rows_table=int(len(T)), min_cell=MIN_CELL, fallback_pol=st['fallback_pol'], fallback_all=st['fallback_all'], by_cell=by_cell, cell_n=st['cell_n'],
               truth_in_rec=st['truth_in_rec'], truth_ppm_absdiff=dict(median=float(np.median(ad)), q99=float(np.quantile(ad, .99)), max=float(ad.max())),
               delta=summ(st['delta']), truth_ppm_before=summ(st['ppm_before']), truth_ppm_after=summ(st['ppm_after']),
               truth_rank_before=summ(st['truth_rank_before']), truth_rank_after=summ(st['truth_rank_after']))
    ev = os.path.join(ROOT, a.ev); os.makedirs(os.path.dirname(ev), exist_ok=True)
    json.dump(rep, open(ev, 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(rep, ensure_ascii=False, default=float)[:3000])


if __name__ == '__main__':
    sys.exit(main())
