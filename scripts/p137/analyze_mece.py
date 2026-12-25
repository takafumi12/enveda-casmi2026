"""PROP-137 §7 の考察の材料: 結果の得と損を「動いた分子の数 × 1 分子あたりの動き」で MECE に分ける (記述、判定に使わない)。

表 (どれも EV1 の分子ごとの RR、git 外):
  s1 = data/processed/p137/fit/s1/ev1_s1.parquet (交差 NPX と A′、割り 5 通りの平均。X_on / A_on は守りつき、_off は守りなし)
  s2 = data/processed/p137/fit/s2/ev1_s2.parquet (NP_full と A′、scored の 1,327 分子。NP_on / A_on・NP_off / A_off)
セル = fit_x.frame() の mask (np・未使用・test 型・それ以外・未使用の test 型・C1・C2a・C2b)。
各セル・各対で: N・上がった分子 n_up と平均の上がり幅・下がった分子 n_dn と平均の下がり幅・得 = n_up × 上がり幅 / N・損 = n_dn × 下がり幅 / N・点 = 得 + 損。
さらに守りつきの差を「C だけの差 (守りなし)」と「守りの効きの差 ((X_on − X_off) − (A_on − A_off))」に分ける (足すと守りつきの差に一致を assert)。
1 位の出入り: 守りつきで A が 1 位を外し X が 1 位 (入) / A が 1 位で X が外す (出) の数。
出力: experiments/evidence/p137-analysis/mece.json (分子 id は書かない)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p137/analyze_mece.py
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_x as FX  # noqa: E402

PR = FX.PR
OUT = os.path.join(FX.ROOT, 'experiments/evidence/p137-analysis')
EPS = 1e-12


def split(d):
    d = np.asarray(d, float)
    up, dn = d > EPS, d < -EPS
    n = len(d)
    return dict(N=int(n), pt=float(d.mean()), n_up=int(up.sum()), n_dn=int(dn.sum()),
                up_mean=float(d[up].mean()) if up.any() else 0.0, dn_mean=float(d[dn].mean()) if dn.any() else 0.0,
                gain=float(d[up].sum() / n), loss=float(d[dn].sum() / n))


def cell_report(x_on, a_on, x_off, a_off, m):
    tot = x_on[m] - a_on[m]
    c_only = x_off[m] - a_off[m]
    guard = (x_on[m] - x_off[m]) - (a_on[m] - a_off[m])
    assert np.allclose(tot, c_only + guard, atol=1e-12)
    top_in = int(((a_on[m] < 1 - EPS) & (x_on[m] > 1 - EPS)).sum())
    top_out = int(((a_on[m] > 1 - EPS) & (x_on[m] < 1 - EPS)).sum())
    return dict(total=split(tot), c_only=split(c_only), guard_part=split(guard), top1_in=top_in, top1_out=top_out,
                level=dict(X_on=float(x_on[m].mean()), A_on=float(a_on[m].mean()), X_off=float(x_off[m].mean()), A_off=float(a_off[m].mean())))


BINS = [-1.0, 0.4, 0.6, 0.85, 1.01]
BIN_LB = ['<0.4', '0.4-0.6', '0.6-0.85', '>=0.85']


def siblings(E, mk, s1, d2, sc):
    """series の兄弟の効き ([[structure-split-leaves-series-siblings]]): 交差は塊と Tc >= 0.85 の群で割るので、
    Tc < 0.85 の近い np の構造は学習の側に残る。np の分子ごとに「採点した C が学んだ側の np の構造との ECFP4 Tc の最大」を
    割り 5 通りで平均し (sib_x)、帯ごとの得 (守りつき X_on − A_on) を並べる。未使用の分子は 241 全部との Tc の最大 (sib_all) で、
    交差 (s1) と全部で学んだ C (s2) の得を帯ごとに並べる。ECFP4 は casmi.roles._fps (k_split と同じ)。"""
    from rdkit import DataStructs
    from casmi import roles as RO
    import k_split as KS
    np_ = KS.load()
    sp = pd.read_parquet(os.path.join(PR, 'p137/k_split.parquet')).set_index('key').reindex(np_.key)
    salts = [c for c in sp.columns if c.startswith('p137-npx-')]
    assert len(salts) == 5 and sp[salts].notna().all().all()
    fnp = RO._fps(np_.smiles_orig.tolist())
    sim = np.array([DataStructs.BulkTanimotoSimilarity(f, fnp) for f in fnp])
    sib = np.zeros(len(np_))
    for s in salts:
        h = sp[s].values.astype(int)
        for i in range(len(np_)):
            o = h != h[i]
            sib[i] += sim[i, o].max() / len(salts)
    key2sib = dict(zip(np_.key, sib))
    S = pd.read_parquet(RO.RV / 'structs.parquet', columns=['key', 'smiles_orig']).drop_duplicates('key').set_index('key')
    out = {}
    m_np = mk['np']
    sx = np.array([key2sib[k] for k in E.key.values[m_np]])
    d1 = s1.X_on.values - s1.A_on.values
    b = pd.cut(sx, BINS, labels=BIN_LB, right=False)
    out['np_by_sib_x'] = {str(l): dict(n=int((b == l).sum()), pt=float(d1[m_np][b == l].mean()) if (b == l).any() else None) for l in BIN_LB}
    out['np_sib_x_median'] = float(np.median(sx))
    for nm in ('unused_test', 'unused_nontest'):
        m = mk[nm]
        ks = E.key.values[m]
        assert pd.Index(ks).isin(S.index).all(), nm
        fu = RO._fps(S.loc[ks, 'smiles_orig'].tolist())
        sa = np.array([max(DataStructs.BulkTanimotoSimilarity(f, fnp)) for f in fu])
        bb = pd.cut(sa, BINS, labels=BIN_LB, right=False)
        ms = sc[m]
        out[f'{nm}_by_sib_all'] = {str(l): dict(n=int((bb == l).sum()), s1_pt=float(d1[m][bb == l].mean()) if (bb == l).any() else None,
                                              s2_pt=float(d2[m][(bb == l) & ms].mean()) if ((bb == l) & ms).any() else None) for l in BIN_LB}
        out[f'{nm}_sib_all_median'] = float(np.median(sa))
    return out


def main():
    E, ids, mk = FX.frame()
    mk['unused_test'] = mk['unused'] & mk['test']
    mk['unused_nontest'] = mk['unused'] & mk['nontest']
    mk['np_test'] = mk['np'] & mk['test']
    assert mk['unused_test'].sum() == 73 and mk['np_test'].sum() == 241
    ids = pd.Index(ids)
    rep = {}
    s1 = pd.read_parquet(os.path.join(PR, 'p137/fit/s1/ev1_s1.parquet')).set_index('molecule_id').reindex(ids)
    assert s1.X_on.notna().all() and len(s1) == 1571
    cols = ('X_on', 'A_on', 'X_off', 'A_off')
    v = [s1[c].values.astype(float) for c in cols]
    rep['s1_NPX_vs_A'] = {k: cell_report(*v, mk[k]) for k in ('np', 'unused', 'test', 'nontest', 'unused_test', 'unused_nontest', 'C1', 'C2a', 'C2b')}
    s2 = pd.read_parquet(os.path.join(PR, 'p137/fit/s2/ev1_s2.parquet')).set_index('molecule_id').reindex(ids)
    sc = s2.scored.fillna(False).values.astype(bool)
    assert sc.sum() == 1327
    v2 = [s2[c].values.astype(float) for c in ('NP_on', 'A_on', 'NP_off', 'A_off')]
    rep['s2_NPfull_vs_A'] = {k: cell_report(*v2, mk[k] & sc) for k in ('unused', 'unused_test', 'unused_nontest', 'C2a', 'C2b')}
    # 交差 NPX と NP_full を同じ未使用の分子で (全部で学んだ分の上積み)
    m_u = mk['unused'] & sc
    rep['s2_vs_s1_unused'] = dict(NP_full_minus_NPX_on=split(v2[0][m_u] - s1.X_on.values[m_u]),
                                  NP_full_minus_NPX_on_test=split(v2[0][mk['unused_test'] & sc] - s1.X_on.values[mk['unused_test'] & sc]))
    rep['siblings'] = siblings(E, mk, s1, v2[0] - v2[1], sc)
    rep['note'] = ('記述。得 = 上がった分子の上がり幅の和 / N、損 = 下がった分子の下がり幅の和 / N。c_only = 守りなしの差、'
                   'guard_part = 守りの効きの差 (足すと total)。s1 は割り 5 通りの平均の RR なので、1 分子の動きは 0〜1 の間の値になる')
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'mece.json'), 'w') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    for t in ('s1_NPX_vs_A', 's2_NPfull_vs_A'):
        for k, r in rep[t].items():
            a = r['total']
            print(t, k, 'N', a['N'], 'pt %+.4f' % a['pt'], 'up %d×%+.3f=%+.4f' % (a['n_up'], a['up_mean'], a['gain']),
                  'dn %d×%+.3f=%+.4f' % (a['n_dn'], a['dn_mean'], a['loss']), '| C だけ %+.4f 守り %+.4f' % (r['c_only']['pt'], r['guard_part']['pt']),
                  '| 1 位 入 %d 出 %d' % (r['top1_in'], r['top1_out']))


if __name__ == '__main__':
    main()
