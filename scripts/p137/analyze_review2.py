"""PROP-137 考察レビュー 2 巡目 m2-1 (記述、CPU ~1 分): E180C1 が学んだ enveda-180 の C1 の正例の構造と np の 241 の Tc の最大を、
np の兄弟の帯 (`analyze_review1.sib_arrays` と同じ、採点した C が学んだ側の np との Tc の最大・割り 5 通りの平均) ごとに出す。
E180C1 の兄弟の帯の勾配を「兄弟の学習でなく帯の分子の性質から」と読むには、E180C1 の学んだ構造が np の近い帯の分子に近くないことが要る。

usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p137/analyze_review2.py
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_x as FX  # noqa: E402
import analyze_review1 as R1  # noqa: E402

OUT = os.path.join(FX.ROOT, 'experiments/evidence/p137-analysis/review2.json')


def main():
    from rdkit import DataStructs
    from casmi import roles as RO
    assert not os.path.exists(OUT), OUT
    E, ke, mk = FX.frame()
    sx, _ = R1.sib_arrays(E, mk)
    m = mk['np']
    TT = pd.read_parquet(os.path.join(FX.P133, 'train.parquet'), columns=['kind', 'key', 'y_mk'])
    ek = sorted(set(TT.key[(TT.kind == 'e180c1') & TT.y_mk.astype(bool)]))
    assert len(ek) > 1000, len(ek)
    S = pd.read_parquet(RO.RV / 'structs.parquet', columns=['key', 'smiles_orig']).drop_duplicates('key').set_index('key')
    miss = [k for k in ek if k not in S.index]
    assert not miss, ('enveda-180 の正例の key が structs に無い', len(miss))
    fe = RO._fps(S.loc[ek, 'smiles_orig'].tolist())
    npk = E.key.values[m]
    fn = RO._fps(S.loc[npk, 'smiles_orig'].tolist())
    te = np.array([max(DataStructs.BulkTanimotoSimilarity(f, fe)) for f in fn])
    assert np.isfinite(te).all() and te.max() > 0
    bx = R1.band(sx[m])
    rep = dict(prop='PROP-137', id='p137-review2', stage='考察レビュー 2 巡目 m2-1 (記述)', n_e180c1_keys=len(ek), n_np=int(m.sum()),
               note='np の 241 それぞれについて、E180C1 が学んだ enveda-180 の C1 の正例の構造との ECFP4 (r2・2048) の Tc の最大。帯は np の兄弟の帯 (NPX の採点した C が学んだ側の np との Tc の最大)',
               bands={})
    for _, _, nm in R1.SIB:
        b = bx == nm
        v = te[b]; s = sx[m][b]
        rep['bands'][nm] = dict(n=int(b.sum()), e180_tc_median=round(float(np.median(v)), 3), e180_tc_q90=round(float(np.quantile(v, 0.9)), 3),
                                e180_tc_max=round(float(v.max()), 3), frac_e180_ge_0_4=round(float((v >= 0.4).mean()), 3),
                                np_sib_median=round(float(np.median(s)), 3))
    rep['all'] = dict(e180_tc_median=round(float(np.median(te)), 3), frac_e180_ge_0_4=round(float((te >= 0.4).mean()), 3),
                      frac_e180_ge_0_6=round(float((te >= 0.6).mean()), 3),
                      spearman_e180_vs_np_sib=round(float(pd.Series(te).rank().corr(pd.Series(sx[m]).rank())), 3))
    json.dump(rep, open(OUT, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
