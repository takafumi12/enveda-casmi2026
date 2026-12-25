"""PROP-147 段 0 の記述: B3m_c の C1 の群 (R_m の模擬の群、regime c1) の負イオンだけの問いの割合を、問いの spectrum の
ionization (work_m/spec_meta.parquet の mode、qidx で引く) で数える。比べに c2 の群、H の問い (p096 の h の panel の spectra) も。"""
import glob, json, os
import numpy as np, pandas as pd
R = '/path/to/enveda'
SM = pd.read_parquet(f'{R}/data/processed/p136/work_m/spec_meta.parquet', columns=['mode', 'sid', 'lib', 'adduct'])
M = pd.concat([pd.read_parquet(f, columns=['sid', 'regime', 'has_truth', 'qlib', 'qidx', 'target'])
               for f in sorted(glob.glob(f'{R}/data/processed/p136/tab_m/work/analysis/v1fe/sim1x/rows_[0-9]_meta.parquet'))], ignore_index=True)
assert len(M) == 17907, len(M)
mode = SM['mode'].astype(int).values
assert set(np.unique(mode)) == {-1, 1}
res = dict(prop='PROP-147', id='p147-s0 負イオンだけの問い', mode_values={int(k): int(v) for k, v in pd.Series(mode).value_counts().items()})
q_sid = M.qidx.map(lambda a: set(SM.sid.values[np.asarray(a)]))
assert (q_sid.map(len) == 1).all() and (q_sid.map(lambda s: next(iter(s))) == M.sid).all(), 'qidx の行が群の構造でない'
q_lib = M.qidx.map(lambda a: set(SM.lib.values[np.asarray(a)]))
assert (q_lib.map(len) == 1).all() and (q_lib.map(lambda s: next(iter(s))) == M.qlib).all(), 'qidx の行が群の library でない'
M['modes'] = M.qidx.map(lambda a: ','.join(map(str, sorted(set(mode[np.asarray(a)])))))
M['neg_only'] = M.modes == '-1'
out = {}
for (rg, ht), g in M.groupby(['regime', 'has_truth']):
    out[f'{rg}|truth{ht}'] = dict(n=int(len(g)), neg_only=float(g.neg_only.mean()), modes=g.modes.value_counts().to_dict(),
                                  tims_qlib0=float((g.qlib == 0).mean()))
res['rm_by_regime'] = out
c1 = M[M.regime == 'c1']
res['rm_c1_by_tims'] = {k: float(g.neg_only.mean()) for k, g in c1.groupby(c1.qlib == 0)}
json.dump(res, open(f'{os.path.dirname(__file__)}/../../experiments/evidence/p147-s0/negion.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(res, ensure_ascii=False, default=str)[:2500])
