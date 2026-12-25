#!/usr/bin/env bash
# after sim1x_d2: sanity OOF (D2 engine base vs +families) and the final v4d ranker (families reused from sim1x by ug)
cd /c/Users/omen/Desktop/envedaCasmi
export PYTHONIOENCODING=utf-8
until [ $(grep -l "done shard" work/analysis/v1fe/sim1x_d2/log_*.txt 2>/dev/null | wc -l) -ge 6 ]; do sleep 60; done
export FE_SIM=work/analysis/v1fe/sim1x_d2/rows FE_CTX=work/analysis/v1fe/sim1x/ctx FE_FEATS=work/analysis/v1fe/sim1x/feats FE_EVAL=work/analysis/v1fe/sim1x_d2/eval
python - <<'PY'
import pandas as pd, glob
a = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('work/analysis/v1fe/sim1x/rows_[0-9]_meta.parquet'))])
b = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('work/analysis/v1fe/sim1x_d2/rows_[0-9]_meta.parquet'))])
m = a.merge(b, on=['shard', 'gid'], suffixes=('_a', '_d2'))
print('queries', len(a), len(b), 'aligned', len(m), 'same sid/regime/n_cand/has_truth:',
      int(((m.sid_a == m.sid_d2) & (m.regime_a == m.regime_d2) & (m.n_cand_a == m.n_cand_d2) & (m.has_truth_a == m.has_truth_d2)).sum()))
PY
python work/analysis/fe_v4/evalfe.py --bag 3 --fams derivation,frag2,analog_struct,model_views,fragnet --only "$(cat work/analysis/fe_v4/v4b_only.txt)" --tag d2_all5_b3 2>&1 | grep -E "^ *(np|nplib|all) +(ALL|c1|c2|c3|C2FAM_wt) |prov|groups"
python work/analysis/fe_v4/train_v4_ranker.py --no_lock --fams derivation,frag2,analog_struct,model_views,fragnet --only "$(cat work/analysis/fe_v4/v4b_only.txt)" --rounds 500 --lr 0.03 --seeds 0,1,2,3 --threads 12 --out work/analysis/v1fe/ranker_v4d.pkl 2>&1 | tail -2 | cut -c1-400
echo "AFTER D2 DONE $(date)"
