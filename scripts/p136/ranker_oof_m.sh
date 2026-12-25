#!/usr/bin/env bash
# PROP-136 段 1 (§2.1): R_m の ranker の塊の OOF を 5 割り分学ぶ (CPU 12 core、各 ~5 分)。割りの表は先に
#   scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p136/ranker_oof_m.py --stage folds
#   python3 scripts/attention.py claim p136-oof-m --owner PROP-136
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-oof-m data/processed/p136/logs/oof_m.log -- scripts/p136/ranker_oof_m.sh &
# 学習の引数は s1_sim_chain.sh の Step 4 と同じ。済んだ割りは飛ばす。
set -euo pipefail
cd "$(dirname "$0")/../.."
WT=$(pwd)
P=$(realpath data)/processed/p136
R=$P/tab_m; W=$R/work; FE=$W/analysis/fe_v4; S=$W/analysis/v1fe/sim1x
O=$P/ranker/oof_m; L=$P/logs
PY=$WT/.venv_p136/bin/python
test -s $O/folds.json
for k in 0 1 2 3 4; do
  if [ -s $O/ranker_m_f$k.pkl ] && grep -q p136_oof $O/ranker_m_f$k.json; then echo "fold $k 済み"; continue; fi
  echo "=== $(date '+%F %T') oof fold $k"
  ( cd $R && env FE_SIM=$S/rows FE_CTX=$S/ctx FE_FEATS=$S/feats CASMI_MAX_WORKERS=12 PYTHONDONTWRITEBYTECODE=1 \
      $WT/scripts/run_limited.sh --cores 12 $PY -u $WT/scripts/p136/ranker_oof_m.py --stage train --fold $k \
      --fams derivation,frag2,analog_struct,model_views,fragnet --only "$(cat $FE/v4b_only.txt)" \
      --rounds 500 --lr 0.03 --seeds 0,1,2,3 --threads 12 ) > $L/oof_m_f$k.log 2>&1 \
    || { tail -n 30 $L/oof_m_f$k.log; exit 1; }
  grep -q "fold $k OK" $L/oof_m_f$k.log || { tail -n 20 $L/oof_m_f$k.log; exit 1; }
  grep "p136 oof" $L/oof_m_f$k.log
done
sha256sum $O/ranker_m_f*.pkl
echo "p136-oof-m ALL DONE"
