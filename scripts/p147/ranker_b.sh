#!/usr/bin/env bash
# PROP-147 段 2 (§2.1): B の割りの OOF の ranker_m_b{k} を 5 割り分学ぶ (scripts/p136/ranker_oof_m.sh の写し、割りの表だけ B の割り)。
#   割りの表は先に scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p147/ranker_b.py --stage folds
#   python3 scripts/attention.py claim p147-rkb --owner PROP-147
#   CASMI_OWNER=PROP-147 nohup scripts/notify_run.sh p147-rkb data/processed/p147/logs/rkb.log -- scripts/p147/ranker_b.sh &
# 学習の引数は ranker_oof_m.sh (= s1_sim_chain.sh の Step 4) と同じ。済んだ割りは飛ばす。
set -euo pipefail
cd "$(dirname "$0")/../.."
WT=$(pwd)
P=$(realpath data)/processed
R=$P/p136/tab_m; W=$R/work; FE=$W/analysis/fe_v4; S=$W/analysis/v1fe/sim1x
O=$P/p147/ranker_b; L=$P/p147/logs/rkb
PY=$WT/.venv_p136/bin/python
mkdir -p $L
test -s $O/folds.json
for k in 0 1 2 3 4; do
  if [ -s $O/ranker_m_b$k.pkl ] && grep -q p147_b $O/ranker_m_b$k.json; then echo "fold $k 済み"; continue; fi
  echo "=== $(date '+%F %T') ranker_b fold $k"
  ( cd $R && env FE_SIM=$S/rows FE_CTX=$S/ctx FE_FEATS=$S/feats CASMI_MAX_WORKERS=12 PYTHONDONTWRITEBYTECODE=1 \
      $WT/scripts/run_limited.sh --cores 12 $PY -u $WT/scripts/p147/ranker_b.py --stage train --fold $k \
      --fams derivation,frag2,analog_struct,model_views,fragnet --only "$(cat $FE/v4b_only.txt)" \
      --rounds 500 --lr 0.03 --seeds 0,1,2,3 --threads 12 ) > $L/f$k.log 2>&1 \
    || { tail -n 30 $L/f$k.log; exit 1; }
  grep -q "fold $k OK" $L/f$k.log || { tail -n 20 $L/f$k.log; exit 1; }
  grep "p147 ranker_b" $L/f$k.log
done
sha256sum $O/ranker_m_b*.pkl
echo "p147-rkb DONE"
