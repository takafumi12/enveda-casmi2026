#!/usr/bin/env bash
# PROP-133 考察レビュー 1 巡目の腕 (CPU): K2_a・K2_b・K2_a_minus・K2_b_minus (K-set の割り直し、M1)・B_ctx0 (S3)。
# 前提: fit_arms.py --stage sync を済ませた (arms.pkl に腕がある)。済んだ腕 (evidence の有無) は飛ばす。2 本ずつ 16 コア。
#   CASMI_OWNER=PROP-133 nohup scripts/notify_run.sh p133-rev1 data/processed/p133/logs/rev1.log -- bash scripts/p133/review1_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; L=$D/p133/logs/fit; EV=experiments/evidence/p133-s2
PY=".venv/bin/python scripts/p133/fit_arms.py"
[ -s $EV/arms_sync.json ] || { echo "CHAIN_FAILED: arms_sync.json が無い (stage sync が先)"; exit 1; }
one() {
  local a=$1
  [ -s $EV/arms/$a.json ] && { echo "skip $a"; return 0; }
  echo "--- $(date '+%F %T') arm $a"
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 $PY --stage arm --arm $a > $L/arm_$a.log 2>&1 || { tail -20 $L/arm_$a.log; echo "arm $a FAILED"; return 1; }
  tail -1 $L/arm_$a.log
}
( one K2_a_minus && one K2_a && one B_ctx0 ) & p1=$!
sleep 20
( one K2_b_minus && one K2_b ) & p2=$!
wait $p1; r1=$?; wait $p2; r2=$?
[ $r1 -eq 0 ] && [ $r2 -eq 0 ] || { echo "CHAIN_FAILED: 腕"; exit 1; }
echo "=== $(date '+%F %T') p133-rev1 done"
