#!/usr/bin/env bash
# PROP-147 段 4: 今の C + pop (p147ap) の §2.6 (d) の nb_assert の本番 (addendum p147-rule-apnb、判定は full1)。区画 mm2a_0・mm2a_1 を並行 (各 16 worker)。
# 起動の前に R6 の記録 (手元の経路の sha256、器の外の ap_nbassert_inputs.py)。P116_WORK は p117_feat を回すときの既定の env (scripts/p134/libwork.py)。
#   CASMI_OWNER=PROP-147 nohup scripts/notify_run.sh p147-apnb data/processed/p147/logs/apnb.log -- bash scripts/p147/apnb_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
export P116_WORK=$(realpath data)/processed/p134/libwork
[ -e $P116_WORK/spec_off.npy ] || { echo "CHAIN_FAILED: $P116_WORK/spec_off.npy が無い"; exit 1; }
L=data/processed/p147/logs; mkdir -p $L
echo "=== $(date '+%F %T') p147-apnb start"
pids=()
for lane in mm2a_0 mm2a_1; do
  scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p147/ap_nbassert_inputs.py --lane $lane --tag full1 \
    || { echo "CHAIN_FAILED: inputs $lane"; exit 1; }
  PYTHONHASHSEED=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p147/ap_nbassert.py --lane $lane \
    > $L/apnb_${lane}_full.log 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
for lane in mm2a_0 mm2a_1; do tail -n 3 $L/apnb_${lane}_full.log | grep -v '^\[p147 ap nb_assert\]' | cut -c1-300; done
[ $rc = 0 ] || { echo "CHAIN_FAILED: ap_nbassert"; exit 1; }
echo "=== $(date '+%F %T') p147-apnb DONE"
