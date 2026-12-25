#!/usr/bin/env bash
# PROP-093: 提出物そのものの engine 2 のセルの smoke 3 本 (commit の分岐 = 可視 12・hidden の分岐 = e180_400 で手元と一致・故障注入)。
#   nohup scripts/notify_run.sh p093-smoke data/processed/p093/logs/smoke.log -- scripts/p093_smoke_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
for args in "--panel visible --commit" "--panel e180_400" "--panel visible --commit --fault"; do
  gpu=$(scripts/gpu_pick.sh)
  echo "=== $(date +%H:%M) smoke $args (GPU $gpu)"
  CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p093_smoke.py $args
done
echo "=== smoke chain DONE $(date +%H:%M)"
