#!/usr/bin/env bash
# PROP-121 runner 8: 直した器 (c12 の N1 の proxy GL と c15 の meta も NB の working) で N2′ の 5 lane を並行で回し直す (jnp_c1 は済み)
set -euo pipefail
cd "$(dirname "$0")/.."
export P119_OUT=p121 P119_A_SRC="$(realpath data/processed/p121/a0/A)"
SM=$(realpath data)/processed/p121/smoke
pids=()
for s in e180_400 mb32 rest_0 rest_1 rest_2; do
  P121_N2_SRC="$SM/$s/kroot/kaggle/working" CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=2 scripts/run_limited.sh --cores 4 \
    .venv_fwd/bin/python scripts/p119_alpha.py --lane "$s" --arms alpha_d --tag n2 > data/processed/p121/logs/n2b_$s.log 2>&1 &
  pids+=($!); sleep 20
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "CHECK\|ALL DONE" data/processed/p121/logs/n2b_*.log
[ $rc = 0 ] || { echo CHAIN_FAILED; exit 1; }
echo "=== $(date '+%F %T') p121 n2b DONE"
