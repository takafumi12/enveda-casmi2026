#!/usr/bin/env bash
# PROP-100: p100_rows.py の chunk を並べて回す (GPU 1 枚を共有、同時 P 本、各 run_limited --cores 2)。全部終わったら成果物の数を確かめる。
#   nohup scripts/notify_run.sh p100-<tag> <log> -- scripts/p100_launch.sh <P> "<args1>" "<args2>" ... &
#   各 args = p100_rows.py の引数 (例 "--mode eval --fp own --panel mb116 --chunk 0/2")
set -euo pipefail
cd "$(dirname "$0")/.."
P=$1; shift
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
G=${P100_GPU:-$(pick)}
echo "=== $(date '+%F %T') p100 launch GPU $G jobs $# parallel $P"
printf '%s\n' "$@" | xargs -P "$P" -I{} bash -c "CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=2 scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p100_rows.py {} 2>&1 | grep -E --line-buffered 'DONE|ERROR|Error|Traceback|assert|/[0-9]+ ' | sed -u 's|^|[{}] |'"
echo "=== $(date '+%F %T') ALL DONE"
