#!/usr/bin/env bash
# PROP-103 段 0 (棚卸し): δ の提出 NB (casmi26-p102p v2) を手元の kroot で visible 12 分子に通し、strace で
# /kaggle/input の下で開いたファイルを全部記録する (commit の分岐 = visible、hidden の分岐 = KAGGLE_IS_COMPETITION_RERUN=1)。
# 走りの成否は問わない (読んだファイルの列挙が目的)。集計は scripts/p103_s0_trace_sum.py
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s0-trace data/processed/p103/logs/s0_trace.log -- scripts/p103_s0_trace.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
MR=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
NB=$MR/data/processed/kaggle_push/casmi26-p102p-src/casmi26-p102p.ipynb
W=$MR/data/processed/p103/s0_trace
G=$(scripts/gpu_pick.sh 2>/dev/null) || G=""   # 空きが無ければ CPU (visible 12 分子なので足りる)
for mode in visible hidden; do
  [ -f $W/$mode.st.done ] && { echo "skip $mode"; continue; }
  echo "=== $(date '+%F %T') $mode (GPU $G)"
  ENVX=""; [ $mode = hidden ] && ENVX="KAGGLE_IS_COMPETITION_RERUN=1"
  env $ENVX CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 12 \
    strace -f -qq -e trace=openat,open -o $W/$mode.st \
    .venv_fwd/bin/python scripts/p103_nbrun_p102p.py --nb $NB --comp $MR/data/raw --work $W/$mode > $W/$mode.log 2>&1
  echo "$mode rc=$?"; touch $W/$mode.st.done
done
.venv/bin/python scripts/p103_s0_trace_sum.py
