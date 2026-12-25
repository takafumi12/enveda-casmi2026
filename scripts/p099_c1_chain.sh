#!/usr/bin/env bash
# PROP-099 class 1 の模擬 (jnp_c1、最終の水準、規則 p099-c1-rule): head を np-examples 抜きで学習し直し → query の埋め込み → 枠 (w 0 / 0.3)
# → 腕 M の NB → main の p096_nbrun.py で通す (cell 17 は none の capture を inject、最後の健全性は --soft) → 採点。
#   nohup scripts/notify_run.sh p099-c1 data/processed/p099/logs/c1_chain.log -- scripts/p099_c1_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p099/logs
MR=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)        # main の作業ツリー (PROP-096 の基盤の script)
COMP=$MR/data/processed/p093/diag/jnp_c1/comp
C1N=$MR/data/processed/p096/c1/none
H17='# all molecules -> base lists'
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
if [ ! -s data/processed/p099/heads_c1.pt ]; then
  G=$(pick); echo "=== $(date '+%F %T') train _c1 (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_gpu/bin/python scripts/p099_g0.py --stage train \
    --exclude-lib enveda-np-examples --tag _c1 > $L/train_c1.log 2>&1 || { tail -n 20 $L/train_c1.log; exit 1; }
  grep -E "除く|step': 11999" $L/train_c1.log | cut -c1-200
fi
G=$(pick); echo "=== $(date '+%F %T') qz + frame jnp_c1 (GPU $G)"
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p099_g0.py --stage qz --panel jnp_c1 --tag _c1 \
  --test $COMP/test.parquet > $L/qz_c1.log 2>&1 || { tail -n 20 $L/qz_c1.log; exit 1; }
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=32 scripts/run_limited.sh --cores 32 .venv_fwd/bin/python scripts/p099_frame.py --panel jnp_c1 --tag _c1 \
  > $L/frame_jnp_c1.log 2>&1 || { tail -n 20 $L/frame_jnp_c1.log; exit 1; }
tail -n 1 $L/frame_jnp_c1.log | cut -c1-300
.venv/bin/python scripts/p099_c1.py --stage mknb
G=$(pick); echo "=== $(date '+%F %T') nbrun M (GPU $G)"
PK=$(ls $C1N/capture/cell*.pkl)
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python $MR/scripts/p096_nbrun.py \
  --nb data/processed/p099/c1/casmi26-p099c1.ipynb --comp $COMP --work data/processed/p099/c1/M --inject "$H17=$PK" \
  --soft '# [PROP-026 追加] 段の健全性' --soft-from $C1N/run.json > $L/c1_nbrun_M.log 2>&1 || { tail -n 30 $L/c1_nbrun_M.log; exit 1; }
grep "\[p099\]" data/processed/p099/c1/M/run.log | head -3
echo "=== $(date '+%F %T') score"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p099_c1.py --stage score > $L/c1_score.log 2>&1 || { tail -n 30 $L/c1_score.log; exit 1; }
tail -n 1 $L/c1_score.log
echo "=== $(date '+%F %T') DONE"
