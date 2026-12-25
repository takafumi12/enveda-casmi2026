#!/usr/bin/env bash
# PROP-020: FPNet 4 本 (fp_{single,merged}_all_s{7,17}) の完了を待ってから後段 (scripts/p020_post.sh) を走らせる。
#   CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 setsid nohup scripts/notify_run.sh p020-post <log> -- bash scripts/p020_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p008/logs
until grep -q "DONE fp_merged_all_s7" $L/p020_merged_s7.log && grep -q "DONE fp_merged_all_s17" $L/p020_merged_s17.log \
      && grep -q "DONE fp_single_all_s17" $L/p020_single.log; do
  if grep -q Traceback $L/p020_merged_s7.log $L/p020_merged_s17.log $L/p020_single.log; then echo "学習が落ちた"; exit 1; fi
  sleep 60
done
bash scripts/p020_post.sh
