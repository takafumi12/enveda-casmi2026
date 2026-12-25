#!/usr/bin/env bash
# PROP-008 §8-1 確定条件: FPNet 4 本を別 seed (17) かつ別 OOF 分割 (salt 11) で学習し直した A'' を作り、A' と J-alt 差を比べる (床)。
# 学習 4 本の完了 (各ログの DONE 行) を待ってから後段 → eval_panels (arm = A''、base = A')。
#   nohup scripts/notify_run.sh p008-floor <log> -- bash scripts/p008_floor_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p008/logs
until grep -q "DONE fp_merged_h0_b" $L/fpnet_merged_h0_b.log && grep -q "DONE fp_merged_h1_b" $L/fpnet_merged_h1_b.log \
      && grep -q "DONE fp_single_h1_b" $L/fpnet_single_b.log; do
  if grep -q Traceback $L/fpnet_merged_h0_b.log $L/fpnet_merged_h1_b.log $L/fpnet_single_b.log; then echo "学習が落ちた"; exit 1; fi
  sleep 60
done
CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 FP_TAG=_b PREFIX=own_b CASMI_OOF_SALT=11 bash scripts/p008_own_post.sh
ARGS=""
for t in t0 t101 t102; do for s in 0 1 2 3 4; do
  ARGS="$ARGS --arm $t:$s:data/processed/p008/own_b_cands/$t/cands_s$s.parquet --base $t:$s:data/processed/p008/own_cands/$t/cands_s$s.parquet"
done; done
mkdir -p experiments/evidence/p008-floor
scripts/run_limited.sh --cores 8 .venv/bin/python scripts/eval_panels.py $ARGS --out experiments/evidence/p008-floor/
echo "DONE p008-floor"
