#!/usr/bin/env bash
# PROP-008 ③④: 自前 FPNet 4 本 (fp_{single,merged}_h{0,1}.pt) の学習後の後段。
#   logits (抽出 3 通り × half 2) → 特徴 (OOF) → ranker seed 0-4 → 候補表 (eval_panels の --arm)
# 使い方: CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 nohup scripts/notify_run.sh p008-own-post <log> -- bash scripts/p008_own_post.sh &
# 床の測定 (A''): FP_TAG=_b PREFIX=own_b CASMI_OOF_SALT=11 bash scripts/p008_own_post.sh
set -euo pipefail
cd "$(dirname "$0")/.."
F=data/processed/p008/fpnet
T=${FP_TAG:-}; X=${PREFIX:-own}; export CASMI_OOF_SALT=${CASMI_OOF_SALT:-0}
for h in 0 1; do for v in single merged; do test -s $F/fp_${v}_h${h}$T.pt || { echo "checkpoint が無い: fp_${v}_h${h}$T.pt"; exit 1; }; done; done

declare -A SRC=([$X]=data/processed/p002 [${X}_rs101]=data/processed/p005_rs101 [${X}_rs102]=data/processed/p005_rs102)
for d in $X ${X}_rs101 ${X}_rs102; do
  D=data/processed/p008/$d; S=${SRC[$d]}; mkdir -p $D
  for f in queries.parquet query_spectra.parquet cand.parquet analog.parquet lib.parquet metfrag.parquet \
           fpnet_logit_rows.npy fpnet_h0_logits.npy fpnet_h1_logits.npy; do ln -sfn "$(pwd)/$S/$f" $D/$f; done
  for h in 0 1; do
    CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p008_p1_logits.py \
      --single $F/fp_single_h$h$T.pt --merged $F/fp_merged_h$h$T.pt --qdir $S --out $D/logits_h$h.npy
  done
  CASMI_P002_DIR=$D CASMI_FPNET_QS_LOGITS=$D/logits_h0.npy,$D/logits_h1.npy \
    CASMI_FP_MODEL=data/processed/p008/p1/pool_v1_fp6930.npy CASMI_MAX_WORKERS=24 \
    scripts/run_limited.sh --cores 24 .venv/bin/python scripts/p002_features.py --workers 24
done
E=experiments/evidence/p008-$(echo $X | tr _ -)
mkdir -p $E
CASMI_P002_DIR=data/processed/p008/$X CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python \
  scripts/p002_ranker.py --seeds 0,1,2,3,4 --out $E/
scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p008_export_cands.py \
  --feat t0:data/processed/p008/$X --feat t101:data/processed/p008/${X}_rs101 --feat t102:data/processed/p008/${X}_rs102 \
  --ranker-dir data/processed/p008/$X/ranker --out data/processed/p008/${X}_cands
echo "DONE p008-own-post $X"
