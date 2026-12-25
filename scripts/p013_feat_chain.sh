#!/usr/bin/env bash
# PROP-010 / PROP-013: 任意の query 表 ($D) に A' の特徴表を作る (scripts/p010_talt_chain.sh を D で一般化したもの)。
#   候補 (pool_v1 窓、読むだけ) → library / analog → MetFrag → A の FPNet logits (2 段絞り込みの前段にも使う)
#   → A' の FPNet logits (自前 4 本、h0 / h1) → A' の特徴 (学習行と同じく自 group と逆の half)
# 使い方: D=data/processed/p013/pairs GPU=3 nohup scripts/notify_run.sh p013-pairs <log> -- bash scripts/p013_feat_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=${D:?D を指定}
F=data/processed/p008/fpnet
GPU=${GPU:?GPU を指定 (nvidia-smi で空きを確認)}
export CASMI_P002_DIR=$D
test -s $D/queries.parquet || { echo "query 表が無い: $D"; exit 1; }
for h in 0 1; do cp -n data/processed/p002/fpnet_h$h.pt data/processed/p002/fpnet_h$h.json $D/; done
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p010_cands.py
scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p002_spectral.py --workers 16
scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p002_metfrag.py --workers 16
for h in 0 1; do
  CASMI_MEM_GB=0 CUDA_VISIBLE_DEVICES=$GPU scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p002_fpnet.py --half $h --predict-only
  CASMI_MEM_GB=0 CUDA_VISIBLE_DEVICES=$GPU scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p008_p1_logits.py \
    --single $F/fp_single_h$h.pt --merged $F/fp_merged_h$h.pt --qdir $D --out $D/logits_h$h.npy
done
CASMI_FPNET_QS_LOGITS=$D/logits_h0.npy,$D/logits_h1.npy CASMI_FP_MODEL=data/processed/p008/p1/pool_v1_fp6930.npy \
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p002_features.py --workers 16
test -s $D/features_molecule.parquet
echo "DONE p013-pairs"
