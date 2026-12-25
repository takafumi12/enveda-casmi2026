#!/usr/bin/env bash
# PROP-020 後段: F100×2 (fp_{single,merged}_all_s{7,17}.pt) の 2 対で J 側の logits → 平均 → 特徴 (学習行は A' の OOF のまま) → 採点。
#   CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 nohup scripts/notify_run.sh p020-post <log> -- bash scripts/p020_post.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
F=data/processed/p008/fpnet
for s in 7 17; do for v in single merged; do test -s $F/fp_${v}_all_s$s.pt || { echo "checkpoint が無い: fp_${v}_all_s$s.pt"; exit 1; }; done; done
declare -A SRC=([f100]=data/processed/p002 [f100_rs101]=data/processed/p005_rs101 [f100_rs102]=data/processed/p005_rs102)
declare -A OWN=([f100]=data/processed/p008/own [f100_rs101]=data/processed/p008/own_rs101 [f100_rs102]=data/processed/p008/own_rs102)
for d in f100 f100_rs101 f100_rs102; do
  D=data/processed/p020/$d; S=${SRC[$d]}; O=${OWN[$d]}; mkdir -p $D
  for f in queries.parquet query_spectra.parquet cand.parquet analog.parquet lib.parquet metfrag.parquet \
           fpnet_logit_rows.npy fpnet_h0_logits.npy fpnet_h1_logits.npy; do ln -sfn "$(pwd)/$S/$f" $D/$f; done
  for h in 0 1; do ln -sfn "$(pwd)/$O/logits_h$h.npy" $D/logits_h$h.npy; done   # 学習行の OOF は A' のもの
  for s in 7 17; do
    CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p008_p1_logits.py \
      --single $F/fp_single_all_s$s.pt --merged $F/fp_merged_all_s$s.pt --qdir $S --out $D/logits_all_s$s.npy
  done
  scripts/run_limited.sh --cores 8 .venv/bin/python -c "
import numpy as np
a = np.load('$D/logits_all_s7.npy').astype(np.float32); b = np.load('$D/logits_all_s17.npy').astype(np.float32)
np.save('$D/logits_all_avg.npy', ((a + b) / 2).astype(np.float16)); print('avg', a.shape)"
  CASMI_P002_DIR=$D CASMI_FPNET_QS_LOGITS=$D/logits_h0.npy,$D/logits_h1.npy CASMI_FPNET_J_LOGITS=$D/logits_all_avg.npy \
    CASMI_FP_MODEL=data/processed/p008/p1/pool_v1_fp6930.npy CASMI_MAX_WORKERS=16 \
    scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p002_features.py --workers 16
done
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p020_score.py
E=experiments/evidence/p020-judge; mkdir -p $E
# 診断: FPNet 単独 (§3 の分岐 (a)-(c) の材料)
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p008_fpnet_alone.py own=data/processed/p008/own/features_molecule.parquet \
  f100=data/processed/p020/f100/features_molecule.parquet --out=$E/fpnet_alone.json
# 本判定 (方式 v3: 5 本平均 1 本、3 抽出)
scripts/run_limited.sh --cores 8 .venv/bin/python scripts/eval_panels.py \
  --arm t0:0:data/processed/p020/cands/F100/t0/cands_bag.parquet --base t0:0:data/processed/p020/cands/A/t0/cands_bag.parquet \
  --arm t101:0:data/processed/p020/cands/F100/t101/cands_bag.parquet --base t101:0:data/processed/p020/cands/A/t101/cands_bag.parquet \
  --arm t102:0:data/processed/p020/cands/F100/t102/cands_bag.parquet --base t102:0:data/processed/p020/cands/A/t102/cands_bag.parquet \
  --out $E/ --strata-id p020-judge
# LB の予測帯 (test 寄りの層の重み付け)
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/test_like_weight.py --strata experiments/strata/p020-judge.json > $E/test_like.json
echo "DONE p020-post"
