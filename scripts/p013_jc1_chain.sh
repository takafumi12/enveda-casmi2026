#!/usr/bin/env bash
# PROP-013 S: J-c1 の未見の抽出 (t101 / t102) に A' の特徴を作る (scripts/p013_feat_chain.sh を 2 回)
set -euo pipefail
cd "$(dirname "$0")/.."
for s in 101 102; do
  D=data/processed/p013/jc1_rs$s GPU=${GPU:?GPU を指定} bash scripts/p013_feat_chain.sh
done
echo "DONE p013-jc1"
