#!/usr/bin/env bash
# PROP-033 §2.4 端点の検算のやり直し (1 回目 p033-parts-endpoint の不合格の原因 = ICE 予算): ICE/GL を実走の点に合わせた変種で MB116 を回し、同じ閾値で再判定
#   nohup scripts/notify_run.sh p033-parts-bud data/processed/p033/logs/parts_bud_chain.log -- bash scripts/p033_parts_budget.sh <gpu> &
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
GPU=${1:?gpu}
P=data/processed/p033; EV=experiments/evidence/p033-parts-bud; mkdir -p $EV
W() { echo "$P/local/$1/kroot/kaggle/working"; }
RV=$(realpath "$(W real_v180_mb116)"); RB=$(realpath "$(W real_b421_mb116)")
echo "$(date '+%F %T') ==== parts mb116 (予算を実走に合わせる)"
env CUDA_VISIBLE_DEVICES=$GPU CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 P33_REAL="$RV,$RB" scripts/run_limited.sh --cores 16 \
  .venv_fwd/bin/python scripts/p033_parts.py --comp $P/panels/mb116 --work $P/local/parts_mb116_bud > $P/logs/parts_mb116_bud.log 2>&1
S="scripts/run_limited.sh --cores 4 .venv/bin/python"
echo "$(date '+%F %T') ==== endpoint"
$S scripts/p033_endpoint.py --panel mb116 --parts "$(W parts_mb116_bud)" --real-v180 "$(W real_v180_mb116)" --real-b421 "$(W real_b421_mb116)" --out $EV | tee $P/logs/endpoint_mb116_bud.log
echo "$(date '+%F %T') ==== score"
$S scripts/p033_score.py --panel mb116 --variants "$(W parts_mb116_bud)/p033_variants.parquet" --out $EV | tee $P/logs/score_mb116_bud.log
cp "$(W parts_mb116_bud)/p033_parts_meta.json" $EV/parts_meta_mb116.json
echo "$(date '+%F %T') ==== DONE"
