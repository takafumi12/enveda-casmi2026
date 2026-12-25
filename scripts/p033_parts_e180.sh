#!/usr/bin/env bash
# PROP-033 §2.4: E180-400 の部品解析を p033_parts_chain.sh と並走させる (GPU 2、別の 16 コア、ICE/GL は分子単位で 8 並走)。
#   nohup scripts/notify_run.sh p033-parts-e180 data/processed/p033/logs/parts_e180_chain.log -- bash scripts/p033_parts_e180.sh <gpu> [panel=e180_400] &
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
GPU=${1:?gpu}; PANEL=${2:-e180_400}
P=data/processed/p033; EV=experiments/evidence/p033-parts
python3 -c "import json,sys; sys.exit(0 if json.load(open('$EV/icepar_check.json'))['identical'] else 2)" || { echo "icepar の一致検査が不通過 → 止める"; exit 2; }
W="$P/local/parts_$PANEL/kroot/kaggle/working"
echo "$(date '+%F %T') ==== parts $PANEL"
env CUDA_VISIBLE_DEVICES=$GPU CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 P33_ICE_PAR=8 scripts/run_limited.sh --cores 16 \
  .venv_fwd/bin/python scripts/p033_parts.py --comp $P/panels/$PANEL --work $P/local/parts_$PANEL > $P/logs/parts_$PANEL.log 2>&1
echo "$(date '+%F %T') ==== score $PANEL"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p033_score.py --panel $PANEL --variants "$W/p033_variants.parquet" --out $EV | tee $P/logs/score_$PANEL.log
cp "$W/p033_parts_meta.json" $EV/parts_meta_$PANEL.json; cp "$W/p033_routes.parquet" $EV/routes_$PANEL.parquet
echo "$(date '+%F %T') ==== DONE"
