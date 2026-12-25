#!/usr/bin/env bash
# PROP-044 gate 0: runner の K = 25 / 100 (ρ 用、E180 200 分子・MB116) → K = 100 (E180 1,572) → 集計 (scripts/p044_g0.py analyze)。
# 起動: CUDA_VISIBLE_DEVICES=<空き GPU> CASMI_MEM_GB=0 nohup scripts/notify_run.sh p044-g0 data/processed/p044/g0/logs/chain.log -- \
#         scripts/run_limited.sh --cores 16 bash scripts/p044_g0_chain.sh &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W=$ROOT/data/processed/p044/g0
A=$ROOT/data/processed/kaggle_assets
V3CODE=$A/casmi26-p026-b420-assets/casmi26-v3-models/code
V3MOD=$A/casmi26-p026-b420-assets/casmi26-v3-models
POOL=$A/casmi26-p026-b420-assets/casmi26-v2-pool
PC=$A/casmi26-p026-pctier
export CASMI_POP_DIR=$A/casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior CASMI_POP_LAM=0.25 CASMI_POP_UNION=200
PAN=$ROOT/data/processed/p033/panels
mkdir -p "$W/out" "$W/logs"
cd "$ROOT"

run() {  # name K test.parquet n_workers
  local name=$1 k=$2 test=$3 nw=$4
  if [ -s "$W/out/$name.json" ]; then echo "[p044-g0] $name は既にある → 飛ばす"; return; fi
  echo "[p044-g0] $(date +%T) $name start (K=$k, nw=$nw)"
  .venv_fwd/bin/python "$W/k$k/pc_runner.py" "$V3CODE" "$V3MOD" "$POOL" "$PC" "$test" "$W/out/$name.json.tmp" "$nw" > "$W/logs/$name.log" 2>&1
  mv "$W/out/$name.json.tmp" "$W/out/$name.json"
  echo "[p044-g0] $(date +%T) $name done: $(tail -1 "$W/logs/$name.log")"
}

run rho_e180_k25 25 "$W/rho_e180/test.parquet" 8
run rho_e180_k100 100 "$W/rho_e180/test.parquet" 8
run rho_mb116_k25 25 "$PAN/mb116/test.parquet" 8
run rho_mb116_k100 100 "$PAN/mb116/test.parquet" 8
run k100_e180_400 100 "$PAN/e180_400/test.parquet" 16
run k100_e180_rest1172 100 "$PAN/e180_rest1172/test.parquet" 16
.venv/bin/python scripts/p044_g0.py analyze --out "$ROOT/experiments/evidence/p044-g0/"
test -s "$ROOT/experiments/evidence/p044-g0/g0.json"
echo "[p044-g0] DONE"
