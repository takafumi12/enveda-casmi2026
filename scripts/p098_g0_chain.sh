#!/usr/bin/env bash
# PROP-098 gate 0 の chain: engine 2 の cosw を jnp_c1・jnp_c2 で並走 (GPU 2 枚) → 採点 → jnp_c1 の近傍の仕組み (mech)
#   nohup scripts/notify_run.sh p098-g0 data/processed/p098/g0/chain.log -- bash scripts/p098_g0_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
LOGD=data/processed/p098/g0; mkdir -p "$LOGD"
run_e2() {
  local name=$1
  local gpu; gpu=$(scripts/gpu_pick.sh)
  CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p098_g0.py --stage e2 --name "$name" > "$LOGD/e2_$name.log" 2>&1
}
run_e2 jnp_c1 & p1=$!
sleep 60
run_e2 jnp_c2 & p2=$!
wait $p1; wait $p2
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p098_g0.py --stage score > "$LOGD/score.log" 2>&1
gpu=$(scripts/gpu_pick.sh)
CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p098_g0.py --stage mech > "$LOGD/mech.log" 2>&1
echo "p098 g0 chain 完了"
