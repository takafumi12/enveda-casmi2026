#!/usr/bin/env bash
# PROP-120: p120_smi の lane ごとの表ができた順に p120_glice を回す (GPU 1 枚)。smi の process が消えて表が無ければ失敗で抜ける。
# usage: CASMI_OWNER=PROP-120 nohup scripts/notify_run.sh p120-glice <log> -- bash scripts/p120_glice_chain.sh <smi の PID> &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
SPID=$1
LANES="mb32 e180_400 rest_0 rest_1 rest_2 jnp_c1 mm2a_0 mm2a_1 mm2a_2 h h_c1"
G=$(scripts/gpu_pick.sh) || { echo "GPU が空いていない"; exit 3; }
echo "GPU=$G"
for L in $LANES; do
  F=data/processed/p120/smi/$L.parquet
  while [ ! -f "$F" ]; do
    if ! kill -0 "$SPID" 2>/dev/null; then sleep 5; [ -f "$F" ] || { echo "smi が終わったのに $F が無い"; exit 1; }; fi
    sleep 30
  done
  sleep 5
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p120_glice.py --lanes "$L" || exit $?
done
echo "p120 glice chain done"
