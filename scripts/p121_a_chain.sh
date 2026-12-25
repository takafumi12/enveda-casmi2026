#!/bin/bash
# PROP-121 段 1 (c): A′ を 9 lane で作り (p121_a.py、.venv_fwd)、a_out との差を集計する (p121_cmp.py、.venv)。済んだ lane は飛ばす
set -e
cd "$(dirname "$0")/.."
LANES=${P121_LANES:-e180_400 mb32 rest_0 rest_1 rest_2 jnp_c1 mm2a_0 mm2a_1 mm2a_2}
for s in $LANES; do
  if [ ! -f data/processed/p121/a0/A/${s}_meta.json ]; then
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=30 scripts/run_limited.sh --cores 30 .venv_fwd/bin/python scripts/p121_a.py --lanes "$s"
  fi
done
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p121_cmp.py --lanes "$(echo $LANES | tr ' ' ',')"
echo "[p121 a chain] ALL DONE"
