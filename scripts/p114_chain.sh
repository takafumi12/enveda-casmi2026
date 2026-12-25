#!/bin/bash
# PROP-114 段 2b: 全 spec の腕の再生 (p114_replay --arms all --tag map) を順に。1 spec でも落ちたら止める
set -e
cd "$(dirname "$0")/.."
for s in ${P114_SPECS:-e180_400 rest_0 rest_1 rest_2 jnp_c1 mm2a_0 mm2a_1 mm2a_2 mb32}; do
  if [ -f "data/processed/p114/replay/$s/map/rows.parquet" ]; then echo "[chain] $s 済み"; continue; fi
  rm -rf "data/processed/p114/replay/$s/map"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p114_replay.py --spec "$s" --arms all --tag map --workers 16
done
echo "[chain] p114 replay ALL SPECS DONE"
