#!/usr/bin/env bash
# PROP-147 段 0 G-mech (a): stack の腕 3 rep (rep 0 は 1x も) を並行 → 採点 (evidence p147-s0/gmech_a.json)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0 PYTHONPATH=$PWD/src CASMI_MAX_WORKERS=4
L=data/processed/p147/logs/gmech; mkdir -p $L
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p147/gmech.py --stage arms --rep 0 --frac 0.25,0.5,1.0 > $L/rep0.log 2>&1 &
p0=$!
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p147/gmech.py --stage arms --rep 1 > $L/rep1.log 2>&1 &
p1=$!
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p147/gmech.py --stage arms --rep 2 > $L/rep2.log 2>&1 &
p2=$!
wait $p0; wait $p1; wait $p2
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p147/gmech.py --stage score > $L/score.log 2>&1
echo "p147-gmech DONE"
