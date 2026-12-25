#!/bin/bash
# PROP-070 gate 0 の chain: replay (mb116・e180_rest1172 を並走、e180_400 は済) → mi (3 panel) → score。各段の完了は出力の存在で確かめる
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
L=data/processed/p070/logs
export CUDA_VISIBLE_DEVICES=
CASMI_MAX_WORKERS=8 CASMI_CPU_FIRST=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p070_gate0.py --stage replay --panel mb116 > $L/replay_mb116.log 2>&1 &
P1=$!
CASMI_MAX_WORKERS=8 CASMI_CPU_FIRST=16 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p070_gate0.py --stage replay --panel e180_rest1172 > $L/replay_e180_rest1172.log 2>&1 &
P2=$!
wait $P1; wait $P2
for p in mb116 e180_400 e180_rest1172; do test -s data/processed/p070/g0/$p/p070_variants.parquet; done
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p070_gate0.py --stage mi > $L/mi.log 2>&1
for p in mb116 e180_400 e180_rest1172; do test -s data/processed/p070/g0/$p/p070_mi_variants.parquet; done
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p070_gate0.py --stage score > $L/score.log 2>&1
test -s experiments/evidence/p070-gate0/g0.json
echo CHAIN_OK
