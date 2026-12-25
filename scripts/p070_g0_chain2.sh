#!/bin/bash
# PROP-070 gate 0 の再実行: e180_rest1172 の replay (key → SMILES の選び方を p046 の最終 list 優先に修正) → mi → score
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
L=data/processed/p070/logs
export CUDA_VISIBLE_DEVICES=
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p070_gate0.py --stage replay --panel e180_rest1172 > $L/replay_e180_rest1172.log 2>&1
for p in mb116 e180_400 e180_rest1172; do test -s data/processed/p070/g0/$p/p070_variants.parquet; done
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p070_gate0.py --stage mi > $L/mi.log 2>&1
for p in mb116 e180_400 e180_rest1172; do test -s data/processed/p070/g0/$p/p070_mi_variants.parquet; done
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p070_gate0.py --stage score > $L/score.log 2>&1
test -s experiments/evidence/p070-gate0/g0.json
echo CHAIN_OK
