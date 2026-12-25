#!/usr/bin/env bash
# PROP-050: judge の評価 → 読み (p050_chain.sh の後段だけ。fine-tune 16 本の .pt を前提)
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p050/logs
CUDA_VISIBLE_DEVICES= CASMI_CPU_FIRST=8 CASMI_MAX_WORKERS=30 scripts/run_limited.sh --cores 30 .venv_gpu/bin/python scripts/p050_eval.py --stage judge > "$L/judge.log" 2>&1
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p050_read.py --stage judge > experiments/evidence/p050-judge/read_stdout.txt 2>&1
grep -E '"verdict"|"integrate"' experiments/evidence/p050-judge/read.json
echo CHAIN_OK
