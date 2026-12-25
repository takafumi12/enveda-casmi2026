#!/usr/bin/env bash
# PROP-101: 学び直し (済んだ腕は scores/ の cache を使う) → 採点
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p101_e2.py --stage fit
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p101_e2.py --stage score
echo "p101 chain2 done"
