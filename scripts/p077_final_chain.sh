#!/usr/bin/env bash
# PROP-077 段 4 の記述: E180・MB116 の最終 list に MAGMa の点を付ける (3 panel を順に、成果物があれば飛ばす)
set -euo pipefail
cd "$(dirname "$0")/.."
for p in e180_400 mb116 e180_rest1172; do
  [ -f "data/processed/p077/$p/info.json" ] && continue
  CASMI_MAX_WORKERS=24 scripts/run_limited.sh --cores 24 .venv_fwd/bin/python scripts/p077_magma.py --set "$p"
done
