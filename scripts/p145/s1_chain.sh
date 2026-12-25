#!/usr/bin/env bash
# PROP-145 段 1 (p145-s1): R-fz の土台で pop の列の OOF → b と w → off の腕 → 採点 (CPU 8)。規則 experiments/evidence/p145-s1/rule.json
#   CASMI_OWNER=PROP-145 nohup scripts/notify_run.sh p145-s1 <log> -- bash scripts/p145/s1_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0 PYTHONPATH=src CASMI_MAX_WORKERS=8
R="scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p145/s1.py"
$R --stage oofpop
$R --stage b
$R --stage off
$R --stage score
echo S1_CHAIN_DONE
