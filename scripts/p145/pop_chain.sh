#!/usr/bin/env bash
# PROP-145 知名度の筋の検査 (2) (p145-pop-arms): mono・clip の C → OOF (pop・mono・clip・base4) → 足し算の腕 → 採点 (CPU 8)
#   CASMI_OWNER=PROP-145 nohup scripts/notify_run.sh p145-pop <log> -- bash scripts/p145/pop_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export P136XR_VAR=R PYTHONHASHSEED=0 PYTHONPATH=src CASMI_MAX_WORKERS=8
R="scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p145/pop.py"
$R --stage oof --arm base4
for A in mono clip; do $R --stage fit --arm $A; done
for A in pop mono clip; do $R --stage oof --arm $A; done
$R --stage off
$R --stage score
