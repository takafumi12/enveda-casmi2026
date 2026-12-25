#!/usr/bin/env bash
# PROP-102 段 1: 抽出の揺れの床 (自前 full を seed 1 で fragnet・derivation とも作り直す) → 照合をやり直す
#   CASMI_OWNER=PROP-102 nohup scripts/notify_run.sh p102-s1-floor data/processed/p102/s1/logs/floor.log -- scripts/p102_s1_floor.sh &
cd "$(dirname "$0")/.."
set -euo pipefail
scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p102_s1_fragnet.py --ver full --seed 1 --step sets,countA,featB,fitB
scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p102_s1_derivation.py --seed 1 --tag _s1
test -s data/processed/p102/tables/full_s1/res/derivation/prior_tables.pkl
scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p102_s1_compare.py
echo ALL DONE
