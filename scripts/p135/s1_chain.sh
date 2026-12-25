#!/usr/bin/env bash
# PROP-135 段 1: C_a を OOF つきで作り直す → 守り (A′・D_r3・C_a) → I7 の後の snapshot と比べる。前段 (prep.py・snap take) は済みの前提
# usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 bash scripts/p135/s1_chain.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
M=/path/to/enveda
export P133F_OUT=$M/data/processed/p135/fit P133F_EV=$PWD/experiments/evidence/p135-s1 P133J_EV=$PWD/experiments/evidence/p135-s1
export CASMI_MAX_WORKERS=16
test -f $M/data/processed/p135/i7_before.json
test -f $P133F_EV/inputs.json
echo "== fit C_a (OOF つき) $(date)"
.venv/bin/python scripts/p133/fit_arms.py --stage arm --arm C_a
echo "== guard $(date)"
.venv/bin/python scripts/p135/guard_ca.py A_prime,D_r3,C_a
echo "== I7 $(date)"
.venv/bin/python scripts/p135/snap.py take $M/data/processed/p135/i7_after.json
.venv/bin/python scripts/p135/snap.py cmp $M/data/processed/p135/i7_before.json $M/data/processed/p135/i7_after.json $P133F_EV/i7.json
echo "S1_CHAIN_DONE $(date)"
