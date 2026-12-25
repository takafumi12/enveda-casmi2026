#!/usr/bin/env bash
# PROP-103 段 1 O1・O2: 枠の r-meter を自前の pubchem_idx (P096_PCDIR) と自前の知名度 (CASMI_POP_DIR) で回し直す (mb116 → e180_400)。
# 入力は scripts/p103_s1_pctier.py が作る data/processed/p103/o12/{pctier,pop}。腕 AB・Q、c と qtags は p102 の r2pc_q と同じ。
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s1-o12-rmeter data/processed/p103/logs/o12_rmeter.log -- scripts/p103_s1_o12_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
test -e $D/o12/pctier/pc_smiles.npy && test -e $D/o12/pop/pc_lsid.npy
mkdir -p $D/logs $D/r2pc_o12
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
for p in mb116 e180_400; do
  test -s $D/r2pc_o12/$p.json && { echo "skip $p (済み)"; continue; }
  G=$(pick)
  echo "=== $(date '+%F %T') rmeter $p (GPU $G)"
  P096_NO_ISO=1 P096_PCDIR=$D/o12/pctier CASMI_POP_DIR=$D/o12/pop CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 \
    scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_rmeter.py --panel $p --c 0.975471 --arms AB,Q --out $D/r2pc_o12 \
    > $D/logs/o12_rmeter_$p.log 2>&1 || { tail -n 30 $D/logs/o12_rmeter_$p.log; exit 1; }
  grep '^\[p096 r0\]' $D/logs/o12_rmeter_$p.log | cut -c1-600
done
echo "=== $(date '+%F %T') DONE"
