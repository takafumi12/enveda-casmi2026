#!/usr/bin/env bash
# PROP-096 段 2 の全段の再生の chain: AB + Q の枠 (pc_fz つき) を作り直し → 足りない GL/ICE を数え → GPU で付け → p097 の上で全段の再生。
#   nohup scripts/notify_run.sh p096-s2 data/processed/p096/logs/s2_chain.log -- scripts/p096_s2_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p096/logs
pick() { for k in $(seq 1 60); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
G=$(pick)
for p in e180_400 e180_rest1172 mb116; do
  if [ ! -s data/processed/p096/r2pc/$p.json ]; then
    echo "=== $(date '+%F %T') 枠の作り直し $p (GPU $G)"
    P096_NO_ISO=1 CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_rmeter.py \
      --panel $p --c 0.975471 --arms AB,ABQ --out r2pc > $L/r2pc_$p.log 2>&1 || { tail -n 30 $L/r2pc_$p.log; exit 1; }
    grep -v '^  r0' $L/r2pc_$p.log | tail -n 2 | cut -c1-300
  fi
done
echo "=== $(date '+%F %T') cands"
CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p096_replay.py --stage cands
G=$(pick)
echo "=== $(date '+%F %T') gpu (GPU $G)"
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p096_replay.py --stage gpu
for p in e180_400 e180_rest1172 mb116; do
  echo "=== $(date '+%F %T') replay $p"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p096_replay.py --stage replay --panel $p \
    > $L/replay_$p.log 2>&1 || { tail -n 30 $L/replay_$p.log; exit 1; }
  tail -n 3 $L/replay_$p.log | cut -c1-300
done
echo "=== $(date '+%F %T') DONE"
