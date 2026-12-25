#!/usr/bin/env bash
# PROP-102 段 0 (縮めた腕) の全段の再生の chain: 枠 Q (pc_fz つき) を作り直し → 足りない GL/ICE を数え → GPU で付け → p097 の上で全段の再生 (4 腕)。
#   CASMI_OWNER=PROP-102 nohup scripts/notify_run.sh p102-replay data/processed/p102/logs/replay_chain.log -- scripts/p102_replay_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p102/logs
R2=$(cd data/processed && pwd -P)/p102/r2pc_q
pick() { for k in $(seq 1 60); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
G=$(pick)
for p in e180_400 mb116; do
  if [ ! -s $R2/$p.json ]; then
    echo "=== $(date '+%F %T') 枠 Q の作り直し $p (GPU $G)"
    P096_NO_ISO=1 CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_rmeter.py \
      --panel $p --c 0.975471 --arms AB,Q --out $R2 > $L/r2pc_q_$p.log 2>&1 || { tail -n 30 $L/r2pc_q_$p.log; exit 1; }
    grep -v '^  r0' $L/r2pc_q_$p.log | tail -n 2 | cut -c1-300
  fi
done
echo "=== $(date '+%F %T') cands"
CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_replay.py --stage cands
G=$(pick)
echo "=== $(date '+%F %T') gpu (GPU $G)"
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_replay.py --stage gpu
for p in e180_400 mb116; do
  echo "=== $(date '+%F %T') replay $p"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_replay.py --stage replay --panel $p \
    > $L/replay_$p.log 2>&1 || { tail -n 30 $L/replay_$p.log; exit 1; }
  grep '^\[p102 replay\]' $L/replay_$p.log | cut -c1-300
done
echo "=== $(date '+%F %T') DONE"
