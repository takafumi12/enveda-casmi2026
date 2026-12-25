#!/usr/bin/env bash
# PROP-099 U4 の seed の床: seed 1・2 の head → E180 の qz (_s1・_s2・_c1) → 奇の iso (4 版を 1 回で) → 床。
#   nohup scripts/notify_run.sh p099-seed data/processed/p099/logs/seed_chain.log -- scripts/p099_seed_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p099/logs
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
for s in 1 2; do
  if [ ! -s data/processed/p099/heads_s$s.pt ]; then
    G=$(pick); echo "=== $(date '+%F %T') train seed $s (GPU $G)"
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_gpu/bin/python scripts/p099_g0.py --stage train \
      --seed $s --tag _s$s > $L/train_s$s.log 2>&1 || { tail -n 20 $L/train_s$s.log; exit 1; }
    grep "step': 11999" $L/train_s$s.log | cut -c1-200
  fi
done
G=$(pick); echo "=== $(date '+%F %T') qz (GPU $G)"
for t in _s1 _s2 _c1; do
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p099_g0.py --stage qz --panel e180_400 \
    --panel e180_rest1172 --tag $t > $L/qz_e180$t.log 2>&1 || { tail -n 20 $L/qz_e180$t.log; exit 1; }
done
for p in e180_400 e180_rest1172; do
  G=$(pick); echo "=== $(date '+%F %T') iso $p (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p099_frame.py --panel $p \
    --iso-heads ',_s1,_s2,_c1' > $L/iso_$p.log 2>&1 || { tail -n 20 $L/iso_$p.log; exit 1; }
done
.venv/bin/python scripts/p099_seedfloor.py | tail -n 25
echo "=== $(date '+%F %T') DONE"
