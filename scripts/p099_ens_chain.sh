#!/usr/bin/env bash
# PROP-099 案 B (規則 p099-ens-rule): seed 3〜10 の head (1・2 は p099-impl-seed のもの) → 全 panel の qz → E180 奇の iso (群: gate0・e15・e610・単独 10 本) → 床。
#   nohup scripts/notify_run.sh p099-ens data/processed/p099/logs/ens_chain.log -- scripts/p099_ens_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p099/logs
MR=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
G=$(pick); echo "=== $(date '+%F %T') train (GPU $G)"
for s in 3 4 5 6 7 8 9 10; do
  if [ ! -s data/processed/p099/heads_s$s.pt ]; then
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_gpu/bin/python scripts/p099_g0.py --stage train \
      --seed $s --tag _s$s > $L/train_s$s.log 2>&1 || { tail -n 20 $L/train_s$s.log; exit 1; }
    echo "seed $s: $(grep "step': 11999" $L/train_s$s.log | cut -c1-120)"
  fi
done
echo "=== $(date '+%F %T') qz (GPU $G)"
for s in 1 2 3 4 5 6 7 8 9 10; do
  [ -s data/processed/p099/qz/mb116_s$s.npz ] || CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p099_g0.py --stage qz \
    --panel e180_400 --panel e180_rest1172 --panel mb116 --tag _s$s > $L/qz_ens_s$s.log 2>&1 || { tail -n 20 $L/qz_ens_s$s.log; exit 1; }
  [ -s data/processed/p099/qz/jnp_c1_s$s.npz ] || CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p099_g0.py --stage qz \
    --panel jnp_c1 --test $MR/data/processed/p093/diag/jnp_c1/comp/test.parquet --tag _s$s > $L/qz_jnp_s$s.log 2>&1 || { tail -n 20 $L/qz_jnp_s$s.log; exit 1; }
done
GR='gate0=;e15=_s1+_s2+_s3+_s4+_s5;e610=_s6+_s7+_s8+_s9+_s10'
for s in 1 2 3 4 5 6 7 8 9 10; do GR="$GR;s$s=_s$s"; done
for p in e180_400 e180_rest1172; do
  G=$(pick); echo "=== $(date '+%F %T') iso $p (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p099_frame.py --panel $p \
    --iso-heads "$GR" --out-tag _ens > $L/iso_ens_$p.log 2>&1 || { tail -n 20 $L/iso_ens_$p.log; exit 1; }
done
.venv/bin/python scripts/p099_ensfloor.py | grep -E '"(e15|floor|two_floor|pass_ens|mismatch)"'
echo "=== $(date '+%F %T') DONE"
