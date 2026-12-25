#!/usr/bin/env bash
# PROP-103 段 2 腕 P1 の後段 (新しい並びの pool_v1、p103-s2-p1reord の後):
#   (1) 枠の r-meter を窓の pool = tables_v1/pool で (P096_POOL、pctier・知名度は base = r2pc_q と同じ設定) → data/processed/p103/s2/r2pc_p1
#   (2) engine 2 の合意の表を枠 p1 で作り直す (scripts/p103_s1_e2ag.py --arm p1) → data/processed/p103/e2ag/p1
#   (3) 再生 (scripts/p103_s2_replay.py: cands → gpu → replay e180_400・mb116、腕 base_ag・p1)
# 済んだ段は飛ばす。jnp_c1 (NB を assets_v1 で) と採点はこの chain に入れていない。
#   python3 scripts/attention.py claim p103-s2-p1rest --owner PROP-103
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s2-p1rest data/processed/p103/logs/s2_p1rest.log -- scripts/p103_s2_p1rest_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
S2=$D/s2
L=$D/logs
POOL=$S2/tables_v1/pool
test -s $POOL/pool_meta.parquet && test -s $POOL/pool_fp.npy && test -s $POOL/fp_bits.npy
for p in e180_400 mb116; do test -s $S2/p1/lists/$p.json; done
mkdir -p $L $S2/r2pc_p1
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
# (1) r-meter
for p in mb116 e180_400; do
  if [ -s $S2/r2pc_p1/$p.json ]; then echo "rmeter $p 済み"; continue; fi
  G=$(pick)
  echo "=== $(date '+%F %T') rmeter $p (GPU $G)"
  P096_NO_ISO=1 P096_POOL=$POOL CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 \
    scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_rmeter.py --panel $p --c 0.975471 --arms AB,Q --out $S2/r2pc_p1 \
    > $L/s2_p1_rmeter_$p.log 2>&1 || { tail -n 30 $L/s2_p1_rmeter_$p.log; exit 1; }
  grep '^\[p096 r0\]' $L/s2_p1_rmeter_$p.log | cut -c1-600 || true
done
# (2) 合意の表
if [ -s $D/e2ag/p1/e2k25/mb116/p103_check.json ] && [ -s $D/e2ag/p1/e2k25/e180_400/p103_check.json ]; then
  echo "e2ag p1 済み"
else
  G=$(pick)
  echo "=== $(date '+%F %T') e2ag p1 (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \
    scripts/p103_s1_e2ag.py --arm p1 --panel mb116 --panel e180_400 > $L/s2_p1_e2ag.log 2>&1 || { tail -n 30 $L/s2_p1_e2ag.log; exit 1; }
  grep '^\[p103 e2ag\]' $L/s2_p1_e2ag.log | cut -c1-500 || true
fi
# (3) 再生
R=$S2/replay_p1
if [ ! -s $R/cands/mb116/missing.json ] || [ ! -s $R/cands/e180_400/missing.json ]; then
  echo "=== $(date '+%F %T') cands"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage cands \
    > $L/s2_p1_cands.log 2>&1 || { tail -n 30 $L/s2_p1_cands.log; exit 1; }
  grep '^\[p103 s2 p1 cands\]' $L/s2_p1_cands.log | cut -c1-900 || true
fi
if [ ! -s $R/add/mb116/gpu_meta.json ]; then
  G=$(pick)
  echo "=== $(date '+%F %T') gpu (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage gpu \
    > $L/s2_p1_gpu.log 2>&1 || { tail -n 30 $L/s2_p1_gpu.log; exit 1; }
  grep '^\[p096 gpu\]' $L/s2_p1_gpu.log | cut -c1-300 || true
fi
for p in e180_400 mb116; do
  if [ -s $R/replay/$p/p103_variants.parquet ]; then echo "replay $p 済み"; continue; fi
  echo "=== $(date '+%F %T') replay $p"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage replay --panel $p \
    > $L/s2_p1_replay_$p.log 2>&1 || { tail -n 30 $L/s2_p1_replay_$p.log; exit 1; }
  grep '^\[p103 s2 p1 replay\]' $L/s2_p1_replay_$p.log | cut -c1-400 || true
done
echo "=== $(date '+%F %T') p103-s2-p1rest DONE"
