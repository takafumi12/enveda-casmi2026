#!/usr/bin/env bash
# PROP-103 段 1 O6 の再生: stage cands → 足りない GL/ICE を GPU で → 再生 e180_400・mb116 (scripts/p103_s1_replay6.py)
# → jnp_c1 の 3 本 (scripts/p103_s1_o6c1.sh) が済んでいれば採点 (scripts/p103_s1_o6_score.py)。済んでいなければ採点は飛ばす。
# 前段: scripts/p103_s1_e2o6_chain.sh (腕の eng_lists・合意の表) は済み。
#   python3 scripts/attention.py claim p103-s1-o6rest --owner PROP-103
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s1-o6rest data/processed/p103/logs/o6_rest.log -- scripts/p103_s1_o6_rest.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
L=$D/logs
EXTRA=${O6_REPLAY_EXTRA:-}
for a in o6s0 o6s1; do for p in e180_400 mb116; do test -s $D/e2o6/$a/e2k25/$p/p086_agree.json; done; done
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
if [ ! -s $D/replay_o6/cands/mb116/missing.json ]; then
  echo "=== $(date '+%F %T') cands"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay6.py --stage cands $EXTRA \
    > $L/o6_cands.log 2>&1 || { tail -n 30 $L/o6_cands.log; exit 1; }
  grep '^\[p103 o6 cands\]' $L/o6_cands.log | cut -c1-700
fi
if [ ! -s $D/replay_o6/add/mb116/gpu_meta.json ]; then
  G=$(pick)
  echo "=== $(date '+%F %T') gpu (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay6.py --stage gpu > $L/o6_gpu.log 2>&1 || { tail -n 30 $L/o6_gpu.log; exit 1; }
  grep '^\[p096 gpu\]' $L/o6_gpu.log | cut -c1-300
fi
for p in e180_400 mb116; do
  if [ -s $D/replay_o6/replay/$p/p103_variants.parquet ]; then echo "replay $p 済み"; continue; fi
  echo "=== $(date '+%F %T') replay $p"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay6.py --stage replay --panel $p $EXTRA \
    > $L/o6_replay_$p.log 2>&1 || { tail -n 30 $L/o6_replay_$p.log; exit 1; }
  grep '^\[p103 o6 replay\]' $L/o6_replay_$p.log | cut -c1-400
done
ok=1
for nm in s0 s1 floor; do test -s $D/c1/o6$nm/kroot/kaggle/working/submission.csv || ok=0; done
if [ $ok -eq 1 ]; then
  echo "=== $(date '+%F %T') score"
  CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s1_o6_score.py > $L/o6_score.log 2>&1 || { tail -n 30 $L/o6_score.log; exit 1; }
  grep -E '^(o6s0|o6s1|floor_c1) |^\[p103 o6\]' $L/o6_score.log | cut -c1-700
else
  echo "c1 がまだ (採点は c1 の後に scripts/p103_s1_o6_score.py)"
fi
echo "=== $(date '+%F %T') DONE"
