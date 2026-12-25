#!/usr/bin/env bash
# PROP-143 段 1 (p143-rule の後): (0) R-fzviews の featx・prep (1) identity の学び直し 1 本 (R-fz NPX_r1_h0 を既存の seed で、ident0)
# (2) 提出用の C NP_full@R-fz (16 seed、final_train で台帳に) (3) 新しい seed (SEEDS16[8:16]) の R-fz・NPX@R の交差 10 本ずつ (s8)
# (4) 記述の腕 R-fzviews の交差 10 本 (既存の 8 seed) を 8 コアずつ 2 本並べて学ぶ → final_theta → fzviews の score_fam → 判定の器 s1_score.py
# 器は scripts/p136/fit_xr.py。済んだ腕は飛ばす (落ちたら同じ命令で再開できる)
# usage: CASMI_OWNER=PROP-143 nohup scripts/notify_run.sh p143-s1 data/processed/p143/logs/s1/chain.log -- scripts/run_limited.sh --cores 16 bash scripts/p143/s1_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export CASMI_MAX_WORKERS=8 PYTHONPATH=$PWD/src PYTHONHASHSEED=0
EVB=experiments/evidence/p143-s1/fit_xr
LG=data/processed/p143/logs/s1
mkdir -p $LG
fit() { .venv/bin/python scripts/p136/fit_xr.py "$@"; }
if [ ! -f data/processed/p143/fit_xr/R-fzviews/p133/train.parquet ]; then
  P136XR_VAR=R-fzviews fit --stage featx > $LG/featx_fzviews.log 2>&1
  P136XR_VAR=R-fzviews fit --stage prep > $LG/prep_fzviews.log 2>&1
fi
echo "== featx・prep 済み $(date)"
arm() {  # arm <VAR> <TAG|-> <SEED0> <REG> <name> <nseed>
  local v=$1 t=$2 s0=$3 rg=$4 a=$5 n=$6 d
  [ "$t" = - ] && t=""
  d=$EVB/$v${t:+_$t}/arms/$a.json
  if [ -f $d ]; then echo "== skip $v $t $a (済み)"; return 0; fi
  echo "== arm $v ${t:-old} $a $(date)"
  if [ "$rg" = 1 ]; then
    P136XR_VAR=$v P143_TAG=$t P143_SEED0=$s0 P136XR_REG=1 fit --stage arm --arm $a --nseed $n
  else
    P136XR_VAR=$v P143_TAG=$t P143_SEED0=$s0 fit --stage arm --arm $a --nseed $n
  fi
}
ARMS=(NPX_r1_h0 NPX_r1_h1 NPX_r2_h0 NPX_r2_h1 NPX_r3_h0 NPX_r3_h1 NPX_r4_h0 NPX_r4_h1 NPX_r6_h0 NPX_r6_h1)
JOBS=("R-fz ident0 0 0 NPX_r1_h0 8" "R-fz final 0 1 NP_full 16")
for a in "${ARMS[@]}"; do JOBS+=("R-fz s8 8 0 $a 8" "R s8 8 0 $a 8"); done
for a in "${ARMS[@]}"; do JOBS+=("R-fzviews - 0 0 $a 8"); done
worker() {  # worker <k>  (k = 0..1)
  local k=$1 i=0
  for j in "${JOBS[@]}"; do
    if [ $((i % 2)) -eq $k ]; then arm $j; fi
    i=$((i + 1))
  done
  echo "== worker $k done $(date)"
}
worker 0 > $LG/w0.log 2>&1 & p0=$!
worker 1 > $LG/w1.log 2>&1 & p1=$!
rc=0
wait $p0 || rc=1
wait $p1 || rc=$((rc + 2))
tail -n 2 $LG/w0.log $LG/w1.log
[ $rc -eq 0 ] || { echo "S1_CHAIN_FAILED rc=$rc"; exit 1; }
export CASMI_MAX_WORKERS=16
[ -f experiments/evidence/p143-s1/final_theta.json ] || P136XR_VAR=R-fz P143_TAG=final P136XR_REG=1 fit --stage final_theta > $LG/final_theta.log 2>&1
[ -f experiments/evidence/p143-s1/s3_4_fam/fzviews.json ] || P136XR_VAR=R-fzviews fit --stage score_fam > $LG/score_fzviews.log 2>&1
[ -f experiments/evidence/p143-s1/s1.json ] || P136XR_VAR=R-fz .venv/bin/python scripts/p143/s1_score.py > $LG/s1_score.log 2>&1
tail -n 2 $LG/final_theta.log $LG/score_fzviews.log $LG/s1_score.log
echo "S1_CHAIN_DONE $(date)"
