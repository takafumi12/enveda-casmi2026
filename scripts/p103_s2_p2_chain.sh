#!/usr/bin/env bash
# PROP-103 段 2 腕 P2 の後段 (10-26、p103-s2-rule): engine 1 の P2 の行・eval (e1/p2、assets_v1d) から
#   dcol (D seed 11・12、own3d_fix だけ) → rows_fn (fragnet = p102tables_v1/jh、rec = pool_v1) → ranker の学び直し (seed 0-3)・list・capture
#   → 並行: [再生 cands → gpu → replay e180_400・mb116 (腕 base_ag・p2s11・p2s12)] と [jnp_c1 の NB p103p2 を 2 腕 (GPU 2 枚)]
#   → 採点 p2_score.json (d̂₂ = −0.0065 + 2 本の平均の Pc を線 −0.0224 に)
# 落ちたら直して再起動すれば済んだ段を飛ばす (replay は出力があると assert で止まるので、落ちた panel の replay/<panel> を消してから)
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s2-p2 data/processed/p103/logs/s2_p2.log -- scripts/p103_s2_p2_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
S2=$D/s2
P2=$S2/p2
L=$D/logs
EV=experiments/evidence/p103-s2
CODE=$S2/assets_v1d/casmi26-p071-assets/casmi26-v4b-models/code
TREE=$S2/assets_v1d/casmi26-p071-assets
NB=$S2/nb/casmi26-p103p2/casmi26-p103p2.ipynb
COMP=data/processed/p093/diag/jnp_c1/comp
H17='# all molecules -> base lists'
declare -A SHA=([11]=d958e2508d408a3f3680afbbb66cc4b1180a5fd21d355163428ece031ade62bc [12]=7d9af121cca2723bb7e04c4f73b22171a5569fb45243de4f91b99f481bafb683)
test -s $NB && test -d $TREE && test -s $S2/queries_v1.parquet
n=$( (ls $S2/e1/p2/rows/own/rows/c*of24.pkl $S2/e1/p2/eval/own/*/c*of*.pkl 2>/dev/null || true) | wc -l)
[ "$n" -eq 34 ] || { echo "CHAIN_FAILED: e1/p2 の chunk が $n/34"; exit 1; }
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
echo "=== $(date '+%F %T') p103-s2-p2 start"

dcol() {   # $1 = seed
  local s=$1 G
  local need=0
  for p in rows e180_400 mb116 jnp_c1; do
    local want=4; [ $p = e180_400 ] && want=2; [ $p = rows ] && want=24
    local sub=eval/$p; [ $p = rows ] && sub=rows/rows
    local c; c=$( (ls $P2/dcol_s$s/own3d_fix/$sub/c*of*.pkl 2>/dev/null || true) | wc -l)
    [ "$c" -eq $want ] || need=1
  done
  [ $need -eq 0 ] && { echo "dcol s$s 済み"; return 0; }
  G=$(pick) || { echo "CHAIN_FAILED: dcol s$s の GPU"; return 1; }
  for p in rows e180_400 mb116 jnp_c1; do
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 P103_DCOL_SRC=$S2/e1/p2 P103_DCOL_OUT=$P2/dcol_s$s P103_DCOL_VARIANTS=own3d_fix \
      P103_OWN_D=$S2/dft_v1/own_d_s$s/dft_ema.pt P103_OWN_D_SHA=${SHA[$s]} P103_QUERIES=$S2/queries_v1.parquet \
      scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_dcol.py --set $p > $L/s2_p2_dcol_s${s}_$p.log 2>&1 \
      || { echo "CHAIN_FAILED: dcol s$s $p"; return 1; }
  done
  echo "dcol s$s ok"
}
dcol 11 & PA=$!
sleep 20
dcol 12 & PB=$!
wait $PA || { echo "CHAIN_FAILED: dcol s11"; exit 1; }
wait $PB || { echo "CHAIN_FAILED: dcol s12"; exit 1; }
echo "=== $(date '+%F %T') dcol ok"

rowsfn() {   # $1 = seed
  local s=$1
  if [ ! -s $P2/rows_fn_s$s/rows_fn_log_own3d_fix.json ]; then
    P103_CODE=$CODE P103_POOL=$S2/tables_v1/pool P103_TAB=$S2/p102tables_v1 P103_DCOL_ROOT=$P2/dcol_s$s \
      P103_ROWS_OUT=$P2/rows_fn_s$s CASMI_MAX_WORKERS=12 \
      scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p102_s1_rows_fn.py --tables jh --src dcol:own3d_fix > $L/s2_p2_rowsfn_s$s.log 2>&1 \
      || { echo "CHAIN_FAILED: rows_fn s$s"; return 1; }
  fi
  local c; c=$( (ls $P2/rows_fn_s$s/jh_own3d_fix/rows/rows/c*of24.pkl $P2/rows_fn_s$s/jh_own3d_fix/eval/*/c*of*.pkl 2>/dev/null || true) | wc -l)
  [ "$c" -eq 34 ] || { echo "CHAIN_FAILED: rows_fn s$s の出力が $c/34"; return 1; }
}
rowsfn 11 & PA=$!
rowsfn 12 & PB=$!
wait $PA || { echo "CHAIN_FAILED: rows_fn s11"; exit 1; }
wait $PB || { echo "CHAIN_FAILED: rows_fn s12"; exit 1; }
echo "=== $(date '+%F %T') rows_fn ok"

if [ ! -s $P2/rankers/p2s12.pkl ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p103_s2_p2rk.py --stage train > $L/s2_p2_train.log 2>&1 \
    || { tail -n 20 $L/s2_p2_train.log; echo "CHAIN_FAILED: train"; exit 1; }
fi
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s2_p2rk.py --stage lists > $L/s2_p2_lists.log 2>&1 \
  || { tail -n 20 $L/s2_p2_lists.log; echo "CHAIN_FAILED: lists"; exit 1; }
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p103_s2_p2rk.py --stage capture >> $L/s2_p2_lists.log 2>&1 \
  || { tail -n 20 $L/s2_p2_lists.log; echo "CHAIN_FAILED: capture"; exit 1; }
for a in p2s11 p2s12; do test -s $P2/c1/${a}_capture.pkl || { echo "CHAIN_FAILED: capture $a が無い"; exit 1; }; done
grep -h '^\[p2 ' $L/s2_p2_train.log $L/s2_p2_lists.log | cut -c1-600 || true
echo "=== $(date '+%F %T') train・lists・capture ok"

c1() {   # $1 = 腕
  local a=$1 W=$S2/c1/$1 G
  if [ -s $W/kroot/kaggle/working/submission.csv ]; then echo "c1 $a 済み"; return 0; fi
  G=$(pick) || { echo "CHAIN_FAILED: c1 $a の GPU"; return 1; }
  echo "=== $(date '+%F %T') c1 $a (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb $NB --comp $COMP --work $W \
    --input casmi26-p096-q=data/processed/kaggle_assets/casmi26-p096-q --input casmi26-p071-assets=$TREE \
    --inject "$H17=$P2/c1/${a}_capture.pkl" \
    --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p102/c1/own3d_fix_q/run.json > $L/s2_p2_c1_$a.log 2>&1 \
    || { tail -n 30 $L/s2_p2_c1_$a.log; return 1; }
  grep -h "HEALTH_OK\|HEALTH_FAIL\|BIO_OK\|BIO_FAIL\|PCL_OK\|PCL_FAIL" $W/run.log | cut -c1-200 || true
  test -s $W/kroot/kaggle/working/submission.csv
  echo "=== $(date '+%F %T') c1 $a DONE"
}
lane_c1() {
  c1 p2s11 & local X=$!
  sleep 30
  c1 p2s12 & local Y=$!
  wait $X || return 1
  wait $Y || return 1
}
lane_c1 > $L/s2_p2_lane_c1.log 2>&1 & PC=$!

RENV="P103_RARMS=p2s11=$P2/lists_p2s11,p2s12=$P2/lists_p2s12 P103_ROUT=$S2/replay_p2"
lane_replay() {
  for p in e180_400 mb116; do
    if [ ! -s $S2/replay_p2/cands/$p/cands_meta.json ]; then
      env $RENV CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage cands --panel $p \
        > $L/s2_p2_cands_$p.log 2>&1 || { tail -n 20 $L/s2_p2_cands_$p.log; return 1; }
    fi
  done
  echo "=== $(date '+%F %T') cands ok"
  local G; G=$(pick) || return 1
  env $RENV CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage gpu \
    > $L/s2_p2_gpu.log 2>&1 || { tail -n 20 $L/s2_p2_gpu.log; return 1; }
  echo "=== $(date '+%F %T') gpu ok"
  for p in e180_400 mb116; do
    if [ ! -s $S2/replay_p2/replay/$p/p103_variants.parquet ]; then
      env $RENV CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage replay --panel $p \
        > $L/s2_p2_replay_$p.log 2>&1 || { tail -n 20 $L/s2_p2_replay_$p.log; return 1; }
    fi
    grep -h "ALL DONE\|diff_vs_o12" $L/s2_p2_replay_$p.log | cut -c1-300 || true
  done
}
lane_replay > $L/s2_p2_lane_replay.log 2>&1 & PR=$!
wait $PR || { tail -n 20 $L/s2_p2_lane_replay.log; echo "CHAIN_FAILED: replay の lane (log $L/s2_p2_lane_replay.log)"; exit 1; }
echo "=== $(date '+%F %T') replay ok"
wait $PC || { tail -n 20 $L/s2_p2_lane_c1.log; echo "CHAIN_FAILED: c1 の lane (log $L/s2_p2_lane_c1.log)"; exit 1; }
echo "=== $(date '+%F %T') c1 ok"

CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s2_p2_score.py > $L/s2_p2_score.log 2>&1 \
  || { tail -n 30 $L/s2_p2_score.log; echo "CHAIN_FAILED: score"; exit 1; }
grep -E '^(p2s11|p2s12|p2avg) − base_ag|^\[p103 s2 p2\]|^floor_c1' $L/s2_p2_score.log | cut -c1-700
echo "=== $(date '+%F %T') p103-s2-p2 DONE"
