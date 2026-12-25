#!/usr/bin/env bash
# PROP-106 段 1 (`p106-s1-rule`): 組 s12〜s14 を作る。GPU 3 本の lane で D を学び、続けて dcol (D7 の作り直し) を同じ GPU で。
#   lane A: D 測る版 s13 → dcol (行 + eval 3 panel) → [rows_fn → ranker nodv s13 (CPU、背景)] → D 提出版 s14 → dcol (eval)
#   lane B: D 測る版 s14 → dcol (行 + eval)       → [rows_fn → ranker nodv s14 (CPU、背景)] → D 提出版 s13 → dcol (eval)
#   lane C: D 提出版 s12 → dcol (eval) → D 提出版 s11 (既存) の dcol (eval)
#   CPU: 学び方の identity (s11) → ranker nodv s12 (行は p103/s2/p2/rows_fn_s12)
# D の受け入れ: hist の最終 mb116_mrr ≥ 0.601 (割ったら D_ACCEPT_FAIL で止める、seed の差し替えは runner が手で)
# 出力: data/processed/p106/{dcol_s<s>,rows_fn_s<s>,dcolfull_s<s>,rankers}、D は p103/s2/dft_v1/own_d_s<s>・p103/s3/dft_full_v1/own_d_full_s<s>
# 落ちたら直して再起動すれば済んだ段を飛ばす
#   CASMI_OWNER=PROP-106 nohup scripts/notify_run.sh p106-s1 data/processed/p106/logs/s1.log -- scripts/p106_s1_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
S2=$D/s2
DM=$S2/dft_v1
DF=$D/s3/dft_full_v1
O=$(realpath data)/processed/p106
L=$O/logs
CODE=$S2/assets_v1d/casmi26-p071-assets/casmi26-v4b-models/code
mkdir -p $L $O/rankers
test -s $DM/prep.json && test -s $DF/prep.json && test -s $S2/queries_v1.parquet && test -d $CODE
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
echo "=== $(date '+%F %T') p106-s1 start"

dft() {   # dft <G> <dir> <name> <seed>
  local G=$1 dir=$2 nm=$3 s=$4
  if [ ! -s $dir/$nm/dft_ema.pt ]; then
    echo "=== $(date '+%F %T') dft $nm (GPU $G)"
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_dft.py \
      --dft-dir $dir --name $nm --seed $s > $L/dft_$nm.log 2>&1 || { tail -n 30 $L/dft_$nm.log; return 1; }
  fi
  local v; v=$(python3 -c "import json;print(json.load(open('$dir/$nm/hist.json'))['hist'][-1]['mb116_mrr'])")
  python3 -c "import sys; sys.exit(0 if $v >= 0.601 else 1)" || { echo "D_ACCEPT_FAIL $nm mb116_mrr $v < 0.601"; return 1; }
  echo "dft $nm ok mb116_mrr $v"
}
dcol() {   # dcol <G> <D path> <out> <sets...>
  local G=$1 dp=$2 out=$3; shift 3
  local sha; sha=$(sha256sum $dp | cut -d' ' -f1)
  for p in "$@"; do
    local want=4; [ $p = e180_400 ] && want=2; [ $p = rows ] && want=24
    local sub=eval/$p; [ $p = rows ] && sub=rows/rows
    local c; c=$( (ls $out/own3d_fix/$sub/c*of*.pkl 2>/dev/null || true) | wc -l)
    [ "$c" -eq $want ] && continue
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 P103_DCOL_SRC=$S2/e1/p2 P103_DCOL_OUT=$out P103_DCOL_VARIANTS=own3d_fix \
      P103_OWN_D=$dp P103_OWN_D_SHA=$sha P103_QUERIES=$S2/queries_v1.parquet \
      scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_dcol.py --set $p > $L/dcol_$(basename $out)_$p.log 2>&1 \
      || { tail -n 20 $L/dcol_$(basename $out)_$p.log; return 1; }
    c=$( (ls $out/own3d_fix/$sub/c*of*.pkl 2>/dev/null || true) | wc -l)
    [ "$c" -eq $want ] || { echo "dcol $(basename $out) $p の出力が $c/$want"; return 1; }
  done
  echo "dcol $(basename $out) ok"
}
rows_train() {   # rows_train <seed>  (CPU)
  local s=$1
  if [ ! -s $O/rows_fn_s$s/rows_fn_log_own3d_fix.json ]; then
    P103_CODE=$CODE P103_POOL=$S2/tables_v1/pool P103_TAB=$S2/p102tables_v1 P103_DCOL_ROOT=$O/dcol_s$s \
      P103_ROWS_OUT=$O/rows_fn_s$s CASMI_MAX_WORKERS=12 \
      scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p102_s1_rows_fn.py --tables jh --src dcol:own3d_fix > $L/rowsfn_s$s.log 2>&1 \
      || { tail -n 20 $L/rowsfn_s$s.log; return 1; }
  fi
  local c; c=$( (ls $O/rows_fn_s$s/jh_own3d_fix/rows/rows/c*of24.pkl $O/rows_fn_s$s/jh_own3d_fix/eval/*/c*of*.pkl 2>/dev/null || true) | wc -l)
  [ "$c" -eq 34 ] || { echo "rows_fn s$s の出力が $c/34"; return 1; }
  if [ ! -s $O/rankers/nodv_s$s.pkl ]; then
    CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p106_s1_train.py --seed $s > $L/train_s$s.log 2>&1 \
      || { tail -n 20 $L/train_s$s.log; return 1; }
  fi
  echo "rows・ranker s$s ok"
}
laneM() {   # laneM <measure seed> <full seed>
  local sm=$1 sf=$2 G
  G=$(pick) || { echo "GPU が取れない"; return 1; }
  dft $G $DM own_d_s$sm $sm || return 1
  dcol $G $DM/own_d_s$sm/dft_ema.pt $O/dcol_s$sm rows mb116 e180_400 jnp_c1 || return 1
  rows_train $sm > $L/lane_rows_s$sm.log 2>&1 & local PR=$!
  dft $G $DF own_d_full_s$sf $sf || return 1
  dcol $G $DF/own_d_full_s$sf/dft_ema.pt $O/dcolfull_s$sf mb116 e180_400 jnp_c1 || return 1
  wait $PR || { cat $L/lane_rows_s$sm.log; return 1; }
  cat $L/lane_rows_s$sm.log
}
laneC() {
  local G
  G=$(pick) || { echo "GPU が取れない"; return 1; }
  dft $G $DF own_d_full_s12 12 || return 1
  dcol $G $DF/own_d_full_s12/dft_ema.pt $O/dcolfull_s12 mb116 e180_400 jnp_c1 || return 1
  dft $G $DF own_d_full_s11 11 || return 1
  dcol $G $DF/own_d_full_s11/dft_ema.pt $O/dcolfull_s11 mb116 e180_400 jnp_c1 || return 1
}
laneM 13 14 > $L/laneA.log 2>&1 & PA=$!
sleep 90
laneM 14 13 > $L/laneB.log 2>&1 & PB=$!
sleep 90
laneC > $L/laneC.log 2>&1 & PC=$!

# CPU: 学び方の identity → ranker s12
if [ ! -s $O/rankers/nodv_s12.pkl ]; then
  test -s experiments/evidence/p106-s1/train_s11.json || \
    CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p106_s1_train.py --seed 11 > $L/train_s11.log 2>&1 \
    || { tail -n 20 $L/train_s11.log; echo "CHAIN_FAILED: identity s11"; exit 1; }
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p106_s1_train.py --seed 12 > $L/train_s12.log 2>&1 \
    || { tail -n 20 $L/train_s12.log; echo "CHAIN_FAILED: train s12"; exit 1; }
fi
grep -h '^\[p106 s1 train\]' $L/train_s11.log $L/train_s12.log 2>/dev/null | cut -c1-300 || true
echo "=== $(date '+%F %T') identity・ranker s12 ok"

rc=0
wait $PA || { echo "lane A FAILED"; rc=1; }
wait $PB || { echo "lane B FAILED"; rc=1; }
wait $PC || { echo "lane C FAILED"; rc=1; }
for f in laneA laneB laneC; do echo "--- $f"; grep -v '^\[run_limited\]' $L/$f.log | cut -c1-300; done
[ $rc -eq 0 ] || { echo "CHAIN_FAILED: lane (log $L/lane*.log)"; exit 1; }
for s in 12 13 14; do test -s $O/rankers/nodv_s$s.pkl; done
for s in 11 12 13 14; do test -d $O/dcolfull_s$s/own3d_fix/eval/jnp_c1; done
echo "=== $(date '+%F %T') p106-s1 DONE"
