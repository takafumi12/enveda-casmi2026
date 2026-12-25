#!/usr/bin/env bash
# PROP-122 (司令の判断 (2)): h_c1′ の e1 の c1 行を写し (K1 の R95) を除いて作り直し、e1 の点を付け直す。
#   p100_rows (c1 だけ・h_c1′ 251 問い・4 chunk、GPU 1 枚) → p102_dcol (D s11、own3d_fix) → p102_s1_rows_fn (jh) → p122_e1c1 check → p122_e1h
#   CASMI_OWNER=PROP-122 nohup scripts/notify_run.sh p122-e1c1 data/processed/p122/logs/e1c1.log -- bash scripts/p122_e1c1_chain.sh &
# 落ちたら直して再起動すれば済んだ段 (出力の有無) を飛ばす
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed
S2=$D/p103/s2
E=$D/p122/e1c1
L=$D/p122/logs
A=$S2/assets_v1d/casmi26-p071-assets
QV=$S2/queries_v1.parquet
SHA11=d958e2508d408a3f3680afbbb66cc4b1180a5fd21d355163428ece031ade62bc
test -s $E/mids.txt && test -s $E/extra.parquet
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
echo "=== $(date '+%F %T') p122-e1c1 start"
n=$( (ls $E/e1/rows/own/rows/c*of4.pkl 2>/dev/null || true) | wc -l)
if [ "$n" -ne 4 ]; then
  G=$(pick) || { echo "CHAIN_FAILED: rows の GPU"; exit 1; }
  todo=()
  for k in 0 1 2 3; do [ -s $E/e1/rows/own/rows/c${k}of4.pkl ] || todo+=("--mode rows --fp own --chunk $k/4 --mids $E/mids.txt --classes c1 --c1-extra $E/extra.parquet"); done
  P100_GPU=$G P103_ASSET_ROOT=$A P103_OUT=$E/e1 P103_QUERIES=$QV scripts/p100_launch.sh 4 "${todo[@]}" > $L/e1c1_rows.log 2>&1 \
    || { tail -n 20 $L/e1c1_rows.log; echo "CHAIN_FAILED: rows"; exit 1; }
  n=$( (ls $E/e1/rows/own/rows/c*of4.pkl 2>/dev/null || true) | wc -l)
  [ "$n" -eq 4 ] || { tail -n 20 $L/e1c1_rows.log; echo "CHAIN_FAILED: rows の chunk が $n/4"; exit 1; }
fi
echo "=== $(date '+%F %T') rows ok"
# p102_dcol は SRC の eval/own/<panel> の work dir の在否を確かめる → 旧の eval を link (eval は書かない、--set rows だけ)
mkdir -p $E/e1/eval
[ -e $E/e1/eval/own ] || ln -s $(realpath $S2/e1/p2/eval/own) $E/e1/eval/own
c=$( (ls $E/dcol_s11/own3d_fix/rows/rows/c*of4.pkl 2>/dev/null || true) | wc -l)
if [ "$c" -ne 4 ]; then
  G=$(pick) || { echo "CHAIN_FAILED: dcol の GPU"; exit 1; }
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 P103_DCOL_SRC=$E/e1 P103_DCOL_OUT=$E/dcol_s11 P103_DCOL_VARIANTS=own3d_fix \
    P103_OWN_D=$S2/dft_v1/own_d_s11/dft_ema.pt P103_OWN_D_SHA=$SHA11 P103_QUERIES=$QV \
    scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_dcol.py --set rows > $L/e1c1_dcol.log 2>&1 \
    || { tail -n 20 $L/e1c1_dcol.log; echo "CHAIN_FAILED: dcol"; exit 1; }
fi
echo "=== $(date '+%F %T') dcol ok"
if [ ! -s $E/rows_fn_s11/rows_fn_log_own3d_fix.json ]; then
  P103_CODE=$A/casmi26-v4b-models/code P103_POOL=$S2/tables_v1/pool P103_TAB=$S2/p102tables_v1 P103_DCOL_ROOT=$E/dcol_s11 \
    P103_ROWS_OUT=$E/rows_fn_s11 P103_MIN_JOBS=4 CASMI_MAX_WORKERS=4 \
    scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p102_s1_rows_fn.py --tables jh --src dcol:own3d_fix > $L/e1c1_rowsfn.log 2>&1 \
    || { tail -n 20 $L/e1c1_rowsfn.log; echo "CHAIN_FAILED: rows_fn"; exit 1; }
fi
echo "=== $(date '+%F %T') rows_fn ok"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p122_e1c1.py --stage check > $L/e1c1_check.log 2>&1 \
  || { tail -n 20 $L/e1c1_check.log; echo "CHAIN_FAILED: check"; exit 1; }
tail -n 1 $L/e1c1_check.log | cut -c1-800
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p122_e1h.py > $L/e1c1_e1h.log 2>&1 \
  || { tail -n 20 $L/e1c1_e1h.log; echo "CHAIN_FAILED: e1h"; exit 1; }
tail -n 2 $L/e1c1_e1h.log | cut -c1-1200
echo "=== $(date '+%F %T') p122-e1c1 ALL DONE"
