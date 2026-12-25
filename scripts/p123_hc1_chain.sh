#!/usr/bin/env bash
# PROP-123 段 0a: h_c1″ (R95x) の特徴 → e1 の c1 行 (GPU) → e1h → A_a → smi → GL/ICE (GPU) → frag → C の特徴 (p123/featc/h_c1)。
# 済んだ段 (出力の有無) は飛ばす。落ちたら直して再起動
#   CASMI_OWNER=PROP-123 nohup scripts/notify_run.sh p123-hc1 data/processed/p123/logs/hc1.log -- bash scripts/p123_hc1_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed
S2=$D/p103/s2
E=$D/p123/e1c1
L=$D/p123/logs
A=$S2/assets_v1d/casmi26-p071-assets
QV=$S2/queries_v1.parquet
SHA11=d958e2508d408a3f3680afbbb66cc4b1180a5fd21d355163428ece031ade62bc
mkdir -p $L
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
echo "=== $(date '+%F %T') p123-hc1 start"
if [ ! -s $D/p123/feat/h_c1.parquet ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p117_feat.py --lanes h_c1 --c1-dedup r95x --out $D/p123/feat > $L/hc1_feat.log 2>&1 \
    || { tail -n 20 $L/hc1_feat.log; echo "CHAIN_FAILED: feat"; exit 1; }
fi
echo "=== $(date '+%F %T') feat ok"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p123_hc1x.py --stage plan > $L/hc1_plan.log 2>&1 \
  || { tail -n 20 $L/hc1_plan.log; echo "CHAIN_FAILED: plan"; exit 1; }
tail -n 1 $L/hc1_plan.log | cut -c1-600
n=$( (ls $E/e1/rows/own/rows/c*of2.pkl 2>/dev/null || true) | wc -l)
if [ "$n" -ne 2 ]; then
  G=$(pick) || { echo "CHAIN_FAILED: rows の GPU"; exit 1; }
  todo=()
  for k in 0 1; do [ -s $E/e1/rows/own/rows/c${k}of2.pkl ] || todo+=("--mode rows --fp own --chunk $k/2 --mids $E/mids.txt --classes c1 --c1-extra $E/extra.parquet"); done
  P100_GPU=$G P103_ASSET_ROOT=$A P103_OUT=$E/e1 P103_QUERIES=$QV scripts/p100_launch.sh 2 "${todo[@]}" > $L/hc1_rows.log 2>&1 \
    || { tail -n 20 $L/hc1_rows.log; echo "CHAIN_FAILED: rows"; exit 1; }
  n=$( (ls $E/e1/rows/own/rows/c*of2.pkl 2>/dev/null || true) | wc -l)
  [ "$n" -eq 2 ] || { tail -n 20 $L/hc1_rows.log; echo "CHAIN_FAILED: rows の chunk が $n/2"; exit 1; }
fi
echo "=== $(date '+%F %T') rows ok"
mkdir -p $E/e1/eval
[ -e $E/e1/eval/own ] || ln -s $(realpath $S2/e1/p2/eval/own) $E/e1/eval/own
c=$( (ls $E/dcol_s11/own3d_fix/rows/rows/c*of2.pkl 2>/dev/null || true) | wc -l)
if [ "$c" -ne 2 ]; then
  G=$(pick) || { echo "CHAIN_FAILED: dcol の GPU"; exit 1; }
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 P103_DCOL_SRC=$E/e1 P103_DCOL_OUT=$E/dcol_s11 P103_DCOL_VARIANTS=own3d_fix \
    P103_OWN_D=$S2/dft_v1/own_d_s11/dft_ema.pt P103_OWN_D_SHA=$SHA11 P103_QUERIES=$QV \
    scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_dcol.py --set rows > $L/hc1_dcol.log 2>&1 \
    || { tail -n 20 $L/hc1_dcol.log; echo "CHAIN_FAILED: dcol"; exit 1; }
fi
echo "=== $(date '+%F %T') dcol ok"
if [ ! -s $E/rows_fn_s11/rows_fn_log_own3d_fix.json ]; then
  P103_CODE=$A/casmi26-v4b-models/code P103_POOL=$S2/tables_v1/pool P103_TAB=$S2/p102tables_v1 P103_DCOL_ROOT=$E/dcol_s11 \
    P103_ROWS_OUT=$E/rows_fn_s11 P103_MIN_JOBS=2 CASMI_MAX_WORKERS=4 \
    scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p102_s1_rows_fn.py --tables jh --src dcol:own3d_fix > $L/hc1_rowsfn.log 2>&1 \
    || { tail -n 20 $L/hc1_rowsfn.log; echo "CHAIN_FAILED: rows_fn"; exit 1; }
fi
echo "=== $(date '+%F %T') rows_fn ok"
if [ ! -s $D/p123/e1h/e1h.pkl ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p123_hc1x.py --stage e1h > $L/hc1_e1h.log 2>&1 \
    || { tail -n 20 $L/hc1_e1h.log; echo "CHAIN_FAILED: e1h"; exit 1; }
fi
echo "=== $(date '+%F %T') e1h ok"
if [ ! -s $D/p123/a_out/h_c1.parquet ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p123_hc1x.py --stage aout > $L/hc1_aout.log 2>&1 \
    || { tail -n 20 $L/hc1_aout.log; echo "CHAIN_FAILED: aout"; exit 1; }
fi
echo "=== $(date '+%F %T') aout ok"
. scripts/p123_redirect.env
[ -s $D/p123/mkey.pkl ] || cp $D/p122/mkey.pkl $D/p123/mkey.pkl
if [ ! -s $D/p123/smi/h_c1.parquet ]; then
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p120_smi.py --lanes h_c1 > $L/hc1_smi.log 2>&1 \
    || { tail -n 20 $L/hc1_smi.log; echo "CHAIN_FAILED: smi"; exit 1; }
fi
echo "=== $(date '+%F %T') smi ok"
if [ ! -s $D/p123/glice/h_c1/c00/control.json ]; then
  G=$(pick) || { echo "CHAIN_FAILED: glice の GPU"; exit 1; }
  P122G_OLD=p122/glice/h_c1/c00 P122G_OD=p123/glice/h_c1/c00 P122G_OLDSMI=p122/smi/h_c1.parquet P122G_NEWSMI=p123/smi/h_c1.parquet \
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p122_glice.py > $L/hc1_glice.log 2>&1 \
    || { tail -n 20 $L/hc1_glice.log; echo "CHAIN_FAILED: glice"; exit 1; }
fi
echo "=== $(date '+%F %T') glice ok"
if [ ! -s $D/p123/frag/h_c1.json ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p120_frag.py --lanes h_c1 > $L/hc1_frag.log 2>&1 \
    || { tail -n 20 $L/hc1_frag.log; echo "CHAIN_FAILED: frag"; exit 1; }
fi
echo "=== $(date '+%F %T') frag ok"
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_feat.py --lanes h_c1 > $L/hc1_featc.log 2>&1 \
  || { tail -n 20 $L/hc1_featc.log; echo "CHAIN_FAILED: featc"; exit 1; }
tail -n 2 $L/hc1_featc.log | cut -c1-600
echo "=== $(date '+%F %T') p123-hc1 ALL DONE"
