#!/usr/bin/env bash
# PROP-123 段 0b: J-c1x (J-alt の C1 版) の chain。
#   feat (p117_feat j_c1x) → A_a (本番の H′) → e1 の前処理 → p100_rows --jc1 (GPU) → dcol (GPU) → rows_fn → e1_J− の採点 →
#   np 型の条件 (先に) → smi → GL/ICE (GPU) → frag → p120_feat --lanes j_c1x → np 型の条件 (featc) → H 系の検査
# 済んだ段 (出力の有無) は飛ばす。落ちたら直して再起動
#   CASMI_OWNER=PROP-123 nohup scripts/notify_run.sh p123-jx2 data/processed/p123/logs/jx2.log -- bash scripts/p123_jc1x_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed
S2=$D/p103/s2
E=$D/p123/e1jx
L=$D/p123/logs
A=$S2/assets_v1d/casmi26-p071-assets
QJ=$D/p123/jc1x_e1/queries.parquet
EV=experiments/evidence/p123-s0
SHA11=d958e2508d408a3f3680afbbb66cc4b1180a5fd21d355163428ece031ade62bc
mkdir -p $L
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
echo "=== $(date '+%F %T') p123-jx2 start"
if [ ! -s $D/p123/feat/j_c1x.parquet ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p117_feat.py --lanes j_c1x --out $D/p123/feat > $L/jx_feat.log 2>&1 \
    || { tail -n 20 $L/jx_feat.log; echo "CHAIN_FAILED: feat"; exit 1; }
fi
tail -n 1 $L/jx_feat.log | cut -c1-400
echo "=== $(date '+%F %T') feat ok"
if [ ! -s $D/p123/a_out/j_c1x.parquet ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p123_jc1x.py --stage aout > $L/jx_aout.log 2>&1 \
    || { tail -n 20 $L/jx_aout.log; echo "CHAIN_FAILED: aout"; exit 1; }
  tail -n 1 $L/jx_aout.log | cut -c1-800
fi
echo "=== $(date '+%F %T') aout ok"
if [ ! -s $QJ ]; then
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p123_jc1x.py --stage prep > $L/jx_prep.log 2>&1 \
    || { tail -n 20 $L/jx_prep.log; echo "CHAIN_FAILED: prep"; exit 1; }
  tail -n 1 $L/jx_prep.log | cut -c1-600
fi
echo "=== $(date '+%F %T') prep ok"
n=$( (ls $E/e1/rows/own/rows/c*of4.pkl 2>/dev/null || true) | wc -l)
if [ "$n" -ne 4 ]; then
  G=$(pick) || { echo "CHAIN_FAILED: rows の GPU"; exit 1; }
  todo=()
  for k in 0 1 2 3; do [ -s $E/e1/rows/own/rows/c${k}of4.pkl ] || todo+=("--mode rows --fp own --chunk $k/4 --jc1 $D/p123/jc1x_e1"); done
  P100_GPU=$G P103_ASSET_ROOT=$A P103_OUT=$E/e1 P103_QUERIES=$QJ scripts/p100_launch.sh 4 "${todo[@]}" > $L/jx_rows.log 2>&1 \
    || { tail -n 20 $L/jx_rows.log; echo "CHAIN_FAILED: rows"; exit 1; }
  n=$( (ls $E/e1/rows/own/rows/c*of4.pkl 2>/dev/null || true) | wc -l)
  [ "$n" -eq 4 ] || { tail -n 20 $L/jx_rows.log; echo "CHAIN_FAILED: rows の chunk が $n/4"; exit 1; }
fi
echo "=== $(date '+%F %T') rows ok"
mkdir -p $E/e1/eval
[ -e $E/e1/eval/own ] || ln -s $(realpath $S2/e1/p2/eval/own) $E/e1/eval/own
c=$( (ls $E/dcol_s11/own3d_fix/rows/rows/c*of4.pkl 2>/dev/null || true) | wc -l)
if [ "$c" -ne 4 ]; then
  G=$(pick) || { echo "CHAIN_FAILED: dcol の GPU"; exit 1; }
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 P103_DCOL_SRC=$E/e1 P103_DCOL_OUT=$E/dcol_s11 P103_DCOL_VARIANTS=own3d_fix \
    P103_OWN_D=$S2/dft_v1/own_d_s11/dft_ema.pt P103_OWN_D_SHA=$SHA11 P103_QUERIES=$QJ \
    scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_dcol.py --set rows > $L/jx_dcol.log 2>&1 \
    || { tail -n 20 $L/jx_dcol.log; echo "CHAIN_FAILED: dcol"; exit 1; }
fi
echo "=== $(date '+%F %T') dcol ok"
if [ ! -s $E/rows_fn_s11/rows_fn_log_own3d_fix.json ]; then
  P103_CODE=$A/casmi26-v4b-models/code P103_POOL=$S2/tables_v1/pool P103_TAB=$S2/p102tables_v1 P103_DCOL_ROOT=$E/dcol_s11 \
    P103_ROWS_OUT=$E/rows_fn_s11 P103_MIN_JOBS=4 CASMI_MAX_WORKERS=4 \
    scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p102_s1_rows_fn.py --tables jh --src dcol:own3d_fix > $L/jx_rowsfn.log 2>&1 \
    || { tail -n 20 $L/jx_rowsfn.log; echo "CHAIN_FAILED: rows_fn"; exit 1; }
fi
echo "=== $(date '+%F %T') rows_fn ok"
if [ ! -s $E/e1j.pkl ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p123_jc1x.py --stage e1 > $L/jx_e1.log 2>&1 \
    || { tail -n 20 $L/jx_e1.log; echo "CHAIN_FAILED: e1"; exit 1; }
fi
tail -n 3 $L/jx_e1.log | cut -c1-1200
echo "=== $(date '+%F %T') e1 ok"
if [ ! -s $D/p123/featc/j_c1x.parquet ]; then
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p123_jc1x.py --stage np > $L/jx_np_pre.log 2>&1 \
    || { tail -n 20 $L/jx_np_pre.log; echo "CHAIN_FAILED: np (先)"; exit 1; }
  cp $EV/jc1x_np.json $EV/jc1x_np_pre.json
  tail -n 1 $L/jx_np_pre.log | cut -c1-1500
  echo "NP_PRE_DONE (G0c の np 型の条件は $EV/jc1x_np_pre.json)"
fi
echo "=== $(date '+%F %T') np (先) ok"
. scripts/p123_jc1x_redirect.env
if [ ! -s $D/p123/smi/j_c1x.parquet ]; then
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p120_smi.py --lanes j_c1x > $L/jx_smi.log 2>&1 \
    || { tail -n 20 $L/jx_smi.log; echo "CHAIN_FAILED: smi"; exit 1; }
fi
tail -n 1 $L/jx_smi.log | cut -c1-400
echo "=== $(date '+%F %T') smi ok"
nm=$(.venv/bin/python -c "import pandas as pd; print(pd.read_parquet('$D/p123/smi/j_c1x.parquet', columns=['molecule_id']).molecule_id.nunique())")
nc=$(( (nm + 399) / 400 ))
nd=$( (ls $D/p123/glice/j_c1x/c*/control.json 2>/dev/null || true) | wc -l)
if [ "$nd" -ne "$nc" ]; then
  G=$(pick) || { echo "CHAIN_FAILED: glice の GPU"; exit 1; }
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p120_glice.py --lanes j_c1x > $L/jx_glice.log 2>&1 \
    || { tail -n 20 $L/jx_glice.log; echo "CHAIN_FAILED: glice"; exit 1; }
  nd=$( (ls $D/p123/glice/j_c1x/c*/control.json 2>/dev/null || true) | wc -l)
  [ "$nd" -eq "$nc" ] || { echo "CHAIN_FAILED: glice の chunk が $nd/$nc"; exit 1; }
fi
echo "=== $(date '+%F %T') glice ok"
if [ ! -s $D/p123/frag/j_c1x.json ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p120_frag.py --lanes j_c1x > $L/jx_frag.log 2>&1 \
    || { tail -n 20 $L/jx_frag.log; echo "CHAIN_FAILED: frag"; exit 1; }
fi
echo "=== $(date '+%F %T') frag ok"
if [ ! -s $D/p123/featc/j_c1x.parquet ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_feat.py --lanes j_c1x > $L/jx_featc.log 2>&1 \
    || { tail -n 20 $L/jx_featc.log; echo "CHAIN_FAILED: featc"; exit 1; }
fi
tail -n 1 $L/jx_featc.log | cut -c1-800
echo "=== $(date '+%F %T') featc ok"
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p123_jc1x.py --stage np > $L/jx_np.log 2>&1 \
  || { tail -n 20 $L/jx_np.log; echo "CHAIN_FAILED: np (featc)"; exit 1; }
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p123_jc1x.py --stage hcheck > $L/jx_hcheck.log 2>&1 \
  || { tail -n 20 $L/jx_hcheck.log; echo "CHAIN_FAILED: hcheck"; exit 1; }
tail -n 1 $L/jx_np.log | cut -c1-1500
tail -n 1 $L/jx_hcheck.log | cut -c1-1500
echo "=== $(date '+%F %T') p123-jx2 ALL DONE"
