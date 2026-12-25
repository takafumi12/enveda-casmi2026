#!/bin/bash
# PROP-119 段 1b の chain: lane ごとに (probe の出力を待つ) → H2・H3 の検査 → keys の前処理 → need の再生 → add r1 (GPU) → mid の再生 →
# add r2 (GPU、mid で残った欠け) → final の再生。全 lane の後に p119_score (--tag final)。済んだ段は飛ばす (やり直しは出力を消してから)。
# 引数 $1 = probe の pid (0 なら待たない)
set -e
cd "$(dirname "$0")/.."
PROBE_PID=${1:-0}
P=data/processed/p119
PYF=".venv_fwd/bin/python"; PYV=".venv/bin/python"
RL="scripts/run_limited.sh"
for s in ${P119_LANES:-e180_400 mb32 rest_0 rest_1 rest_2 jnp_c1 mm2a_0 mm2a_1 mm2a_2}; do
  while [ ! -f "$P/pc_deep/$s.json" ]; do
    if [ "$PROBE_PID" = 0 ] || ! kill -0 "$PROBE_PID" 2>/dev/null; then sleep 5; [ -f "$P/pc_deep/$s.json" ] && break; echo "[chain] $s の probe の出力が無いまま probe が終わった"; exit 1; fi
    sleep 30
  done
  echo "[chain] $s 開始 $(date +%T)"
  $RL --cores 4 $PYV scripts/p119_check.py "$s"
  [ -f "$P/keys/$s.pkl" ] || CASMI_MAX_WORKERS=8 $RL --cores 8 $PYV scripts/p119_prep.py "$s"
  R=$P/replay/$s
  if [ ! -f "$R/need/rows.parquet" ]; then rm -rf "$R/need"; CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 $RL --cores 8 $PYF scripts/p119_alpha.py --lane "$s" --arms all --tag need; fi
  if [ ! -f "$P/add/$s/control.json" ]; then G=$(scripts/gpu_pick.sh); CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 $RL --cores 4 $PYF scripts/p119_add.py --lane "$s" --meta "$R/need/meta.json"; fi
  if [ ! -f "$R/mid/rows.parquet" ]; then rm -rf "$R/mid"; P119_ADD=1 CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 $RL --cores 8 $PYF scripts/p119_alpha.py --lane "$s" --arms all --tag mid; fi
  if [ ! -f "$P/add/${s}_r2/control.json" ]; then G=$(scripts/gpu_pick.sh); CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 $RL --cores 4 $PYF scripts/p119_add.py --lane "$s" --meta "$R/mid/meta.json" --out-tag r2; fi
  if [ ! -f "$R/final/rows.parquet" ]; then rm -rf "$R/final"; P119_ADD=1 CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 $RL --cores 8 $PYF scripts/p119_alpha.py --lane "$s" --arms all --tag final; fi
  echo "[chain] $s 済み $(date +%T)"
done
$RL --cores 4 $PYV scripts/p119_score.py --tag final
echo "[chain] p119 ALL DONE"
