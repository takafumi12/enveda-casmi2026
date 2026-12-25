#!/bin/bash
# PROP-121 段 1 (d) α_d′ の chain (p119_chain.sh の型): A′ (P119_A_SRC) の集合と深い PC で、lane ごとに keys の前処理 → need の再生 →
# add r1 (GPU) → mid の再生 → add r2 (GPU) → final の再生。出力は data/processed/p121/ (P119_OUT、p119 の出力は上書きしない)。
# GL/ICE の点は p119 の add を先に読み (P119_ADD_SEED)、それでも欠ける候補だけ p121/add に足す。腕は alpha_id (H1 の恒等) と alpha_d。
# c12・c15 の入口の list (N1 の参照) は replay/<lane>/<tag>/n1_ref.pkl。済んだ段は飛ばす (やり直しは出力を消してから)
# 引数 $1 = A′ の chain の pid (0 なら待たない。A′ の lane の _meta.json ができるまで待つ)
set -e
cd "$(dirname "$0")/.."
APID=${1:-0}
export P119_OUT=p121 P119_A_SRC="$(realpath data/processed/p121/a0/A)" P119_ADD_SEED=p119
P=data/processed/p121
PYF=".venv_fwd/bin/python"; PYV=".venv/bin/python"
RL="scripts/run_limited.sh"
ARMS=alpha_id,alpha_d
for s in ${P121_LANES:-e180_400 mb32 rest_0 rest_1 rest_2 jnp_c1 mm2a_0 mm2a_1 mm2a_2}; do
  while [ ! -f "$P/a0/A/${s}_meta.json" ]; do
    if [ "$APID" = 0 ] || ! kill -0 "$APID" 2>/dev/null; then sleep 5; [ -f "$P/a0/A/${s}_meta.json" ] && break; echo "[chain] $s の A′ が無いまま A′ の chain が終わった"; exit 1; fi
    sleep 30
  done
  echo "[chain] $s 開始 $(date +%T)"
  [ -f "$P/keys/$s.pkl" ] || CASMI_MAX_WORKERS=8 $RL --cores 8 $PYV scripts/p119_prep.py "$s"
  R=$P/replay/$s
  if [ ! -f "$R/need/rows.parquet" ]; then rm -rf "$R/need"; P119_ADD=1 CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=2 $RL --cores 4 $PYF scripts/p119_alpha.py --lane "$s" --arms $ARMS --tag need; fi
  if [ ! -f "$P/add/$s/control.json" ]; then G=$(scripts/gpu_pick.sh); CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 $RL --cores 4 $PYF scripts/p119_add.py --lane "$s" --meta "$R/need/meta.json"; fi
  if [ ! -f "$R/mid/rows.parquet" ]; then rm -rf "$R/mid"; P119_ADD=1 CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=2 $RL --cores 4 $PYF scripts/p119_alpha.py --lane "$s" --arms $ARMS --tag mid; fi
  if [ ! -f "$P/add/${s}_r2/control.json" ]; then G=$(scripts/gpu_pick.sh); CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 $RL --cores 4 $PYF scripts/p119_add.py --lane "$s" --meta "$R/mid/meta.json" --out-tag r2; fi
  if [ ! -f "$R/final/rows.parquet" ]; then rm -rf "$R/final"; P119_ADD=1 CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=2 $RL --cores 4 $PYF scripts/p119_alpha.py --lane "$s" --arms $ARMS --tag final; fi
  echo "[chain] $s 済み $(date +%T)"
done
$RL --cores 4 $PYV scripts/p121_alpha_score.py --tag final
echo "[p121 alpha chain] ALL DONE"
