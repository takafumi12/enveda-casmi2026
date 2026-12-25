#!/bin/bash
# PROP-114 §3.4 の 6: GL2 の欠けが base より 5 を超えて増えた腕を、GPU の add (p114_gl2add) で点を足してから再生し直す (tag map_add)。
# spec ごとに: (meta に need が無い spec は該当の腕を tag need で再生して欠けの候補を集める) → add → 該当の腕を P114_GL2ADD=1 で再生。
# 腕の再生の chain (p114_chain.sh、pid = $1) がまだ走っていれば、その spec の rows を待つ (chain が先に終わって rows が無ければ止める)
set -e
cd "$(dirname "$0")/.."
CHAIN_PID=${1:-0}
L=data/processed/p114/logs
for s in ${P114_SPECS:-e180_400 rest_0 rest_1 rest_2 jnp_c1 mm2a_0 mm2a_1 mm2a_2 mb32}; do
  d=data/processed/p114/replay/$s
  while [ ! -f "$d/map/rows.parquet" ]; do
    if [ "$CHAIN_PID" = 0 ] || ! kill -0 "$CHAIN_PID" 2>/dev/null; then sleep 5; [ -f "$d/map/rows.parquet" ] && break; echo "[addchain] $s の rows が無いまま再生の chain が終わった"; exit 1; fi
    sleep 30
  done
  if [ -f "$d/map_add/rows.parquet" ]; then echo "[addchain] $s 済み"; continue; fi
  arms=$(scripts/run_limited.sh --cores 1 python3 scripts/p114_flagged.py "$d/map/meta.json" gl2 2>/dev/null)
  c19=$(scripts/run_limited.sh --cores 1 python3 scripts/p114_flagged.py "$d/map/meta.json" c19 2>/dev/null)
  echo "[addchain] $s 該当の腕 (gl2): ${arms:-なし} / c19 の欠けで該当: ${c19:-なし}"
  if [ -z "$arms" ]; then continue; fi
  metas="--meta $d/map/meta.json"
  if ! grep -q '"need"' "$d/map/meta.json"; then
    if [ ! -f "$d/need/rows.parquet" ]; then
      rm -rf "$d/need"
      CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p114_replay.py --spec "$s" --arms "$arms" --tag need --workers 16
    fi
    metas="--meta $d/need/meta.json"
  fi
  if [ ! -f "data/processed/p114/add/$s/gl2_out.json" ]; then
    G=$(scripts/gpu_pick.sh)
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p114_gl2add.py --spec "$s" $metas
  fi
  rm -rf "$d/map_add"
  P114_GL2ADD=1 CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p114_replay.py --spec "$s" --arms "$arms" --tag map_add --workers 16
  echo "[addchain] $s 再生し直し: 欠けが残る腕 = $(scripts/run_limited.sh --cores 1 python3 scripts/p114_flagged.py "$d/map_add/meta.json" gl2 2>/dev/null)"
done
echo "[addchain] p114 add ALL SPECS DONE"
