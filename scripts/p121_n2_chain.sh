#!/usr/bin/env bash
# PROP-121 段 3 の後段: N2′ の再生 (NB の GL/ICE/GL2 の点を p119_alpha の器に入れ、α_d′ の腕 alpha_d を回し直す) → p121_identity (N1〜N4・T・予算・M・帯)。
# p121_smoke_chain.sh の後に走らせる (smoke の 6 lane の working を読む)。済んだ lane は飛ばす (やり直しは replay/<lane>/n2 を消す)
#   CASMI_OWNER=PROP-121 nohup scripts/notify_run.sh p121-smoke data/processed/p121/logs/smoke.log -- bash -c 'bash scripts/p121_smoke_chain.sh && bash scripts/p121_n2_chain.sh' &
set -euo pipefail
cd "$(dirname "$0")/.."
export P119_OUT=p121 P119_A_SRC="$(realpath data/processed/p121/a0/A)"
SM=$(realpath data)/processed/p121/smoke; R=$(realpath data)/processed/p121/replay
# (OMP_NUM_THREADS は run_limited の後に env で渡す: GNU nproc が OMP_NUM_THREADS を見て 1 を返し run_limited が止まる、smoke2 で実踏)
# R7: 手元の時間の pass を単独で (同じ 100 分子・同じ 4 worker・CPU だけ、他の nbrun が終わった後) 測り直す = k_cpu の分母
TPL=$(realpath data)/processed/p121/tp_local
if [ ! -f "$TPL/meta.json" ]; then
  mkdir -p "$TPL"
  python3 -c "import json,sys;c=json.load(open(sys.argv[1]));c['out_dir']=sys.argv[2];json.dump(c,open(sys.argv[2]+'/cfg.json','w'),indent=1)" "$SM/visible/kroot/kaggle/working/p121_tp/cfg.json" "$TPL"
  PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 env NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv_fwd/bin/python -c \
    "import sys,json; c=json.load(open('$TPL/cfg.json')); sys.path.insert(0, c['heads'].rsplit('/head',1)[0]); from a121 import nb; nb.cli('$TPL/cfg.json')" > "$TPL/child.log" 2>&1
fi
for s in e180_400 mb32 jnp_c1 rest_0 rest_1 rest_2; do
  [ -f "$R/$s/n2/rows.parquet" ] && { echo "[n2] skip $s"; continue; }
  rm -rf "$R/$s/n2"
  echo "[n2] $s $(date +%T)"
  P121_N2_SRC="$SM/$s/kroot/kaggle/working" CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=2 scripts/run_limited.sh --cores 4 \
    .venv_fwd/bin/python scripts/p119_alpha.py --lane "$s" --arms alpha_d --tag n2
done
scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p121_identity.py   # capture の pickle は torch を含む
echo "=== $(date '+%F %T') p121 n2+identity DONE"
