#!/usr/bin/env bash
# PROP-111 段 4・4' の GPU: δ′ v4 NB (base、3974382a) と新の NB (cell 9 の sha 定数 2 つだけ置換、私的な写しの own_new) を
# 害の層 (MB32・E180 400・rest1172 の 3 分割・jnp_c1 は新だけ = base は PROP-104 T0) と A の 3 分割 (段 4') で全セル本走 → p111_judge --stage harm。
# GPU の worker 3 本が job の列を mkdir の lock で取り合う。各 worker は GPU を 1 枚取って持ち続ける (job の間も予約を更新)。
# 走り直し: submission.csv があり cell 32 まで走った job は飛ばす。
# usage: CASMI_OWNER=PROP-111 nohup scripts/notify_run.sh p111-s4 data/processed/p111/logs/s4.log -- bash scripts/p111_s4.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p111/judge; L=$(realpath data)/processed/p111/logs
NB0=$(realpath data)/processed/kaggle_push/casmi26-p103s-src/casmi26-p103s.ipynb
NB1=$D/nb/casmi26-p103s_p111new.ipynb; OWN1=$D/own_new
LK=$D/locks; rm -rf $LK; mkdir -p $LK $L $D/runs/base $D/runs/new
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"
SOFT28="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
echo "3974382a" | grep -q "^$(sha256sum $NB0 | cut -c1-8)$" || { echo "CHAIN_FAILED v4 NB の sha"; exit 2; }
comp() {
  case $1 in
    e180_400) echo $(realpath data)/processed/p033/panels/e180_400 ;;
    rest_*) echo $(realpath data)/processed/p105/s1/comp/$1 ;;
    jnp_c1) echo $(realpath data)/processed/p093/diag/jnp_c1/comp ;;
    *) echo $D/comp/$1 ;;
  esac
}
usable() { python3 - "$1" <<'PY'
import json, os, sys
w = sys.argv[1]
try:
    r = json.load(open(os.path.join(w, 'run.json')))
except Exception:
    sys.exit(1)
ok = {31, 32} <= {c['i'] for c in r['cells']} and os.path.exists(os.path.join(w, 'kroot/kaggle/working/submission.csv'))
sys.exit(0 if ok else 1)
PY
}
JOBS=(new/jnp_c1 base/e180_400 new/e180_400 base/rest_0 new/rest_0 base/rest_1 new/rest_1 base/rest_2 new/rest_2 base/mb32 new/mb32
      base/mm2a_0 new/mm2a_0 base/mm2a_1 new/mm2a_1 base/mm2a_2 new/mm2a_2)
worker() {  # k
  local k=$1 G="" t j arm ln w nb env
  for t in $(seq 1 240); do G=$(scripts/gpu_pick.sh 2>/dev/null) && break; G=""; sleep 60; done
  [ -n "$G" ] || { echo "worker $k: GPU が 4 h 空かない"; return 1; }
  echo "=== $(date '+%F %T') worker $k GPU $G"
  for j in "${JOBS[@]}"; do
    mkdir $LK/${j/\//_} 2>/dev/null || continue
    arm=${j%%/*}; ln=${j##*/}; w=$D/runs/$j
    if usable $w; then echo "skip $j"; continue; fi
    rm -rf $w
    if [ $arm = new ]; then nb=$NB1; env="P111_OWN=$OWN1"; else nb=$NB0; env="P111_OWN="; fi
    touch $CLAIM/$G
    echo "=== $(date '+%F %T') worker $k GPU $G start $j"
    env $env CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p111_nbrun.py --nb $nb \
      --comp $(comp $ln) --work $w --soft "$SOFT28" > $L/s4_${arm}_$ln.log 2>&1
    python3 -c "import json;d=json.load(open('$w/run.json'));print('$j ok', d['ok'], [c['i'] for c in d['cells']][-1], (d.get('error') or '')[:200], round(d.get('secs',0)))" 2>&1
    usable $w && echo "=== $(date '+%F %T') $j usable" || echo "=== $(date '+%F %T') $j NOT usable (log $L/s4_${arm}_$ln.log)"
  done
}
worker 1 & a=$!; sleep 120
worker 2 & b=$!; sleep 120
worker 3 & c=$!
wait $a; wait $b; wait $c
bad=0
for j in "${JOBS[@]}"; do usable $D/runs/$j || { echo "NOT usable: $j"; bad=1; }; done
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p111_judge.py --stage harm > $L/judge_harm.log 2>&1; rc=$?
tail -n 3 $L/judge_harm.log | cut -c1-2000
[ $rc = 0 ] || { echo "CHAIN_FAILED harm rc=$rc"; exit 1; }
[ $bad = 0 ] || { echo "CHAIN_FAILED 使えない run あり (harm は使える層だけで書いた)"; exit 1; }
echo "p111 s4 DONE $(date '+%F %T')"
