#!/usr/bin/env bash
# PROP-123 段 0c (v5_J−、論点 5): v5 の NB (p112 の 9c = casmi26-p103s-src v6 の写し × own_9c) を J-c1np・J-c1x の comp で全セル (p112_s1.sh の型)、
# 続けて engine 1 の capture (p111 の dprime_e1.ipynb、書き出しで止める = p114_prep の BASE の素)。
# worker A: 9c/j_c1np → cap/j_c1np。worker B: 9c/j_c1x_smoke (10 問い、配線の確認) → 使えれば 9c/j_c1x → cap/j_c1x。
# 走り直し: 使える run は飛ばす。後段 (CPU) の prep・再生・採点は p123_v5j_post.sh (この chain の後に別に)。
# usage: CASMI_OWNER=PROP-123 nohup scripts/notify_run.sh p123-v5j data/processed/p123/logs/v5j.log -- bash scripts/p123_v5j_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
DA=$(realpath data); D=$DA/processed/p123/v5j; L=$D/logs; P111=$DA/processed/p111
NB9=$DA/processed/p112/nb/casmi26-p103s_p112_9c.ipynb; OWN9=$DA/processed/p112/own_9c; NBC=$P111/nb/dprime_e1.ipynb
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"
SOFT28="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
HS='# [p111 書き出し]'
mkdir -p $L $D/runs $D/cap
[ "$(sha256sum $NB9 | cut -c1-8)" = "3d1756f5" ] || { echo "CHAIN_FAILED 9c NB の sha"; exit 2; }
[ -f $OWN9/MANIFEST.json ] || { echo "CHAIN_FAILED own_9c が無い"; exit 2; }
for c in j_c1np j_c1x j_c1x_smoke; do [ -f $D/comp/$c/train.parquet ] || { echo "CHAIN_FAILED comp/$c が無い (p123_v5j_comp.py)"; exit 2; }; done
usable() { python3 - "$1" "$2" <<'PY'
import json, os, sys
w, kind = sys.argv[1], sys.argv[2]
try:
    r = json.load(open(os.path.join(w, 'run.json')))
except Exception:
    sys.exit(1)
if kind == 'cap':
    sys.exit(0 if r['ok'] and os.path.exists(os.path.join(w, 'kroot/kaggle/working/p111_feats.pkl')) else 1)
ok = {31, 32} <= {c['i'] for c in r['cells']} and os.path.exists(os.path.join(w, 'kroot/kaggle/working/submission.csv'))
sys.exit(0 if ok else 1)
PY
}
getgpu() { local t G; for t in $(seq 1 240); do G=$(scripts/gpu_pick.sh 2>/dev/null) && { echo $G; return 0; }; sleep 60; done; return 1; }
run9c() {  # lane GPU
  local ln=$1 G=$2 w=$D/runs/$1
  if usable $w run; then echo "skip 9c/$ln"; return 0; fi
  rm -rf $w; touch $CLAIM/$G
  echo "=== $(date '+%F %T') GPU $G start 9c/$ln"
  P111_OWN=$OWN9 CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p111_nbrun.py --nb $NB9 \
    --comp $D/comp/$ln --work $w --soft "$SOFT28" > $L/9c_$ln.log 2>&1
  if usable $w run; then echo "=== $(date '+%F %T') 9c/$ln usable"; return 0; fi
  echo "=== $(date '+%F %T') 9c/$ln NOT usable (log $L/9c_$ln.log)"; tail -n 5 $L/9c_$ln.log | cut -c1-600; return 1
}
runcap() {  # lane GPU
  local ln=$1 G=$2 w=$D/cap/$1
  if usable $w cap; then echo "skip cap/$ln"; return 0; fi
  rm -rf $w; mkdir -p $w; touch $CLAIM/$G
  echo "=== $(date '+%F %T') GPU $G start cap/$ln"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p103_s3_nbrun.py --nb $NBC \
    --comp $D/comp/$ln --work $w --stop-after "$HS" > $L/cap_$ln.log 2>&1
  if usable $w cap; then echo "=== $(date '+%F %T') cap/$ln usable"; return 0; fi
  echo "=== $(date '+%F %T') cap/$ln NOT usable (log $L/cap_$ln.log)"; tail -n 5 $L/cap_$ln.log | cut -c1-600; return 1
}
workerA() { local G; G=$(getgpu) || { echo "A: GPU が 4 h 空かない"; return 1; }; run9c j_c1np $G || return 1; runcap j_c1np $G; }
workerB() { local G; G=$(getgpu) || { echo "B: GPU が 4 h 空かない"; return 1; }
  run9c j_c1x_smoke $G || { echo "B: smoke が通らない → J-c1x の本番は走らせない"; return 1; }
  run9c j_c1x $G || return 1; runcap j_c1x $G; }
workerA > $L/workerA.log 2>&1 & a=$!; sleep 90
workerB > $L/workerB.log 2>&1 & b=$!
wait $a; ra=$?; wait $b; rb=$?
cat $L/workerA.log $L/workerB.log
[ $ra = 0 ] && [ $rb = 0 ] || { echo "CHAIN_FAILED A=$ra B=$rb"; exit 1; }
echo "p123 v5j chain ALL DONE $(date '+%F %T')"
