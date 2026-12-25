#!/usr/bin/env bash
# PROP-112 段 1・1b (p111_s4.sh の写し): 9c′ の腕だけを害の層 (MB32・E180 400・rest_0〜2・jnp_c1) で全セル本走 (v4 NB 3974382a の cell 9 の
# 定数 2 つだけ置換した NB × 私的な写しの own_9c)。基準は PROP-111 の runs/base (jnp_c1 は PROP-104 T0)。続けて R3 の engine 1 の capture
# (p111 の dprime_e1.ipynb、書き出しで止める) を MB32・E180 400・rest_0〜2 で。CPU の段 1b (OOF) は最初に背景で走らせる。
# GPU の worker 3 本が job の列を mkdir の lock で取り合う。走り直し: 使える run は飛ばす。
# 後段: p112_harm --stage harm (H1・H3) → --stage e1h (記述、失敗しても続ける) → OOF の終わりを待つ (H2)。
# usage: CASMI_OWNER=PROP-112 nohup scripts/notify_run.sh p112-s1 data/processed/p112/logs/s1.log -- bash scripts/p112_s1.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p112; L=$D/logs; P111=$(realpath data)/processed/p111
NB0=$(realpath data)/processed/kaggle_push/casmi26-p103s-src/casmi26-p103s.ipynb
NB9=$D/nb/casmi26-p103s_p112_9c.ipynb; OWN9=$D/own_9c; NBC=$P111/nb/dprime_e1.ipynb
LK=$D/locks; rm -rf $LK; mkdir -p $LK $L $D/runs/9c $D/e1/dprime
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"
SOFT28="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
HS='# [p111 書き出し]'
echo "3974382a" | grep -q "^$(sha256sum $NB0 | cut -c1-8)$" || { echo "CHAIN_FAILED v4 NB の sha"; exit 2; }
[ -f $NB9 ] && [ -f $OWN9/MANIFEST.json ] || { echo "CHAIN_FAILED 9c の NB か own が無い (p112_harm --stage wrap)"; exit 2; }
comp() {
  case $1 in
    e180_400) echo $(realpath data)/processed/p033/panels/e180_400 ;;
    rest_*) echo $(realpath data)/processed/p105/s1/comp/$1 ;;
    jnp_c1) echo $(realpath data)/processed/p093/diag/jnp_c1/comp ;;
    mb32) echo $P111/judge/comp/mb32 ;;
  esac
}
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
# 段 1b (CPU) を背景で
CASMI_MAX_WORKERS=20 scripts/run_limited.sh --cores 20 .venv/bin/python scripts/p112_oof.py > $L/oof.log 2>&1 & OOFPID=$!
JOBS=(9c/jnp_c1 9c/e180_400 9c/rest_0 9c/rest_1 9c/rest_2 9c/mb32 cap/mb32 cap/e180_400 cap/rest_0 cap/rest_1 cap/rest_2)
worker() {  # k
  local k=$1 G="" t j arm ln w
  for t in $(seq 1 240); do G=$(scripts/gpu_pick.sh 2>/dev/null) && break; G=""; sleep 60; done
  [ -n "$G" ] || { echo "worker $k: GPU が 4 h 空かない"; return 1; }
  echo "=== $(date '+%F %T') worker $k GPU $G"
  for j in "${JOBS[@]}"; do
    mkdir $LK/${j/\//_} 2>/dev/null || continue
    arm=${j%%/*}; ln=${j##*/}
    touch $CLAIM/$G
    echo "=== $(date '+%F %T') worker $k GPU $G start $j"
    if [ $arm = 9c ]; then
      w=$D/runs/9c/$ln
      if usable $w run; then echo "skip $j"; continue; fi
      rm -rf $w
      P111_OWN=$OWN9 CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p111_nbrun.py --nb $NB9 \
        --comp $(comp $ln) --work $w --soft "$SOFT28" > $L/s1_9c_$ln.log 2>&1
      usable $w run && echo "=== $(date '+%F %T') $j usable" || echo "=== $(date '+%F %T') $j NOT usable (log $L/s1_9c_$ln.log)"
    else
      w=$D/e1/dprime/$ln
      if usable $w cap; then echo "skip $j"; continue; fi
      rm -rf $w; mkdir -p $w
      CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p103_s3_nbrun.py --nb $NBC \
        --comp $(comp $ln) --work $w --stop-after "$HS" > $L/s1_cap_$ln.log 2>&1
      usable $w cap && echo "=== $(date '+%F %T') $j usable" || echo "=== $(date '+%F %T') $j NOT usable (log $L/s1_cap_$ln.log)"
    fi
  done
}
worker 1 & a=$!; sleep 120
worker 2 & b=$!; sleep 120
worker 3 & c=$!
wait $a; wait $b; wait $c
bad=0
for ln in jnp_c1 e180_400 rest_0 rest_1 rest_2 mb32; do usable $D/runs/9c/$ln run || { echo "NOT usable: 9c/$ln"; bad=1; }; done
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p112_harm.py --stage harm > $L/harm.log 2>&1; rc=$?
tail -n 2 $L/harm.log | cut -c1-2500
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p112_harm.py --stage e1h > $L/e1h.log 2>&1 || echo "e1h 失敗 (記述、log $L/e1h.log)"
wait $OOFPID; orc=$?
tail -n 1 $L/oof.log | cut -c1-2000
[ $orc = 0 ] || { echo "CHAIN_FAILED oof rc=$orc"; exit 1; }
[ $rc = 0 ] || { echo "CHAIN_FAILED harm rc=$rc"; exit 1; }
[ $bad = 0 ] || { echo "CHAIN_FAILED 使えない run あり (harm は使える層だけで書いた)"; exit 1; }
echo "p112 s1 DONE $(date '+%F %T')"
