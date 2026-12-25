#!/usr/bin/env bash
# PROP-131 段 1 の smoke: 新 NB 2 本 (casmi26-p131{d,g}、scripts/p131_patch_nb.py) × PROP-128 と同じ upload する木 (scripts/p128_nbrun.py)。
# scripts/p128_smoke_chain.sh の型 (GPU 2 枚、gpu_pick で取り worker ごとに持ち続ける)。
#   段 1: visible_d (NB d) と visible_g (NB g) を並行 → usable・p131_health の bad 0 → I1 (visible の 2 本)。通らなければ止まる
#   段 2: jnp_c1・e180_400・mb32 を kernel g (hidden の分岐、--soft は p128 と同じ) で 2 worker が取り合う
#   段 3: I1 の全部 (scripts/p131_i1.py → experiments/evidence/p131-smoke/i1.json)
#   CASMI_OWNER=PROP-131 nohup scripts/notify_run.sh p131-smoke data/processed/p131/logs/smoke.log -- bash scripts/p131_smoke_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
D=$(realpath data)/processed/p131; SM=$D/smoke; L=$D/logs; mkdir -p $SM $L
NBD=$(realpath data)/processed/kaggle_push/casmi26-p131d-src/casmi26-p131d.ipynb
NBG=$(realpath data)/processed/kaggle_push/casmi26-p131g-src/casmi26-p131g.ipynb
SOFT28="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"
python3 -c "
import json,hashlib
d=json.load(open('experiments/evidence/p131-smoke/make_nb.json'))
for k,v in d['kernels'].items(): assert hashlib.sha256(open(v['out'],'rb').read()).hexdigest()==v['out_sha'], ('NB が patch_nb の出力と違う', k)
" || { echo "CHAIN_FAILED NB の sha"; exit 2; }
comp() {
  case $1 in
    e180_400) echo $(realpath data)/processed/p033/panels/e180_400 ;;
    jnp_c1) echo $(realpath data)/processed/p093/diag/jnp_c1/comp ;;
    mb32) echo $(realpath data)/processed/p111/judge/comp/mb32 ;;
    visible_d|visible_g) echo $(realpath data)/raw ;;
  esac
}
usable() { local w=$1 nb=$2; shift 2; python3 scripts/p128_usable.py "$w" --sha "$(sha256sum $nb | cut -d' ' -f1)" "$@"; }
h131() { python3 -c "import json,sys;d=json.load(open('$1/kroot/kaggle/working/p131_health.json'));print('p131', d.get('mode'), d.get('bad'), d.get('recheck'));sys.exit(0 if d.get('bad')==[] and 'stats' in d else 1)"; }
pick() { for k in $(seq 1 480); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
nbrun() {  # G name nb [extra args...]
  local G=$1 name=$2 nb=$3; shift 3
  local w=$SM/$name hid=
  if usable $w $nb && h131 $w; then echo "skip $name"; return 0; fi
  rm -rf $w
  case $name in visible*) ;; *) hid=1;; esac
  touch $CLAIM/$G 2>/dev/null || true
  echo "=== $(date '+%F %T') $name (GPU $G, NB $(basename $nb), hidden ${hid:-0})"
  env KAGGLE_IS_COMPETITION_RERUN=$hid CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 \
    scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p128_nbrun.py "$@" --nb $nb --comp $(comp $name) --work $w > $L/smoke_$name.log 2>&1 || true
  touch $CLAIM/$G 2>/dev/null || true
  python3 -c "import json;d=json.load(open('$w/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)), [x['i'] for x in d.get('soft_fail',[])])"
  usable $w $nb --why; h131 $w
  if usable $w $nb; then rm -f $w/kroot/kaggle/working/work/spec_it.npy $w/kroot/kaggle/working/work/spec_mz.npy; fi
}
echo "=== $(date '+%F %T') p131-smoke start (NB d $(sha256sum $NBD | cut -c1-12), g $(sha256sum $NBG | cut -c1-12))"
GA=$(pick) || { echo "CHAIN_FAILED GPU a が空かない"; exit 1; }
sleep 5
GB=$(pick) || { echo "CHAIN_FAILED GPU b が空かない"; exit 1; }
echo "GPU a=$GA b=$GB"
# ---- 段 1
nbrun $GA visible_d $NBD > $L/smoke_s1a.log 2>&1 & P1=$!
nbrun $GB visible_g $NBG > $L/smoke_s1b.log 2>&1 & P2=$!
wait $P1; wait $P2
cat $L/smoke_s1a.log $L/smoke_s1b.log
usable $SM/visible_d $NBD && h131 $SM/visible_d && usable $SM/visible_g $NBG && h131 $SM/visible_g \
  || { grep -h '^\[p13[01]\]\|^\[p128\] HEALTH\|Error' $L/smoke_visible_*.log | cut -c1-600 | tail -20; echo "CHAIN_FAILED: visible が通らない"; exit 1; }
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p131_i1.py visible_d visible_g || { echo "CHAIN_FAILED: I1 (visible) が通らない"; exit 1; }
# ---- 段 2
Q=$SM/.queue; rm -rf $Q; mkdir -p $Q
worker() {  # G
  local G=$1 n
  for n in jnp_c1 e180_400 mb32; do
    mkdir $Q/$n 2>/dev/null || continue
    nbrun $G $n $NBG --soft "$SOFT28"
  done
}
worker $GA > $L/smoke_wa.log 2>&1 & P1=$!
worker $GB > $L/smoke_wb.log 2>&1 & P2=$!
wait $P1; wait $P2
cat $L/smoke_wa.log $L/smoke_wb.log
bad=0
for n in jnp_c1 e180_400 mb32; do { usable $SM/$n $NBG && h131 $SM/$n; } || { usable $SM/$n $NBG --why; bad=1; }; done
[ $bad = 0 ] || { echo "CHAIN_FAILED: usable でない run か p131_health の bad"; exit 1; }
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p131_i1.py visible_d visible_g jnp_c1 e180_400 mb32; rc=$?
[ $rc = 0 ] || { echo "CHAIN_FAILED: I1 が通らない (experiments/evidence/p131-smoke/i1.json)"; exit 1; }
echo "=== $(date '+%F %T') p131 smoke DONE (I1 は experiments/evidence/p131-smoke/i1.json)"
