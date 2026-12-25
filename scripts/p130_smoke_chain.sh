#!/usr/bin/env bash
# PROP-130 LB の段の smoke: δ_J+守りの NB (casmi26-p130g-src、scripts/p130_make_nb.py = p128g の重みの差し替え + p131_patch_nb) × upload する木そのもの
# (v5 の 4 本 + casmi26-p121-a + casmi26-p125-c + casmi26-p130-c、scripts/p130_nbrun.py)。scripts/p128_smoke_chain.sh・p131_smoke_chain.sh の型 (GPU 2 枚、gpu_pick で取り worker ごとに持ち続ける)。
# e1 の注入の器は δ+守りの NB と同じ (重みしか変えていない) ので H5a・u4 は回さない (p128-smoke で通過、W の検査で ctab の特徴が基準の run と一致を見る)。
#   段 1: GPU a で visible_g → fault (casmi26-p130-c の故障注入の木、load のセルで止まる = S5) → visible_g が usable・p131_health の bad 0・S5 発火・identity (B2・W) でなければ止まる
#   段 2: 6 lane (重い順 jnp_c1・e180_400・rest_0・rest_1・rest_2・mb32) を kernel g (hidden の分岐、--soft は p128 と同じ) で 2 worker が取り合う
#        (worker b は GPU が空くまで待ち、lane が残っていなければ取らない)
#   段 3: usable の全部・S5・upload する木の __pycache__ 0 → scripts/p130_identity.py (B2・G0・G3・E1・W・REF・m5・S5・T、線は commit 済み)
#   CASMI_OWNER=PROP-130 nohup scripts/notify_run.sh p130-smoke data/processed/p130/logs/smoke.log -- bash scripts/p130_smoke_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
D=$(realpath data)/processed/p130; SM=$D/smoke; L=$D/logs; mkdir -p $SM $L
NBG=$(realpath data)/processed/kaggle_push/casmi26-p130g-src/casmi26-p130g.ipynb
HL='# [PROP-128] δ の重み・注入の器・守りの Dataset'
SOFT28="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"
python3 -c "
import json,hashlib
d=json.load(open('experiments/evidence/p130-smoke/make_nb.json'))
assert hashlib.sha256(open(d['out'],'rb').read()).hexdigest()==d['out_sha'], 'NB が make_nb の出力と違う'
d=json.load(open('experiments/evidence/p130-smoke/dataset.json'))
assert hashlib.sha256(open(d['tree']+'/MANIFEST.json','rb').read()).hexdigest()==d['manifest_sha'], 'Dataset の木が dataset.json と違う'
" || { echo "CHAIN_FAILED NB か Dataset の sha"; exit 2; }
comp() {
  case $1 in
    e180_400) echo $(realpath data)/processed/p033/panels/e180_400 ;;
    rest_*) echo $(realpath data)/processed/p105/s1/comp/$1 ;;
    jnp_c1) echo $(realpath data)/processed/p093/diag/jnp_c1/comp ;;
    mb32) echo $(realpath data)/processed/p111/judge/comp/mb32 ;;
    visible_g|fault) echo $(realpath data)/raw ;;
  esac
}
usable() { local w=$1 nb=$2; shift 2; python3 scripts/p128_usable.py "$w" --sha "$(sha256sum $nb | cut -d' ' -f1)" "$@"; }
h131() { python3 -c "import json,sys;d=json.load(open('$1/kroot/kaggle/working/p131_health.json'));h=json.load(open('$1/kroot/kaggle/working/p128_health.json'));print('p131', d.get('mode'), d.get('bad'), d.get('recheck'), '| p130', h.get('prop'), h.get('arm'), h.get('n_trees'));sys.exit(0 if d.get('bad')==[] and 'stats' in d and h.get('arm')=='delta_J' and h.get('n_trees')==370 else 1)"; }
pick() { for k in $(seq 1 480); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
LANES="jnp_c1 e180_400 rest_0 rest_1 rest_2 mb32"
qleft() { local n; for n in $LANES; do [ -d $SM/.queue/$n ] || return 0; done; return 1; }   # 取られていない lane が残っているか
pickq() { for k in $(seq 1 480); do qleft || return 1; g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }   # GPU b: lane が残る間だけ待つ
nbrun() {  # G name nb [extra args...]
  local G=$1 name=$2 nb=$3; shift 3
  local w=$SM/$name hid=
  if [ $name = fault ]; then [ -f $w/run.json ] && { echo "skip fault (済み)"; return 0; }
  elif usable $w $nb && h131 $w; then echo "skip $name"; return 0; fi
  rm -rf $w
  case $name in visible*|fault) ;; *) hid=1;; esac
  touch $CLAIM/$G 2>/dev/null || true
  echo "=== $(date '+%F %T') $name (GPU $G, NB $(basename $nb), hidden ${hid:-0})"
  env KAGGLE_IS_COMPETITION_RERUN=$hid CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 \
    scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p130_nbrun.py "$@" --nb $nb --comp $(comp $name) --work $w > $L/smoke_$name.log 2>&1 || true
  touch $CLAIM/$G 2>/dev/null || true
  python3 -c "import json;d=json.load(open('$w/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)), [x['i'] for x in d.get('soft_fail',[])])"
  [ $name = fault ] && return 0
  usable $w $nb --why; h131 $w
  if usable $w $nb; then rm -f $w/kroot/kaggle/working/work/spec_it.npy $w/kroot/kaggle/working/work/spec_mz.npy; fi
}
echo "=== $(date '+%F %T') p130-smoke start (NB g $(sha256sum $NBG | cut -c1-12))"
GA=$(pick) || { echo "CHAIN_FAILED GPU a が空かない"; exit 1; }
echo "GPU a=$GA (b は段 2 で lane が残る間だけ待って取る、11-06: PROP-129 の smoke が 2 枚を使っている)"
# ---- 段 1 (GPU a で visible_g → fault の順。fault は load のセルで止まるので数分)
nbrun $GA visible_g $NBG > $L/smoke_s1a.log 2>&1
nbrun $GA fault $NBG --fault --stop-after "$HL" > $L/smoke_s1b.log 2>&1
cat $L/smoke_s1a.log $L/smoke_s1b.log
usable $SM/visible_g $NBG && h131 $SM/visible_g || { grep -h '^\[p13[01]\]\|^\[p128\]\|Error' $L/smoke_visible_g.log | cut -c1-600 | tail -20; echo "CHAIN_FAILED: visible が通らない"; exit 1; }
python3 -c "import json,sys;e=json.load(open('$SM/fault/run.json')).get('error') or '';print('fault:', e[:200]);sys.exit(0 if 'casmi26-p130-c のファイルが MANIFEST と違う' in e else 1)" || { echo "CHAIN_FAILED: fault (S5) が発火しない"; exit 1; }
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p130_identity.py --runs visible_g > $L/smoke_identity_s1.log 2>&1
tail -3 $L/smoke_identity_s1.log | cut -c1-600
grep -q '"B2": true' $L/smoke_identity_s1.log && grep -q '"W": true' $L/smoke_identity_s1.log || { echo "CHAIN_FAILED: identity (visible) の B2 か W が通らない"; exit 1; }
# ---- 段 2
Q=$SM/.queue; rm -rf $Q; mkdir -p $Q
worker() {  # G
  local G=$1 n
  for n in $LANES; do
    mkdir $Q/$n 2>/dev/null || continue
    nbrun $G $n $NBG --soft "$SOFT28"
  done
}
wb() { local GB; GB=$(pickq) || { echo "GPU b は取らない (lane が残っていない)"; return 0; }; echo "GPU b=$GB"; worker $GB; }
worker $GA > $L/smoke_wa.log 2>&1 & P1=$!
wb > $L/smoke_wb.log 2>&1 & P2=$!
wait $P1; wait $P2
cat $L/smoke_wa.log $L/smoke_wb.log
left=$(/usr/bin/find $(realpath data)/processed/kaggle_assets/casmi26-p130-c -name __pycache__ | wc -l)
echo "upload する木の __pycache__: $left (0 のはず)"
[ "$left" = 0 ] || { echo "CHAIN_FAILED: upload する木に __pycache__ ができた"; exit 1; }
bad=0
for n in jnp_c1 e180_400 rest_0 rest_1 rest_2 mb32; do { usable $SM/$n $NBG && h131 $SM/$n; } || { usable $SM/$n $NBG --why; bad=1; }; done
[ $bad = 0 ] || { echo "CHAIN_FAILED: usable でない run か p131_health の bad"; exit 1; }
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p130_identity.py > $L/smoke_identity.log 2>&1; rc=$?
tail -12 $L/smoke_identity.log | cut -c1-600
[ $rc = 0 ] || { echo "CHAIN_FAILED: identity が通らない (rc $rc、experiments/evidence/p130-smoke/identity_summary.json)"; exit 1; }
echo "=== $(date '+%F %T') p130 smoke DONE (identity は experiments/evidence/p130-smoke/identity_summary.json)"
