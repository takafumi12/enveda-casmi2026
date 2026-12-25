#!/usr/bin/env bash
# PROP-129 段 3 の smoke: p129 の NB (casmi26-p129-src、scripts/p129_make_nb.py = p128g + 束のセル 3 つ) × upload する木そのもの
# (v5 の 4 本 + casmi26-p121-a + casmi26-p125-c + casmi26-p128-c + casmi26-p129-c、scripts/p129_nbrun.py)。scripts/p128_smoke_chain.sh の型を縮めた物
# (e1 の注入のセルは p128g と同じ = H5a・u4 は PROP-128 で通過済みなので回さない)。GPU は空いた物を最大 2 枚 (gpu_pick を 60 秒ごと、最大 8 h 待つ)
#   段 1: visible (P129_ARM 既定 lr、visible では hidden の分岐に入らない) → usable でなければ止まる。fault (casmi26-p129-c の故障注入、P129 の load で止まる = S5)
#   段 2: 6 lane を hidden の分岐で 2 worker が取り合う (重い順 jnp_c1・e180_400・rest_0・rest_1・rest_2・mb32)
#   段 3 (11-06 の 3 回目から): identity (I1〜I6・S5・T、scripts/p129_identity.py) → 改修の前の smoke (smoke_pre131) との答えの file の strict 一致
#   (scripts/p129_i1.py) → T (scripts/p129_t.py、PROP-131 の式)。NB は p131_patch_nb を当てた物 (ユーザー決定 B)、発火の上限 0.9 (11-06 司令の判断)
#   usable は p129_usable に加えて p131_health の bad 0・mode pool (PROP-131 の smoke chain の h131 と同じ)
#   CASMI_OWNER=PROP-129 nohup scripts/notify_run.sh p129-smoke data/processed/p129/logs/smoke.log -- bash scripts/p129_smoke_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
D=$(realpath data)/processed/p129; SM=$D/smoke; L=$D/logs; mkdir -p $SM $L
NB=$(realpath data)/processed/kaggle_push/casmi26-p129-src/casmi26-p129.ipynb
HL='# [PROP-129] 束の重み・RELX・守りの Dataset'
SOFT28="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"
python3 -c "
import json,hashlib
d=json.load(open('experiments/evidence/p129-smoke/make_nb.json'))
assert hashlib.sha256(open(d['out'],'rb').read()).hexdigest()==d['out_sha'], 'NB が make_nb の出力と違う'
d=json.load(open('experiments/evidence/p129-smoke/dataset.json'))
assert hashlib.sha256(open(d['tree']+'/MANIFEST.json','rb').read()).hexdigest()==d['manifest_sha'], 'Dataset の木が dataset.json と違う'
" || { echo "CHAIN_FAILED NB か Dataset の sha"; exit 2; }
SHA=$(sha256sum $NB | cut -d' ' -f1)
comp() {
  case $1 in
    e180_400) echo $(realpath data)/processed/p033/panels/e180_400 ;;
    rest_*) echo $(realpath data)/processed/p105/s1/comp/$1 ;;
    jnp_c1) echo $(realpath data)/processed/p093/diag/jnp_c1/comp ;;
    mb32) echo $(realpath data)/processed/p111/judge/comp/mb32 ;;
    visible|fault) echo $(realpath data)/raw ;;
  esac
}
h131() { python3 -c "import json,sys;d=json.load(open('$1/kroot/kaggle/working/p131_health.json'));print('p131', d.get('mode'), d.get('bad'), d.get('recheck'));sys.exit(0 if d.get('bad')==[] and 'stats' in d and d.get('mode')=='pool' else 1)" 2>/dev/null; }
usable() { python3 scripts/p129_usable.py "$1" --sha $SHA "${@:2}" && { [ "${2:-}" = --why ] && { h131 "$1"; return $?; }; h131 "$1" >/dev/null; }; }
pick() { for k in $(seq 1 480); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
nbrun() {  # G name [extra args...]
  local G=$1 name=$2; shift 2
  local w=$SM/$name hid=
  if [ $name = fault ]; then [ -f $w/run.json ] && { echo "skip fault (済み)"; return 0; }
  elif usable $w; then echo "skip $name"; return 0; fi
  rm -rf $w
  case $name in visible|fault) ;; *) hid=1;; esac
  touch $CLAIM/$G 2>/dev/null || true
  echo "=== $(date '+%F %T') $name (GPU $G, hidden ${hid:-0})"
  env KAGGLE_IS_COMPETITION_RERUN=$hid CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 \
    scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p129_nbrun.py "$@" --nb $NB --comp $(comp $name) --work $w > $L/smoke_$name.log 2>&1 || true
  touch $CLAIM/$G 2>/dev/null || true
  python3 -c "import json;d=json.load(open('$w/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)), [x['i'] for x in d.get('soft_fail',[])])"
  [ $name = fault ] || usable $w --why
  if [ $name != fault ] && usable $w; then rm -f $w/kroot/kaggle/working/work/spec_it.npy $w/kroot/kaggle/working/work/spec_mz.npy; fi
}
echo "=== $(date '+%F %T') p129-smoke start (NB ${SHA:0:12})"
GA=$(pick) || { echo "CHAIN_FAILED GPU a が空かない"; exit 1; }
touch $CLAIM/$GA 2>/dev/null || true
echo "GPU a=$GA"
# ---- 段 1 (1 枚)
nbrun $GA visible
usable $SM/visible || { grep -h '^\[p1\(2[89]\|31\)\]' $L/smoke_visible.log | cut -c1-600; echo "CHAIN_FAILED: visible が通らない"; exit 1; }
nbrun $GA fault --fault --stop-after "$HL"
python3 -c "import json,sys;e=json.load(open('$SM/fault/run.json')).get('error') or '';sys.exit(0 if 'casmi26-p129-c のファイルが MANIFEST と違う' in e else 1)" || { echo "CHAIN_FAILED: fault (S5) 不発"; exit 1; }
# ---- 段 2 (2 枚目は空いたら)
Q=$SM/.queue; rm -rf $Q; mkdir -p $Q
worker() {  # G
  local G=$1 n
  for n in jnp_c1 e180_400 rest_0 rest_1 rest_2 mb32; do
    mkdir $Q/$n 2>/dev/null || continue
    nbrun $G $n --soft "$SOFT28"
  done
}
worker $GA > $L/smoke_wa.log 2>&1 & P1=$!
pickb() { for k in $(seq 1 480); do [ $(ls $Q | wc -l) -ge 6 ] && return 1; g=$(scripts/gpu_pick.sh 2>/dev/null) && [ "$g" != "$GA" ] && { echo "$g"; return 0; }; sleep 60; done; return 1; }
( sleep 30; GB=$(pickb) && { echo "GPU b=$GB"; worker $GB; } || echo "worker b: GPU が空く前に lane が全部取られた" ) > $L/smoke_wb.log 2>&1 & P2=$!
wait $P1; wait $P2
cat $L/smoke_wa.log $L/smoke_wb.log
# 落ちた lane は 1 回だけ GPU a で再走
for n in jnp_c1 e180_400 rest_0 rest_1 rest_2 mb32; do usable $SM/$n >/dev/null || nbrun $GA $n --soft "$SOFT28"; done
left=$(/usr/bin/find $(realpath data)/processed/kaggle_assets/casmi26-p129-c -name __pycache__ | wc -l)
echo "upload する木の __pycache__: $left (0 のはず)"
[ "$left" = 0 ] || { echo "CHAIN_FAILED: upload する木に __pycache__ ができた"; exit 1; }
bad=0
for n in visible e180_400 mb32 jnp_c1 rest_0 rest_1 rest_2; do usable $SM/$n || { usable $SM/$n --why; bad=1; }; done
[ $bad = 0 ] || { echo "CHAIN_FAILED: usable でない run"; exit 1; }
grep -h '^\[p129\] C\|HEALTH' $L/smoke_*.log | cut -c1-400
# ---- 段 3: identity・改修の前との一致・T
EV=experiments/evidence/p129-smoke
scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p129_identity.py || { echo "CHAIN_FAILED: identity が落ちた"; exit 1; }
python3 -c "import json,sys;d=json.load(open('$EV/identity.json'))['pass_'];print('identity', d);sys.exit(0 if all(d.values()) else 1)" || { echo "CHAIN_FAILED: identity の線 ($EV/identity.json)"; exit 1; }
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p129_i1.py || { echo "CHAIN_FAILED: 改修の前との答えの file の一致 ($EV/i1_pre131.json)"; exit 1; }
scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p129_t.py || { echo "CHAIN_FAILED: T ($EV/t_smoke.json)"; exit 1; }
echo "=== $(date '+%F %T') p129 smoke DONE (identity・i1_pre131・t_smoke は $EV)"
