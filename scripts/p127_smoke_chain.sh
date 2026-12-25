#!/usr/bin/env bash
# PROP-127 段 3 の smoke: p127 の NB (casmi26-p127-src、scripts/p127_make_nb.py) × upload する木そのもの
# (v5 の 4 本 + casmi26-p121-a + casmi26-p125-c + casmi26-p127-c、scripts/p127_nbrun.py)。scripts/p125_smoke_chain.sh の型 (§2.1 段 3)。
#   先に: fault (casmi26-p127-c の故障注入の木、p127 の load のセルで止まる = S5) → visible (守り on、時間の pass 込み)。visible が通らなければ止まる
#   lane 1: visible_off (P127_GUARD_THETA=off、G0)
#   lane 2: e180_400 (T・予算の主) → mb32
#   lane 3: jnp_c1 → rest_0 → rest_1 → rest_2
#   PROP-125 の分布型の線は NB に焼いてある (P125_ALLOW_NOLINES は立てない)。後段の G1〜G4 は scripts/p127_identity.py (別に回す)
#   CASMI_OWNER=PROP-127 nohup scripts/notify_run.sh p127-smoke data/processed/p127/logs/smoke.log -- bash scripts/p127_smoke_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
D=$(realpath data)/processed/p127; SM=$D/smoke; L=$D/logs; mkdir -p $SM $L
NB=$(realpath data)/processed/kaggle_push/casmi26-p127-src/casmi26-p127.ipynb
HL='# [PROP-127] β″_abs の重みと守りの Dataset'
H15='# [PROP-033 置換 A+p4'
SOFT28="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"
python3 -c "import json,hashlib;d=json.load(open('experiments/evidence/p127-smoke/make_nb.json'));assert hashlib.sha256(open('$NB','rb').read()).hexdigest()==d['out_sha'], 'NB が make_nb の出力と違う'" || { echo "CHAIN_FAILED NB の sha"; exit 2; }
python3 -c "import json,hashlib;d=json.load(open('experiments/evidence/p127-smoke/dataset.json'));assert hashlib.sha256(open(d['tree']+'/MANIFEST.json','rb').read()).hexdigest()==d['manifest_sha'], 'Dataset の木が dataset.json と違う'" || { echo "CHAIN_FAILED Dataset の sha"; exit 2; }
comp() {
  local n=${1%_off}
  case $n in
    e180_400) echo $(realpath data)/processed/p033/panels/e180_400 ;;
    rest_*) echo $(realpath data)/processed/p105/s1/comp/$n ;;
    jnp_c1) echo $(realpath data)/processed/p093/diag/jnp_c1/comp ;;
    mb32) echo $(realpath data)/processed/p111/judge/comp/mb32 ;;
    visible|fault) echo $(realpath data)/raw ;;
  esac
}
NBSHA=$(sha256sum $NB | cut -d' ' -f1)
usable() { local w=$1; shift; python3 scripts/p127_usable.py "$w" --sha "$NBSHA" "$@"; }
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {  # name [extra args...]
  local name=$1; shift
  local w=$SM/$name off=
  case $name in *_off) off=1;; esac
  if [ $name = fault ]; then [ -f $w/run.json ] && { echo "skip fault (済み)"; return 0; }
  elif usable $w; then echo "skip $name"; return 0; fi
  rm -rf $w
  local G; G=$(pick) || { echo "$name: GPU が 4 h 空かない"; return 1; }
  touch $CLAIM/$G 2>/dev/null || true
  echo "=== $(date '+%F %T') $name (GPU $G, P127_GUARD_THETA ${off:+off})"
  local hid=   # panel の lane は hidden の分岐も通す (p125 と同じ)。off と visible・fault には立てない
  case $name in visible*|fault|*_off) ;; *) hid=1;; esac
  env ${off:+P127_GUARD_THETA=off} KAGGLE_IS_COMPETITION_RERUN=$hid CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 \
    scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p127_nbrun.py "$@" --nb $NB --comp $(comp $name) --work $w > $L/smoke_$name.log 2>&1 || true
  python3 -c "import json;d=json.load(open('$w/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)), [x['i'] for x in d.get('soft_fail',[])])"
  usable $w --why
  if [ "${P127_PRUNE_SPEC:-1}" = 1 ] && usable $w; then rm -f $w/kroot/kaggle/working/work/spec_it.npy $w/kroot/kaggle/working/work/spec_mz.npy; fi
}
echo "=== $(date '+%F %T') p127-smoke start (NB $(sha256sum $NB | cut -c1-12))"
run fault --fault --stop-after "$HL" > $L/smoke_lane0.log 2>&1
run visible --capture "$H15" >> $L/smoke_lane0.log 2>&1
cat $L/smoke_lane0.log
usable $SM/visible || { grep -h '^\[p12[57]\]' $L/smoke_visible.log | cut -c1-600; echo "CHAIN_FAILED: visible が通らない"; exit 1; }
lane1() { run visible_off --capture "$H15"; }
lane2() { run e180_400 --capture "$H15" --soft "$SOFT28"; run mb32 --capture "$H15" --soft "$SOFT28"; }
lane3() { sleep 60; for l in jnp_c1 rest_0 rest_1 rest_2; do run $l --capture "$H15" --soft "$SOFT28"; done; }
lane1 > $L/smoke_lane1.log 2>&1 & P1=$!
lane2 > $L/smoke_lane2.log 2>&1 & P2=$!
lane3 > $L/smoke_lane3.log 2>&1 & P3=$!
wait $P1; wait $P2; wait $P3
cat $L/smoke_lane1.log $L/smoke_lane2.log $L/smoke_lane3.log
left=$(/usr/bin/find $(realpath data)/processed/kaggle_assets/casmi26-p127-c -name __pycache__ | wc -l)
echo "upload する木の __pycache__: $left (0 のはず)"
[ "$left" = 0 ] || { echo "CHAIN_FAILED: upload する木に __pycache__ ができた"; exit 1; }
bad=0
for n in visible visible_off e180_400 mb32 jnp_c1 rest_0 rest_1 rest_2; do usable $SM/$n || { usable $SM/$n --why; bad=1; }; done
python3 -c "import json;d=json.load(open('$SM/fault/run.json'));e=d.get('error') or '';import sys;sys.exit(0 if 'casmi26-p127-c のファイルが MANIFEST と違う' in e else 1)" || { echo "NOT fired: fault (S5)"; bad=1; }
[ $bad = 0 ] || { echo "CHAIN_FAILED: usable でない run か S5 不発"; exit 1; }
echo "=== $(date '+%F %T') p127 smoke DONE (G1〜G4 は scripts/p127_identity.py)"
