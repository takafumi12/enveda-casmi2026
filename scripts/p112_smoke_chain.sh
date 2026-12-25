#!/usr/bin/env bash
# PROP-112 段 3 の smoke と identity: v5 の NB (casmi26-p112-src) × upload する木そのもの (own v2・assets v3、scripts/p112_nbrun.py)。
#   lane 1: fault (cell 9 の定数が v4 のままの NB × 新しい own、code cell 9 で止まる = [p102p] の assert が発火) → visible (全セル、時間を記録)
#   lane 2: mb32 (段 1 と同じ comp・同じ引数、~3.5 h)
#   lane 3: jnp_c1 → e180_400 (段 1 と同じ引数)
#   identity の参照 = 段 1 の 9c′ の本走 data/processed/p112/runs/9c/<lane> (v4 NB 3974382a + 9c′)
#   全部の後: scripts/p112_identity.py (.venv、casmi.metric の key) → experiments/evidence/p112-smoke/identity.json
# PYTHONDONTWRITEBYTECODE=1: upload する木に __pycache__ を書かない。落ちたら直して再起動すれば usable な run を飛ばす
#   CASMI_OWNER=PROP-112 nohup scripts/notify_run.sh p112-smoke data/processed/p112/logs/smoke.log -- bash scripts/p112_smoke_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
D=$(realpath data)/processed/p112; SM=$D/smoke; L=$D/logs; mkdir -p $SM $L
NB=$(realpath data)/processed/kaggle_push/casmi26-p112-src/casmi26-p103s.ipynb
NBF=$(realpath data)/processed/kaggle_push/casmi26-p112-fault/casmi26-p103s.ipynb
H15='# v1 engine exactly as in v3.6 (FPNet A, EngineCfg(generate=True)) wrapped by V1FE (recording hooks + families)'
SOFT28="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"
python3 -c "import json,hashlib;d=json.load(open('experiments/evidence/p112-smoke/make_nb.json'));assert hashlib.sha256(open('$NB','rb').read()).hexdigest()==d['out_sha'], 'NB が make_nb の出力と違う'" || { echo "CHAIN_FAILED NB の sha"; exit 2; }
comp() {
  case $1 in
    e180_400) echo $(realpath data)/processed/p033/panels/e180_400 ;;
    jnp_c1) echo $(realpath data)/processed/p093/diag/jnp_c1/comp ;;
    mb32) echo $(realpath data)/processed/p111/judge/comp/mb32 ;;
    visible|fault) echo $(realpath data)/raw ;;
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
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {  # name nb [extra args...]
  local name=$1 nb=$2; shift 2
  local w=$SM/$name
  if [ $name = fault ]; then [ -f $w/run.json ] && { echo "skip fault (済み)"; return 0; }
  elif usable $w; then echo "skip $name"; return 0; fi
  rm -rf $w
  local G; G=$(pick) || { echo "$name: GPU が 4 h 空かない"; return 1; }
  touch $CLAIM/$G 2>/dev/null || true
  echo "=== $(date '+%F %T') $name (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p112_nbrun.py --nb $nb --comp $(comp $name) \
    --work $w "$@" > $L/smoke_$name.log 2>&1 || true
  python3 -c "import json;d=json.load(open('$w/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)), [x['i'] for x in d.get('soft_fail',[])])"
}
echo "=== $(date '+%F %T') p112-smoke start (NB $(sha256sum $NB | cut -c1-12))"
lane1() { run fault $NBF --stop-after "$H15"; run visible $NB; }
lane2() { sleep 60; run mb32 $NB --soft "$SOFT28"; }
lane3() { sleep 120; run jnp_c1 $NB --soft "$SOFT28"; run e180_400 $NB --soft "$SOFT28"; }
lane1 > $L/smoke_lane1.log 2>&1 & P1=$!
lane2 > $L/smoke_lane2.log 2>&1 & P2=$!
lane3 > $L/smoke_lane3.log 2>&1 & P3=$!
wait $P1; wait $P2; wait $P3
cat $L/smoke_lane1.log $L/smoke_lane2.log $L/smoke_lane3.log
left=$(/usr/bin/find $(realpath data)/processed/kaggle_assets/casmi26-p112-assets $(realpath data)/processed/kaggle_assets/casmi26-p112-own -name __pycache__ | wc -l)
echo "upload する木の __pycache__: $left (0 のはず)"
echo "=== $(date '+%F %T') identity"
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p112_identity.py > $L/smoke_identity.log 2>&1; rc=$?
grep -h '^\[p112 identity\]\|^visible\|^jnp_c1\|^mb32\|^e180_400\|^fault' $L/smoke_identity.log | cut -c1-400
[ $rc -eq 0 ] || { tail -n 20 $L/smoke_identity.log; echo "CHAIN_FAILED: identity (rc $rc)"; exit 1; }
[ "$left" = 0 ] || { echo "CHAIN_FAILED: upload する木に __pycache__ ができた"; exit 1; }
echo "=== $(date '+%F %T') p112 smoke DONE"
