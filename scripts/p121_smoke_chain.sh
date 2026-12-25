#!/usr/bin/env bash
# PROP-121 段 3 の smoke: p121 の NB (casmi26-p121-src、scripts/p121_make_nb.py) × upload する木そのもの (v5 の 4 本 + casmi26-p121-a、scripts/p121_nbrun.py)。
#   lane 1: fault (故障注入の木、A のセルで止まる = MANIFEST の照合の assert が発火、N4) → visible (alpha_d、時間の pass 込み) → visible_off (P121_MODE=off、N3)
#   lane 2: e180_400 (T の主) → mb32_off (N3) → mb32
#   lane 3: jnp_c1 → rest_0 → rest_1 → rest_2
#   各 run: --capture c15 (実際に読まれた _AG86、N1)。A のセルは working/p121/lists_c12.pkl (c12 の入口の list)・p121_health.json を書く
#   identity (N1・N2′・N3) は後段 scripts/p121_n2_chain.sh (N2′ の再生 → p121_identity) — この chain は nbrun だけ
# PYTHONDONTWRITEBYTECODE=1: upload する木に __pycache__ を書かない。落ちたら直して再起動すれば usable な run を飛ばす
#   CASMI_OWNER=PROP-121 nohup scripts/notify_run.sh p121-smoke data/processed/p121/logs/smoke.log -- bash scripts/p121_smoke_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
D=$(realpath data)/processed/p121; SM=$D/smoke; L=$D/logs; mkdir -p $SM $L
NB=$(realpath data)/processed/kaggle_push/casmi26-p121-src/casmi26-p121.ipynb
HA='# [PROP-121] A (H′) の表と α_d の list 変換'
H15='# [PROP-033 置換 A+p4'
SOFT28="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"
python3 -c "import json,hashlib;d=json.load(open('experiments/evidence/p121-smoke/make_nb.json'));assert hashlib.sha256(open('$NB','rb').read()).hexdigest()==d['out_sha'], 'NB が make_nb の出力と違う'" || { echo "CHAIN_FAILED NB の sha"; exit 2; }
python3 -c "import json,hashlib;d=json.load(open('experiments/evidence/p121-smoke/dataset.json'));assert hashlib.sha256(open(d['tree']+'/MANIFEST.json','rb').read()).hexdigest()==d['manifest_sha'], 'Dataset の木が dataset.json と違う'" || { echo "CHAIN_FAILED Dataset の sha"; exit 2; }
comp() {
  case ${1%_off} in
    e180_400) echo $(realpath data)/processed/p033/panels/e180_400 ;;
    rest_*) echo $(realpath data)/processed/p105/s1/comp/${1%_off} ;;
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
ok = {33, 34, 35} <= {c['i'] for c in r['cells']} and os.path.exists(os.path.join(w, 'kroot/kaggle/working/submission.csv'))
sys.exit(0 if ok else 1)
PY
}
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {  # name [extra args...]
  local name=$1; shift
  local w=$SM/$name mode=alpha_d
  case $name in *_off) mode=off;; esac
  if [ $name = fault ]; then [ -f $w/run.json ] && { echo "skip fault (済み)"; return 0; }
  elif usable $w; then echo "skip $name"; return 0; fi
  rm -rf $w
  local G; G=$(pick) || { echo "$name: GPU が 4 h 空かない"; return 1; }
  touch $CLAIM/$G 2>/dev/null || true
  echo "=== $(date '+%F %T') $name (GPU $G, P121_MODE $mode)"
  local hid=   # R2: α_d の panel の lane は hidden の分岐 (n_B の帯・作れない分子の上限・mode の assert) も通す。off と visible・fault には立てない
  case $name in visible|fault|*_off) ;; *) hid=1;; esac
  KAGGLE_IS_COMPETITION_RERUN=$hid P121_MODE=$mode CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p121_nbrun.py "$@" --nb $NB \
    --comp $(comp $name) --work $w > $L/smoke_$name.log 2>&1 || true
  python3 -c "import json;d=json.load(open('$w/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)), [x['i'] for x in d.get('soft_fail',[])])"
}
echo "=== $(date '+%F %T') p121-smoke start (NB $(sha256sum $NB | cut -c1-12))"
lane1() { run fault --fault --stop-after "$HA"; run visible --capture "$H15"; run visible_off --capture "$H15"; }
lane2() { sleep 60; run e180_400 --capture "$H15" --soft "$SOFT28"; run mb32_off --capture "$H15" --soft "$SOFT28"; run mb32 --capture "$H15" --soft "$SOFT28"; }
lane3() { sleep 120; for l in jnp_c1 rest_0 rest_1 rest_2; do run $l --capture "$H15" --soft "$SOFT28"; done; }
lane1 > $L/smoke_lane1.log 2>&1 & P1=$!
lane2 > $L/smoke_lane2.log 2>&1 & P2=$!
lane3 > $L/smoke_lane3.log 2>&1 & P3=$!
wait $P1; wait $P2; wait $P3
cat $L/smoke_lane1.log $L/smoke_lane2.log $L/smoke_lane3.log
left=$(/usr/bin/find $(realpath data)/processed/kaggle_assets/casmi26-p121-a -name __pycache__ | wc -l)
echo "upload する木の __pycache__: $left (0 のはず)"
[ "$left" = 0 ] || { echo "CHAIN_FAILED: upload する木に __pycache__ ができた"; exit 1; }
bad=0
for n in visible visible_off e180_400 mb32_off mb32 jnp_c1 rest_0 rest_1 rest_2; do usable $SM/$n || { echo "NOT usable: $n"; bad=1; }; done
python3 -c "import json;d=json.load(open('$SM/fault/run.json'));e=d.get('error') or '';import sys;sys.exit(0 if 'casmi26-p121-a のファイルが MANIFEST と違う' in e else 1)" || { echo "NOT fired: fault (N4)"; bad=1; }
[ $bad = 0 ] || { echo "CHAIN_FAILED: usable でない run か N4 不発"; exit 1; }
echo "=== $(date '+%F %T') p121 smoke DONE"
