#!/usr/bin/env bash
# PROP-125 段 3 の smoke: p125 の NB (casmi26-p125b-src、scripts/p125_make_nb.py。腕は両方の list を作るので b の NB で回す) ×
# upload する木そのもの (v5 の 4 本 + casmi26-p121-a + casmi26-p125-c、scripts/p125_nbrun.py)。p121_smoke_chain.sh の型。
#   先に: fault (故障注入の木、load のセルで止まる = S5) → visible (両腕、時間の pass 込み)。visible が通らなければ止まる
#   lane 1: visible_off (P125_ARM=off、S4) → visible_cap (P125_CAP_TEST=1、上限の逃げ道)
#   lane 2: e180_400 (T・予算の主) → mb32_off (S4) → mb32
#   lane 3: jnp_c1 → rest_0 → rest_1 → rest_2
#   後段: scripts/p125_identity.py (.venv) で S1・S1′・S2・S3 (6 lane)、scripts/p125_s2p.py (.venv_fwd) で S2′ (10 run)
#   全 run に P125_ALLOW_NOLINES=1 (1 巡目は分布型の線が未焼き、rules_add4 R6)
#   CASMI_OWNER=PROP-125 nohup scripts/notify_run.sh p125-smoke data/processed/p125/logs/smoke.log -- bash scripts/p125_smoke_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
D=$(realpath data)/processed/p125; SM=$D/smoke; L=$D/logs; mkdir -p $SM $L
NB=$(realpath data)/processed/kaggle_push/casmi26-p125b-src/casmi26-p125b.ipynb
HL='# [PROP-125] C の Dataset と腕'
H15='# [PROP-033 置換 A+p4'
SOFT28="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"
python3 -c "import json,hashlib;d=json.load(open('experiments/evidence/p125-smoke/make_nb.json'));assert hashlib.sha256(open('$NB','rb').read()).hexdigest()==d['kernels']['b']['out_sha'], 'NB が make_nb の出力と違う'" || { echo "CHAIN_FAILED NB の sha"; exit 2; }
python3 -c "import json,hashlib;d=json.load(open('experiments/evidence/p125-smoke/dataset.json'));assert hashlib.sha256(open(d['tree']+'/MANIFEST.json','rb').read()).hexdigest()==d['manifest_sha'], 'Dataset の木が dataset.json と違う'" || { echo "CHAIN_FAILED Dataset の sha"; exit 2; }
comp() {
  local n=${1%_off}; n=${n%_cap}
  case $n in
    e180_400) echo $(realpath data)/processed/p033/panels/e180_400 ;;
    rest_*) echo $(realpath data)/processed/p105/s1/comp/$n ;;
    jnp_c1) echo $(realpath data)/processed/p093/diag/jnp_c1/comp ;;
    mb32) echo $(realpath data)/processed/p111/judge/comp/mb32 ;;
    visible|fault) echo $(realpath data)/raw ;;
  esac
}
# [rules_add6 R13 の直し] cells {37,38,39} + submission + (cell 40 か、panel の cell 40 の既知の型の落ち)。p121 の usable {33,34,35} の写し
# (1・2 巡目の {37,39,40} は panel の lane で必ず落ちる cell 40 を要求していた)。here-document を使わない (2 巡目はディスク満杯で here-doc の一時ファイルが作れず全 run が NOT usable)
# [rules_add7 r4] usable は期待する NB の sha (この chain の NB = make_nb の b) を引数で受けて run.json の nb_sha256 と照合する (skip の判定も)
NBSHA=$(sha256sum $NB | cut -d' ' -f1)
usable() { local w=$1; shift; python3 scripts/p125_usable.py "$w" --sha "$NBSHA" "$@"; }
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {  # name [extra args...]
  local name=$1; shift
  local w=$SM/$name arm= cap=
  case $name in *_off) arm=off;; *_cap) cap=1;; esac
  if [ $name = fault ]; then [ -f $w/run.json ] && { echo "skip fault (済み)"; return 0; }
  elif usable $w; then echo "skip $name"; return 0; fi
  rm -rf $w
  local G; G=$(pick) || { echo "$name: GPU が 4 h 空かない"; return 1; }
  touch $CLAIM/$G 2>/dev/null || true
  echo "=== $(date '+%F %T') $name (GPU $G, P125_ARM ${arm:-既定} cap ${cap:-0})"
  local hid=   # panel の lane は hidden の分岐も通す (p121 と同じ)。off・cap と visible・fault には立てない
  case $name in visible*|fault|*_off) ;; *) hid=1;; esac
  env ${arm:+P125_ARM=$arm} ${cap:+P125_CAP_TEST=1} P125_ALLOW_NOLINES=1 KAGGLE_IS_COMPETITION_RERUN=$hid CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 \
    scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p125_nbrun.py "$@" --nb $NB --comp $(comp $name) --work $w > $L/smoke_$name.log 2>&1 || true
  python3 -c "import json;d=json.load(open('$w/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)), [x['i'] for x in d.get('soft_fail',[])])"
  usable $w --why
  # [rules_add6 disk] P125_PRUNE_SPEC=1 なら使える run の train の spectrum の配列 (work/spec_{it,mz}.npy、~1 GB/run、cell 8 が毎回作り直す。identity・S2′・lines は読まない) を消す
  if [ "${P125_PRUNE_SPEC:-0}" = 1 ] && usable $w; then rm -f $w/kroot/kaggle/working/work/spec_it.npy $w/kroot/kaggle/working/work/spec_mz.npy; fi
}
echo "=== $(date '+%F %T') p125-smoke start (NB $(sha256sum $NB | cut -c1-12))"
# 先に fault と visible (12 分子・全セル) を 1 本で通し、落ちたら panel の lane を始めない (pre の役、rules_add4 の反映後の NB)
run fault --fault --stop-after "$HL" > $L/smoke_lane0.log 2>&1
run visible --capture "$H15" >> $L/smoke_lane0.log 2>&1
cat $L/smoke_lane0.log
usable $SM/visible || { grep -h '^\[p125\]' $L/smoke_visible.log | cut -c1-600; echo "CHAIN_FAILED: visible が通らない"; exit 1; }
lane1() { run visible_off --capture "$H15"; run visible_cap --capture "$H15"; }
lane2() { run e180_400 --capture "$H15" --soft "$SOFT28"; run mb32_off --capture "$H15" --soft "$SOFT28"; run mb32 --capture "$H15" --soft "$SOFT28"; }
lane3() { sleep 60; for l in jnp_c1 rest_0 rest_1 rest_2; do run $l --capture "$H15" --soft "$SOFT28"; done; }
lane1 > $L/smoke_lane1.log 2>&1 & P1=$!
lane2 > $L/smoke_lane2.log 2>&1 & P2=$!
lane3 > $L/smoke_lane3.log 2>&1 & P3=$!
wait $P1; wait $P2; wait $P3
cat $L/smoke_lane1.log $L/smoke_lane2.log $L/smoke_lane3.log
left=$(/usr/bin/find $(realpath data)/processed/kaggle_assets/casmi26-p125-c -name __pycache__ | wc -l)
echo "upload する木の __pycache__: $left (0 のはず)"
[ "$left" = 0 ] || { echo "CHAIN_FAILED: upload する木に __pycache__ ができた"; exit 1; }
bad=0
for n in visible visible_off visible_cap e180_400 mb32_off mb32 jnp_c1 rest_0 rest_1 rest_2; do usable $SM/$n || { usable $SM/$n --why; bad=1; }; done
python3 -c "import json;d=json.load(open('$SM/fault/run.json'));e=d.get('error') or '';import sys;sys.exit(0 if 'casmi26-p125-c のファイルが MANIFEST と違う' in e else 1)" || { echo "NOT fired: fault (S5)"; bad=1; }
[ $bad = 0 ] || { echo "CHAIN_FAILED: usable でない run か S5 不発"; exit 1; }
echo "=== $(date '+%F %T') identity (S1〜S3)"
# [rules_add5 R9] identity と S2′ は互いに独立: 両方回してから両方の結果で止める
idok=1; s2ok=1
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p125_identity.py > $L/identity.log 2>&1 || idok=0
tail -8 $L/identity.log
echo "=== $(date '+%F %T') S2′ (.venv_fwd、NB と同じ rdkit)"
scripts/run_limited.sh --cores 1 .venv_fwd/bin/python scripts/p125_s2p.py > $L/s2p.log 2>&1 || s2ok=0
tail -3 $L/s2p.log
[ $idok = 1 ] || { tail -30 $L/identity.log; echo "CHAIN_FAILED: identity"; exit 1; }
[ $s2ok = 1 ] || { tail -15 $L/s2p.log; echo "CHAIN_FAILED: S2′"; exit 1; }
echo "=== $(date '+%F %T') p125 smoke DONE"
