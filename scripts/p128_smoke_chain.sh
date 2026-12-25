#!/usr/bin/env bash
# PROP-128 段 3 の smoke: p128 の NB 2 本 (casmi26-p128{d,g}-src、scripts/p128_make_nb.py) × upload する木そのもの
# (v5 の 4 本 + casmi26-p121-a + casmi26-p125-c + casmi26-p128-c、scripts/p128_nbrun.py)。scripts/p127_smoke_chain.sh の型。GPU は 2 枚 (worker a・b、gpu_pick で空いた GPU を取り worker ごとに持ち続ける。11-04 は PROP-127 の smoke が GPU 1〜3 を使っていたので空くまで待つ、最長 8 h)。
#   段 1 (実装レビュー R6): visible を d (守り off、CELL_E の後を capture = 単体の検査 u4) と g (守り on) で回し、H5a の器を visible_d の集合で、
#        手元の器の床 (jnp_c1 の 2 回目) を回す → usable(visible_d・visible_g) と u4 が通らなければ止まる
#   段 2: fault (casmi26-p128-c の故障注入の木、load のセルで止まる = S5) → 6 lane を kernel g (守り on・hidden の分岐) で 2 worker が取り合う
#        (重い順 jnp_c1・e180_400・rest_0・rest_1・rest_2・mb32)。lane ごとに NB の ctab の集合で H5a の器を回す
#   段 3: usable の全部・S5 → scripts/p128_identity.py (B2・G0・G3・H5a・H5b・E1・m5・S5・T、線は commit 済み)
#   CASMI_OWNER=PROP-128 nohup scripts/notify_run.sh p128-smoke data/processed/p128/logs/smoke.log -- bash scripts/p128_smoke_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
D=$(realpath data)/processed/p128; SM=$D/smoke; H5=$D/smoke_h5; L=$D/logs; mkdir -p $SM $H5 $L
NBD=$(realpath data)/processed/kaggle_push/casmi26-p128d-src/casmi26-p128d.ipynb
NBG=$(realpath data)/processed/kaggle_push/casmi26-p128g-src/casmi26-p128g.ipynb
HNB=$D/nb/p128_e1.ipynb
HL='# [PROP-128] δ の重み・注入の器・守りの Dataset'
HE='# [PROP-128] δ の e1 の注入'
SOFT28="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"
PY=.venv/bin/python   # u4 だけ .venv_fwd (capture の pickle の rng に torch.Tensor が入る = p128_nbrun の capture の形、11-04 の u4 の ModuleNotFoundError)
python3 -c "
import json,hashlib
d=json.load(open('experiments/evidence/p128-smoke/make_nb.json'))
for k,v in d['kernels'].items(): assert hashlib.sha256(open(v['out'],'rb').read()).hexdigest()==v['out_sha'], ('NB が make_nb の出力と違う', k)
d=json.load(open('experiments/evidence/p128-smoke/dataset.json'))
assert hashlib.sha256(open(d['tree']+'/MANIFEST.json','rb').read()).hexdigest()==d['manifest_sha'], 'Dataset の木が dataset.json と違う'
" || { echo "CHAIN_FAILED NB か Dataset の sha"; exit 2; }
comp() {
  case $1 in
    e180_400) echo $(realpath data)/processed/p033/panels/e180_400 ;;
    rest_*) echo $(realpath data)/processed/p105/s1/comp/$1 ;;
    jnp_c1) echo $(realpath data)/processed/p093/diag/jnp_c1/comp ;;
    mb32) echo $(realpath data)/processed/p111/judge/comp/mb32 ;;
    visible_d|visible_g|fault) echo $(realpath data)/raw ;;
  esac
}
usable() { local w=$1 nb=$2; shift 2; python3 scripts/p128_usable.py "$w" --sha "$(sha256sum $nb | cut -d' ' -f1)" "$@"; }
pick() { for k in $(seq 1 480); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
nbrun() {  # G name nb [extra args...]
  local G=$1 name=$2 nb=$3; shift 3
  local w=$SM/$name hid=
  if [ $name = fault ]; then [ -f $w/run.json ] && { echo "skip fault (済み)"; return 0; }
  elif usable $w $nb; then echo "skip $name"; return 0; fi
  rm -rf $w
  case $name in visible*|fault) ;; *) hid=1;; esac
  touch $CLAIM/$G 2>/dev/null || true
  echo "=== $(date '+%F %T') $name (GPU $G, NB $(basename $nb), hidden ${hid:-0})"
  env KAGGLE_IS_COMPETITION_RERUN=$hid CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 \
    scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p128_nbrun.py "$@" --nb $nb --comp $(comp $name) --work $w > $L/smoke_$name.log 2>&1 || true
  touch $CLAIM/$G 2>/dev/null || true
  python3 -c "import json;d=json.load(open('$w/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)), [x['i'] for x in d.get('soft_fail',[])])"
  [ $name = fault ] || usable $w $nb --why
  if [ $name != fault ] && usable $w $nb; then rm -f $w/kroot/kaggle/working/work/spec_it.npy $w/kroot/kaggle/working/work/spec_mz.npy; fi
}
h5run() {  # G name comp cands   (p128_inject の器 = 9 lane の capture と同じ NB + 注入の glue、set のモード)
  local G=$1 name=$2 cmp=$3 cands=$4 w=$H5/$2
  [ -f $w/run.json ] && python3 -c "import json,sys;sys.exit(0 if json.load(open('$w/run.json'))['ok'] else 1)" && { echo "skip h5 $name"; return 0; }
  rm -rf $w
  touch $CLAIM/$G 2>/dev/null || true
  echo "=== $(date '+%F %T') h5 $name (GPU $G)"
  P128_MODE=set P128_CANDS=$cands CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python \
    scripts/p103_s3_nbrun.py --nb $HNB --comp $cmp --work $w --stop-after '# [p111 書き出し]' > $L/smoke_h5_$name.log 2>&1 || true
  touch $CLAIM/$G 2>/dev/null || true
  python3 -c "import json;d=json.load(open('$w/run.json'));print('h5 $name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)))"
}
lane() {  # G name
  local G=$1 n=$2
  nbrun $G $n $NBG --soft "$SOFT28"
  usable $SM/$n $NBG || { echo "$n: usable でない、H5a を回さない"; return 0; }
  scripts/run_limited.sh --cores 2 $PY scripts/p128_identity.py --stage cands --run $n --comp $(comp $n) && h5run $G $n $(comp $n) $H5/cands/$n.parquet
}
echo "=== $(date '+%F %T') p128-smoke start (NB d $(sha256sum $NBD | cut -c1-12), g $(sha256sum $NBG | cut -c1-12))"
GA=$(pick) || { echo "CHAIN_FAILED GPU a が空かない"; exit 1; }
sleep 5
GB=$(pick) || { echo "CHAIN_FAILED GPU b が空かない"; exit 1; }
echo "GPU a=$GA b=$GB"
# ---- 段 1
s1a() { nbrun $GA visible_d $NBD --capture "$HE"; usable $SM/visible_d $NBD && scripts/run_limited.sh --cores 2 $PY scripts/p128_identity.py --stage cands --run visible_d --comp $(comp visible_d) \
          && h5run $GA visible_d $(comp visible_d) $H5/cands/visible_d.parquet; }
s1b() { nbrun $GB visible_g $NBG; h5run $GB floor_jnp_c1 $(comp jnp_c1) $D/cands/jnp_c1.parquet
        # 11-04: identity の RUNS は visible_g の H5a も見る (器が無くて FileNotFoundError) → visible_g の集合でも H5a の器を回す
        usable $SM/visible_g $NBG && scripts/run_limited.sh --cores 2 $PY scripts/p128_identity.py --stage cands --run visible_g --comp $(comp visible_g) \
          && h5run $GB visible_g $(comp visible_g) $H5/cands/visible_g.parquet; }
s1a > $L/smoke_s1a.log 2>&1 & P1=$!
s1b > $L/smoke_s1b.log 2>&1 & P2=$!
wait $P1; wait $P2
cat $L/smoke_s1a.log $L/smoke_s1b.log
usable $SM/visible_d $NBD && usable $SM/visible_g $NBG || { grep -h '^\[p128\]' $L/smoke_visible_*.log | cut -c1-600; echo "CHAIN_FAILED: visible が通らない"; exit 1; }
scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p128_identity.py --stage u4 || { echo "CHAIN_FAILED: u4 (実際に走った CELL_L・CELL_E と器の一致) が通らない"; exit 1; }
# ---- 段 2
Q=$SM/.queue; rm -rf $Q; mkdir -p $Q
worker() {  # G
  local G=$1 n
  for n in jnp_c1 e180_400 rest_0 rest_1 rest_2 mb32; do
    mkdir $Q/$n 2>/dev/null || continue
    lane $G $n
  done
}
wa() { nbrun $GA fault $NBD --fault --stop-after "$HL"; worker $GA; }
wa > $L/smoke_wa.log 2>&1 & P1=$!
worker $GB > $L/smoke_wb.log 2>&1 & P2=$!
wait $P1; wait $P2
cat $L/smoke_wa.log $L/smoke_wb.log
left=$(/usr/bin/find $(realpath data)/processed/kaggle_assets/casmi26-p128-c -name __pycache__ | wc -l)
echo "upload する木の __pycache__: $left (0 のはず)"
[ "$left" = 0 ] || { echo "CHAIN_FAILED: upload する木に __pycache__ ができた"; exit 1; }
bad=0
for n in e180_400 mb32 jnp_c1 rest_0 rest_1 rest_2; do usable $SM/$n $NBG || { usable $SM/$n $NBG --why; bad=1; }; [ -f $H5/$n/run.json ] || { echo "h5 $n が無い"; bad=1; }; done
python3 -c "import json,sys;e=json.load(open('$SM/fault/run.json')).get('error') or '';sys.exit(0 if 'casmi26-p128-c のファイルが MANIFEST と違う' in e else 1)" || { echo "NOT fired: fault (S5)"; bad=1; }
[ $bad = 0 ] || { echo "CHAIN_FAILED: usable でない run か H5a の器の欠けか S5 不発"; exit 1; }
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 $PY scripts/p128_identity.py > $L/smoke_identity.log 2>&1; rc=$?
tail -12 $L/smoke_identity.log | cut -c1-600
[ $rc = 0 ] || { echo "CHAIN_FAILED: identity が落ちた (rc $rc)"; exit 1; }
echo "=== $(date '+%F %T') p128 smoke DONE (identity は experiments/evidence/p128-smoke/identity.json)"
