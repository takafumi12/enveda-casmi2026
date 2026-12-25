#!/usr/bin/env bash
# PROP-104 段 2 (c1027-C) の smoke と identity (p104-s2-rule): c1027-C の NB (casmi26-p104c-src、knob は今の値) × casmi26-p103-assets の
# 新しい版 (読まない第三者の重み 9 本を外した) が δ′4 と同じ出力を出すか。
#   lane 1: fault (c の NB × 元の assets、cell 3 で止まる = [p104c] の assert が発火) → visible (全セル) → e180_400 (inject、cell 31 の後で止める)
#   lane 2: mb116 (inject = cell 10 は psmoke の capture、HE1 は 1 行・LOADED は外す (T0 と同じ型)、cell 31 の後で止める、~5.5 h)
#   lane 3: jnp_c1 (全セル、段の健全性 cell の失敗は T0 と同じ文言だけ許す)
#   全部の後: scripts/p104_c_identity.py (.venv、casmi.metric の key) → experiments/evidence/p104-s2/identity.json
# PYTHONDONTWRITEBYTECODE=1: assets の木に __pycache__ を書かない (upload する木を汚さない。Kaggle の /kaggle/input は読み出し専用)
# 落ちたら直して再起動すれば ok の run を飛ばす (fault は run.json があれば飛ばす)
#   CASMI_OWNER=PROP-104 nohup scripts/notify_run.sh p104-s2c data/processed/p104/logs/s2c.log -- scripts/p104_c_smoke_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
D=$(realpath data)/processed/p104
SM=$D/s2c; L=$D/logs; mkdir -p $SM $L
NB=$(realpath data)/processed/kaggle_push/casmi26-p104c-src/casmi26-p103s.ipynb
PS=$(realpath data)/processed/p103/s3/psmoke
H3='# CASMI26 v4n'
H10='# all molecules -> base lists'
HE1='# [PROP-102p 追加] engine 1 (Q + own_d) の健全性'
HL='# [PROP-102p 追加] LOADED の検査'
H27='# [PROP-062 追加] 式をまたぐ GLACIER の健全性'
E27="AssertionError(['hidden で GL の届く分子が半数未満'])"
H31='# [PROP-026 追加] 採点経路の唯一の改変'
test -s $NB && test -s $PS/mb116/capture/cell10.pkl && test -s $PS/e180_400/capture/cell10.pkl
python3 -c "import json;d=json.load(open('experiments/evidence/p104-s2/make_nb.json'));import hashlib;assert hashlib.sha256(open('$NB','rb').read()).hexdigest()==d['out_sha'] and d['alpha']==0.6, 'NB が make_nb の出力と違う'"
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {  # name assets(new|old) comp nb [extra args...]
  local name=$1 as=$2 comp=$3 nb=$4; shift 4
  [ -f $SM/$name/run.json ] && python3 -c "import json,sys;sys.exit(0 if json.load(open('$SM/$name/run.json'))['ok'] else 1)" && { echo "skip $name"; return 0; }
  [ "$name" = fault ] && [ -f $SM/$name/run.json ] && { echo "skip $name (済み)"; return 0; }
  rm -rf $SM/$name
  G=$(pick); echo "=== $(date '+%F %T') $name (GPU $G, assets $as)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p104_c_nbrun.py --assets $as --nb $nb --comp $comp \
    --work $SM/$name "$@" > $L/s2c_$name.log 2>&1 || true
  python3 -c "import json;d=json.load(open('$SM/$name/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)), [x['i'] for x in d.get('soft_fail',[])])"
}
echo "=== $(date '+%F %T') p104-s2c start (NB $(sha256sum $NB | cut -c1-12))"
python3 - <<PY
import json
nb = json.load(open('$NB')); S = lambda c: ''.join(c['source'])
g = json.loads(json.dumps(nb)); G = g['cells']
he = [i for i, c in enumerate(G) if S(c).startswith('$HE1')]; assert len(he) == 1
tl = '_Q102.nets = None; torch.cuda.empty_cache()'
assert S(G[he[0]]).count(tl) == 1
G[he[0]] = dict(G[he[0]], source='# [p104 t0] engine 1 は inject (健全性の検査は外す) — Q の 4 net を GPU から外すだけ (提出 NB の HE1 の末尾と同じ)\n' + tl + '\n')
il = [i for i, c in enumerate(G) if S(c).startswith('$HL')]; assert len(il) == 1
del G[il[0]]
json.dump(g, open('$SM/nb_inj.ipynb', 'w'), indent=1, ensure_ascii=False)
print('nb_inj (c1027-C): HE1 を 1 行に・LOADED を外した (T0 の nb_inj と同じ作り方)', len(nb['cells']), '->', len(G))
PY
lane1() {
  run fault old data/raw $NB --stop-after "$H3"
  python3 -c "
import json, sys
d = json.load(open('$SM/fault/run.json'))
f = d['ok'] is False and '[p104c]' in (d.get('error') or '')
print('fault fired (c の NB × 元の assets で cell 3 が止まる):', f, (d.get('error') or '')[:200]); sys.exit(0 if f else 1)"
  run visible new data/raw $NB
  run e180_400 new data/processed/p033/panels/e180_400 $SM/nb_inj.ipynb --inject "$H10=$PS/e180_400/capture/cell10.pkl" \
    --soft "$H27=$E27" --stop-after "$H31"
}
lane2() { sleep 90; run mb116 new data/processed/p033/panels/mb116 $SM/nb_inj.ipynb --inject "$H10=$PS/mb116/capture/cell10.pkl" --stop-after "$H31"; }
lane3() { sleep 180; run jnp_c1 new data/processed/p093/diag/jnp_c1/comp $NB \
            --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p102/c1/own3d_fix_q/run.json; }
lane1 > $L/s2c_lane1.log 2>&1 & P1=$!
lane2 > $L/s2c_lane2.log 2>&1 & P2=$!
lane3 > $L/s2c_lane3.log 2>&1 & P3=$!
rc=0; wait $P1 || rc=1; wait $P2 || rc=1; wait $P3 || rc=1
cat $L/s2c_lane1.log $L/s2c_lane2.log $L/s2c_lane3.log
for n in visible e180_400 mb116 jnp_c1; do
  python3 -c "import json,sys;sys.exit(0 if json.load(open('$SM/$n/run.json'))['ok'] else 1)" || { echo "run $n が ok でない"; rc=1; }
done
[ $rc -eq 0 ] || { echo "CHAIN_FAILED: lane が失敗"; exit 1; }
left=$(/usr/bin/find $(realpath data)/processed/kaggle_assets/casmi26-p104c-assets -name __pycache__ | wc -l)
echo "assets の木の __pycache__: $left (0 のはず)"
echo "=== $(date '+%F %T') identity"
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p104_c_identity.py > $L/s2c_identity.log 2>&1 || { tail -n 30 $L/s2c_identity.log; echo "CHAIN_FAILED: identity"; exit 1; }
grep -h '^\[p104 c identity\]\|^visible\|^jnp_c1\|^mb116\|^e180_400\|^fault' $L/s2c_identity.log | cut -c1-400
[ "$left" = 0 ] || { echo "CHAIN_FAILED: assets の木に __pycache__ ができた"; exit 1; }
echo "=== $(date '+%F %T') p104-s2c DONE"
