#!/usr/bin/env bash
# PROP-104 段 0 T0 (p104-rule の T0_identity): δ′4 の提出 NB (casmi26-p103s.ipynb) を全セル走らせた基準の出力を作る。
#   e180_400・mb116: engine 1 (cell 10) を PROP-103 smoke の capture (psmoke/<panel>/capture/cell10.pkl = lists_sub103 の元) で inject
#     (engine 1 は GPU で走り直すと 1 位が揃わない)。inject のため HE1 (engine 1 の健全性) は GPU を外す 1 行だけ・LOADED の検査は外す
#     (PROP-103 g1 と同じ型、採点の経路は不変)。下流の段の状態を capture (cell 12・15・20・27・30) して再生の入力と段ごとの照合に使う
#   jnp_c1: 提出 NB を全セル (cell 10 を capture = δ′4 の jnp_c1 の engine 1 の list、μ′ の規則に使う)
# 3 lane を GPU 1 枚ずつで並べる。落ちたら直して再起動すれば ok の run を飛ばす
#   python3 scripts/attention.py claim p104-t0 --owner PROP-104
#   CASMI_OWNER=PROP-104 nohup scripts/notify_run.sh p104-t0 data/processed/p104/logs/t0.log -- scripts/p104_t0_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p104
T0=$D/t0; L=$D/logs; mkdir -p $T0 $L
NB=$(realpath data)/processed/kaggle_push/casmi26-p103s-src/casmi26-p103s.ipynb
PS=$(realpath data)/processed/p103/s3/psmoke
H10='# all molecules -> base lists'
HE1='# [PROP-102p 追加] engine 1 (Q + own_d) の健全性'
HL='# [PROP-102p 追加] LOADED の検査'
CAPS=(--capture '# --- CLAW FIX' --capture '# [PROP-033 置換 A+p4' --capture '# [PROP-042 置換: cell 19' --capture '# [PROP-062 追加 (採点経路)]' --capture '# [PROP-068 追加 (採点経路)]')
test -s $NB && test -s $PS/mb116/capture/cell10.pkl && test -s $PS/e180_400/capture/cell10.pkl
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {  # name comp nb [extra args...]
  local name=$1 comp=$2 nb=$3; shift 3
  [ -f $T0/$name/run.json ] && python3 -c "import json,sys;sys.exit(0 if json.load(open('$T0/$name/run.json'))['ok'] else 1)" && { echo "skip $name"; return 0; }
  rm -rf $T0/$name
  G=$(pick); echo "=== $(date '+%F %T') $name (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p103_s3_nbrun.py --nb $nb --comp $comp \
    --work $T0/$name "$@" > $L/t0_$name.log 2>&1 || true
  python3 -c "import json;d=json.load(open('$T0/$name/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)))"
}
echo "=== $(date '+%F %T') p104-t0 start (NB $(sha256sum $NB | cut -c1-12))"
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
json.dump(g, open('$T0/nb_inj.ipynb', 'w'), indent=1, ensure_ascii=False)
print('nb_inj: HE1 を 1 行に・LOADED を外した', len(nb['cells']), '->', len(G))
PY
lane() {  # panel
  local p=$1
  run $p data/processed/p033/panels/$p $T0/nb_inj.ipynb --inject "$H10=$PS/$p/capture/cell10.pkl" "${CAPS[@]}"
}
lane_c1() { sleep 120; run jnp_c1 data/processed/p093/diag/jnp_c1/comp $NB --capture "$H10" \
              --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p102/c1/own3d_fix_q/run.json; }
lane mb116 > $L/t0_lane_mb116.log 2>&1 & P1=$!
(sleep 60; lane e180_400) > $L/t0_lane_e180_400.log 2>&1 & P2=$!
lane_c1 > $L/t0_lane_jnp_c1.log 2>&1 & P3=$!
rc=0; wait $P1 || rc=1; wait $P2 || rc=1; wait $P3 || rc=1
cat $L/t0_lane_mb116.log $L/t0_lane_e180_400.log $L/t0_lane_jnp_c1.log
for n in mb116 e180_400 jnp_c1; do
  python3 -c "import json,sys;sys.exit(0 if json.load(open('$T0/$n/run.json'))['ok'] else 1)" || { echo "run $n が ok でない"; rc=1; }
done
[ $rc -eq 0 ] || { echo "CHAIN_FAILED: lane が失敗"; exit 1; }
echo "=== $(date '+%F %T') p104-t0 DONE"
