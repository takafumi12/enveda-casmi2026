#!/usr/bin/env bash
# PROP-102 LB probe の offline smoke (提出物そのもの = data/processed/kaggle_push/casmi26-p102p-src の NB、scripts/p102p_nbrun.py で手元に通す)。
#   lane 1: visible (可視 12 の commit の分岐、全セル) → fault (cell 15 で ranker_v4b を読ませ、LOADED の検査を E1 の直後に写して止まるか) → mb116 (E1 の健全性まで、cell 17 を capture)
#   lane 2: e180_400 (E1 の健全性まで、cell 17 を capture)
#   lane 3: jnp_c1 (全セル、cell 17 も実際に回す。段の健全性は p102-s0 own_d_q と同じ失敗だけ --soft)
#   最後に scripts/p102p_smoke_cmp.py (list の一致・最終の照合・時間)
# v2 (10-24): ranker own_d_fix・出力 psmoke_v2 (v1 の psmoke は残す)・jnp_c1 の許す失敗は p102-s0fix own_d_q_fix から・
#   fault は「止まる」が期待で、LOADED の bad がちょうど注入した 1 件 (main の ranker_v4b) であることを判定にする
#   CASMI_OWNER=PROP-102 nohup scripts/notify_run.sh p102p-smoke data/processed/p102/logs/psmoke_chain.log -- scripts/p102p_smoke_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p102/logs; mkdir -p $L
MR=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
NB=$MR/data/processed/kaggle_push/casmi26-p102p-src/casmi26-p102p.ipynb
SM=${P102P_SM:-$MR/data/processed/p102/psmoke_v2}; mkdir -p $SM; export P102P_SM=$SM
H17='# all molecules -> base lists'
HE1='# [PROP-102p 追加] engine 1 (Q + own_d) の健全性'
HL='# [PROP-102p 追加] LOADED の検査'
pick() { for k in $(seq 1 180); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {  # name comp [extra args...]
  local name=$1 comp=$2; shift 2
  [ -f $SM/$name/run.json ] && { echo "skip $name"; return 0; }
  G=$(pick); echo "=== $(date '+%F %T') $name (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p102p_nbrun.py --nb ${NBX:-$NB} --comp $comp \
    --work $SM/$name "$@" > $L/psmoke_$name.log 2>&1 || true
  python3 -c "import json;d=json.load(open('$SM/$name/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)))"
}
python3 - <<PY
import json
nb = json.load(open('$NB')); C = nb['cells']; S = lambda c: ''.join(c['source'])
i15 = [i for i, c in enumerate(C) if S(c).startswith('# v1 engine exactly')][0]
ie1 = [i for i, c in enumerate(C) if S(c).startswith('$HE1')][0]
il = [i for i, c in enumerate(C) if S(c).startswith('$HL')][0]
s = S(C[i15]); old = "RK = pickle.load(open(_own102, 'rb'))\n"
assert s.count(old) == 1
C[i15] = dict(C[i15], source=s.replace(old, old + "_fault102 = pickle.load(open(os.path.join(V4MOD, 'ranker_v4b.pkl'), 'rb'))   # [故障注入] Ahmed の ranker を読む\n"))
lc = dict(C[il]); lc['source'] = '# [p102p fault] LOADED の検査の写し\n' + S(C[il])
C.insert(ie1 + 1, lc)
json.dump(nb, open('$SM/nb_fault.ipynb', 'w'), indent=1, ensure_ascii=False)
PY
lane1() {
  run visible data/raw
  NBX=$SM/nb_fault.ipynb run fault data/raw --stop-after '# [p102p fault]'
  echo "fault: 止まるのが期待 (上の ok False は正常)。判定 = 止まった・LOADED の bad がちょうど注入した 1 件"
  python3 -c "
import json, sys
d = json.load(open('$SM/fault/run.json'))
bad = json.load(open('$SM/fault/kroot/kaggle/working/p102p_loaded.json'))['bad']
f = (d['ok'] is False) and len(bad) == 1 and bad[0].startswith('main が Ahmed の重みを読んだ') and bad[0].endswith('ranker_v4b.pkl')
print('fault fired:', f, bad); sys.exit(0 if f else 1)"
  run mb116 $MR/data/processed/p033/panels/mb116 --capture "$H17" --stop-after "$HE1"
}
lane2() { sleep 90; run e180_400 $MR/data/processed/p033/panels/e180_400 --capture "$H17" --stop-after "$HE1"; }
lane3() { sleep 180; run jnp_c1 $MR/data/processed/p093/diag/jnp_c1/comp --soft '# [PROP-026 追加] 段の健全性' --soft-from $MR/data/processed/p102/c1/own_d_q_fix/run.json; }
lane1 > $L/psmoke_lane1.log 2>&1 & P1=$!
lane2 > $L/psmoke_lane2.log 2>&1 & P2=$!
lane3 > $L/psmoke_lane3.log 2>&1 & P3=$!
rc=0; wait $P1 || rc=1; wait $P2 || rc=1; wait $P3 || rc=1
cat $L/psmoke_lane1.log $L/psmoke_lane2.log $L/psmoke_lane3.log
echo "=== $(date '+%F %T') cmp"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102p_smoke_cmp.py
[ $rc -eq 0 ] || { echo "lane が失敗"; exit 1; }
echo "=== $(date '+%F %T') DONE"
