#!/usr/bin/env bash
# PROP-102 段 4 の戻した版 (submission-p102-s4-i6-rule): 提出物そのもの (casmi26-p102s-src の NB、p102s_make_nb.py --revert <R> で作り直した物) の
#   offline smoke = p102s_smoke_chain.sh と同じ lane (visible → fault → mb116 capture / e180_400 capture / jnp_c1 全セル)。
#   MB116・E180 の再生は回さない: capture が写しの同じ腕 (s4i/run/rev<R>) と全分子一致を p102_s4r_score.py が assert し、replay_s4i のその腕の値を使う
#   照合 p102s_smoke_cmp.py (P102S_EV=experiments/evidence/p102-s4r) → 採点 p102_s4r_score.py
#   python3 scripts/attention.py claim p102-s4r --owner PROP-102
#   CASMI_OWNER=PROP-102 P102S_REV=<R> nohup scripts/notify_run.sh p102-s4r data/processed/p102/logs/s4r_chain.log -- scripts/p102s_smoke_chain_r.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
: "${P102S_REV:?P102S_REV (戻した部品、例 Q) が要る}"
L=data/processed/p102/logs; mkdir -p $L
MR=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
NB=$MR/data/processed/kaggle_push/casmi26-p102s-src/casmi26-p102s.ipynb
python3 -c "import json,sys;d=json.load(open('$MR/data/processed/kaggle_push/casmi26-p102s-src/nb_build.json'));sys.exit(0 if ''.join(d['revert'])=='$P102S_REV' else 1)" \
  || { echo "提出 NB の revert が P102S_REV と違う"; exit 1; }
SM=$MR/data/processed/p102/psmoke_s4r; mkdir -p $SM; export P102S_SM=$SM
H17='# all molecules -> base lists'
HE1='# [PROP-102p 追加] engine 1 (Q + own_d) の健全性'
HL='# [PROP-102p 追加] LOADED の検査'
pick() { for k in $(seq 1 180); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {  # name comp [extra args...]
  local name=$1 comp=$2; shift 2
  [ -f $SM/$name/run.json ] && { echo "skip $name"; return 0; }
  G=$(pick); echo "=== $(date '+%F %T') $name (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p102s_nbrun.py --nb ${NBX:-$NB} --comp $comp \
    --work $SM/$name "$@" > $L/psmoke_s4r_$name.log 2>&1 || true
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
lane3() { sleep 180; run jnp_c1 $MR/data/processed/p093/diag/jnp_c1/comp --soft '# [PROP-026 追加] 段の健全性' --soft-from $MR/data/processed/p102/c1/own3d_fix_q/run.json; }
lane1 > $L/psmoke_s4r_lane1.log 2>&1 & P1=$!
lane2 > $L/psmoke_s4r_lane2.log 2>&1 & P2=$!
lane3 > $L/psmoke_s4r_lane3.log 2>&1 & P3=$!
rc=0; wait $P1 || rc=1; wait $P2 || rc=1; wait $P3 || rc=1
cat $L/psmoke_s4r_lane1.log $L/psmoke_s4r_lane2.log $L/psmoke_s4r_lane3.log
echo "=== $(date '+%F %T') cmp"
P102S_EV=experiments/evidence/p102-s4r scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102s_smoke_cmp.py || rc=1
[ $rc -eq 0 ] || { echo "lane が失敗"; exit 1; }
echo "=== $(date '+%F %T') score"
CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_s4r_score.py > $L/s4r_score.log 2>&1 || { tail -n 30 $L/s4r_score.log; exit 1; }
grep '^\[p102 s4r\]' $L/s4r_score.log | cut -c1-900
echo "=== $(date '+%F %T') DONE"
