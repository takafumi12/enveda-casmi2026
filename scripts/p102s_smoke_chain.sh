#!/usr/bin/env bash
# PROP-102 段 4 (submission-p102-s4-rule): 提出物そのもの (casmi26-p102s-src の NB) の offline smoke + I6 の採点 (p102p_smoke_chain.sh の写しに lane を足した)。
#   lane 1: visible (全セル) → fault (cell 15 で ranker_v4b を読ませ LOADED の検査で止まるか) → mb116 (cell 17 を capture、E1 で止める)
#   lane 2: e180_400 (cell 17 を capture) / lane 3: jnp_c1 (全セル) / lane 4: 測る版 own3d_nodv_q の jnp_c1 (casmi26-p102q の NB に capture を inject)
#   lane 1・2 の後: 再生 (sublists → cands → gpu → replay、scripts/p102_s4_replay.py) → 全部の後: 照合 scripts/p102s_smoke_cmp.py・採点 scripts/p102_s4_score.py
#   python3 scripts/attention.py claim p102-s4 --owner PROP-102
#   CASMI_OWNER=PROP-102 nohup scripts/notify_run.sh p102-s4 data/processed/p102/logs/s4_chain.log -- scripts/p102s_smoke_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p102/logs; mkdir -p $L
MR=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
NB=$MR/data/processed/kaggle_push/casmi26-p102s-src/casmi26-p102s.ipynb
SM=${P102S_SM:-$MR/data/processed/p102/psmoke_s4}; mkdir -p $SM; export P102S_SM=$SM
H17='# all molecules -> base lists'
HE1='# [PROP-102p 追加] engine 1 (Q + own_d) の健全性'
HL='# [PROP-102p 追加] LOADED の検査'
pick() { for k in $(seq 1 180); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {  # name comp [extra args...]
  local name=$1 comp=$2; shift 2
  [ -f $SM/$name/run.json ] && { echo "skip $name"; return 0; }
  G=$(pick); echo "=== $(date '+%F %T') $name (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p102s_nbrun.py --nb ${NBX:-$NB} --comp $comp \
    --work $SM/$name "$@" > $L/psmoke_s4_$name.log 2>&1 || true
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
lane4() {
  # [v2] 測る版の NB (casmi26-p102q) は提出 NB の直しと無関係 → 済んでいれば (ok・soft fail が期待どおり) 回し直さない
  if python3 -c "import json,sys;d=json.load(open('data/processed/p102/c1/own3d_nodv_q/run.json'));sys.exit(0 if d['ok'] and all(x.get('matched_expected') for x in d.get('soft_fail') or []) else 1)" 2>/dev/null; then
    echo "skip c1 own3d_nodv_q (済み)"; return 0; fi
  sleep 270; G=$(pick); echo "=== $(date '+%F %T') c1 own3d_nodv_q (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb data/processed/p102/nb/casmi26-p102q/casmi26-p102q.ipynb --comp data/processed/p093/diag/jnp_c1/comp --work data/processed/p102/c1/own3d_nodv_q \
    --input casmi26-p096-q=data/processed/kaggle_assets/casmi26-p096-q --inject "$H17=data/processed/p102/c1/own3d_nodv_capture.pkl" \
    --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p100/c1/own_d/run.json > $L/s4_c1_own3d_nodv_q.log 2>&1 || { tail -n 30 $L/s4_c1_own3d_nodv_q.log; return 1; }
  grep -h "HEALTH_OK\|HEALTH_FAIL" data/processed/p102/c1/own3d_nodv_q/run.log | cut -c1-200
  echo "=== $(date '+%F %T') c1 own3d_nodv_q DONE"
}
replay() {
  echo "=== $(date '+%F %T') sublists"
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_s4_replay.py --stage sublists > $L/s4_sublists.log 2>&1 || { tail -n 30 $L/s4_sublists.log; return 1; }
  grep '^\[p102 s4' $L/s4_sublists.log
  echo "=== $(date '+%F %T') cands"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s4_replay.py --stage cands > $L/s4_cands.log 2>&1 || { tail -n 30 $L/s4_cands.log; return 1; }
  grep '^\[p102 s3 cands\]' $L/s4_cands.log | cut -c1-500
  G=$(pick); echo "=== $(date '+%F %T') gpu (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s4_replay.py --stage gpu > $L/s4_gpu.log 2>&1 || { tail -n 30 $L/s4_gpu.log; return 1; }
  for p in e180_400 mb116; do
    echo "=== $(date '+%F %T') replay $p"
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s4_replay.py --stage replay --panel $p > $L/s4_replay_$p.log 2>&1 || { tail -n 30 $L/s4_replay_$p.log; return 1; }
    grep '^\[p102 s3 replay\]' $L/s4_replay_$p.log | cut -c1-300
  done
}
lane1 > $L/psmoke_s4_lane1.log 2>&1 & P1=$!
lane2 > $L/psmoke_s4_lane2.log 2>&1 & P2=$!
lane3 > $L/psmoke_s4_lane3.log 2>&1 & P3=$!
lane4 > $L/s4_lane4.log 2>&1 & P4=$!
rc=0; wait $P1 || rc=1; wait $P2 || rc=1
cat $L/psmoke_s4_lane1.log $L/psmoke_s4_lane2.log
test -f $SM/mb116/run.json && test -f $SM/e180_400/run.json || { echo "capture が無い"; rc=1; }
if [ $rc -eq 0 ]; then replay > $L/s4_lane_replay.log 2>&1 || { echo "replay FAILED"; rc=1; }; cat $L/s4_lane_replay.log; fi
wait $P3 || rc=1; wait $P4 || rc=1
cat $L/psmoke_s4_lane3.log $L/s4_lane4.log
echo "=== $(date '+%F %T') cmp"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102s_smoke_cmp.py || rc=1
[ $rc -eq 0 ] || { echo "lane が失敗"; exit 1; }
echo "=== $(date '+%F %T') score"
CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_s4_score.py > $L/s4_score.log 2>&1 || { tail -n 30 $L/s4_score.log; exit 1; }
grep '^\[p102 s4\]\|^dv_loss\|^i6' $L/s4_score.log | cut -c1-500
echo "=== $(date '+%F %T') DONE"
