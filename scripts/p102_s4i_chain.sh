#!/usr/bin/env bash
# PROP-102 段 4 の I6 の切り分け (submission-p102-s4-i6-rule): 写し (scripts/p102_s4i_nb.py) の 8 腕 × MB116・E180 400 の capture
#   → identity と分位点 (p102_s4i_check.py) → 再生 (p102_s4i_replay.py: sublists → cands → gpu → replay) → 採点と選び方 (p102_s4i_score.py)
#   python3 scripts/attention.py claim p102-s4i --owner PROP-102
#   CASMI_OWNER=PROP-102 nohup scripts/notify_run.sh p102-s4i data/processed/p102/logs/s4i_chain.log -- scripts/p102_s4i_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p102/logs; mkdir -p $L
MR=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
NBD=$MR/data/processed/p102/s4i/nb
RUN=$MR/data/processed/p102/s4i/run
H17='# all molecules -> base lists'
HE1='# [PROP-102p 追加] engine 1'
pick() { for k in $(seq 1 180); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {  # arm panel comp
  local arm=$1 panel=$2 comp=$3 w=$RUN/$1/$2
  if [ -f $w/run.json ] && python3 -c "import json,sys;sys.exit(0 if json.load(open('$w/run.json'))['ok'] else 1)"; then echo "skip $arm $panel"; return 0; fi
  rm -rf $w; mkdir -p $w
  G=$(pick); echo "=== $(date '+%F %T') $arm $panel (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p102s_nbrun.py --nb $NBD/$arm.ipynb --comp $comp \
    --work $w --input casmi26-p096-q=$MR/data/processed/kaggle_assets/casmi26-p096-q --capture "$H17" --stop-after "$HE1" > $L/s4i_${arm}_${panel}.log 2>&1 || true
  python3 -c "import json,sys;d=json.load(open('$w/run.json'));print('$arm $panel ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)));sys.exit(0 if d['ok'] else 1)"
}
lane() {  # arms...
  local rc=0
  for a in "$@"; do
    run $a mb116 $MR/data/processed/p033/panels/mb116 || rc=1
    run $a e180_400 $MR/data/processed/p033/panels/e180_400 || rc=1
  done
  return $rc
}
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p102_s4i_nb.py
lane sub revQ revQD > $L/s4i_lane1.log 2>&1 & P1=$!
sleep 60; lane revQDF revD revQF > $L/s4i_lane2.log 2>&1 & P2=$!
sleep 60; lane revF revDF > $L/s4i_lane3.log 2>&1 & P3=$!
rc=0; wait $P1 || rc=1; wait $P2 || rc=1; wait $P3 || rc=1
cat $L/s4i_lane1.log $L/s4i_lane2.log $L/s4i_lane3.log
[ $rc -eq 0 ] || { echo "写しの lane が失敗"; exit 1; }
echo "=== $(date '+%F %T') check"
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p102_s4i_check.py > $L/s4i_check.log 2>&1 || { tail -n 30 $L/s4i_check.log; exit 1; }
grep '^\[p102 s4i check\]' $L/s4i_check.log | cut -c1-600
echo "=== $(date '+%F %T') sublists"
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_s4i_replay.py --stage sublists > $L/s4i_sublists.log 2>&1 || { tail -n 30 $L/s4i_sublists.log; exit 1; }
grep '^\[p102 s4i' $L/s4i_sublists.log
echo "=== $(date '+%F %T') cands"
CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s4i_replay.py --stage cands > $L/s4i_cands.log 2>&1 || { tail -n 30 $L/s4i_cands.log; exit 1; }
grep '^\[p102 s3 cands\]' $L/s4i_cands.log | cut -c1-700
G=$(pick); echo "=== $(date '+%F %T') gpu (GPU $G)"
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s4i_replay.py --stage gpu > $L/s4i_gpu.log 2>&1 || { tail -n 30 $L/s4i_gpu.log; exit 1; }
for p in e180_400 mb116; do
  echo "=== $(date '+%F %T') replay $p"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s4i_replay.py --stage replay --panel $p > $L/s4i_replay_$p.log 2>&1 || { tail -n 30 $L/s4i_replay_$p.log; exit 1; }
  grep '^\[p102 s3 replay\]' $L/s4i_replay_$p.log | cut -c1-300
done
echo "=== $(date '+%F %T') score"
CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_s4i_score.py > $L/s4i_score.log 2>&1 || { tail -n 30 $L/s4i_score.log; exit 1; }
grep '^\[p102 s4i\]\|^   ' $L/s4i_score.log | cut -c1-500
echo "=== $(date '+%F %T') DONE"
