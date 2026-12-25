#!/usr/bin/env bash
# PROP-105 段 0 の後半: GPU の空きを待つ → GL2 の add (線 D・P × E180 400・MB) → add を入れた再生 (r1) → 採点 (a* の選び)。
# 前半 (r0 の再生 = need.json) は済んでいること。notify_run.sh で起動する (tag p105-s0)。
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/processed/p105; L=$D/logs
for f in $D/replay_d/e180_400_r0/need.json $D/replay_d/mb32_r0/need.json $D/replay_p/e180_400_r0/need.json; do test -f $f; done
for i in $(seq 1 60); do [ -f $D/replay_p/mb116_r0/need.json ] && break; sleep 60; done
test -f $D/replay_p/mb116_r0/need.json
echo "=== $(date '+%F %T') GPU を待つ"
G=""
for i in $(seq 1 240); do G=$(scripts/gpu_pick.sh 2>/dev/null) && break; G=""; sleep 120; done
[ -n "$G" ] || { echo "GPU が 8 h 空かない"; exit 5; }
echo "=== $(date '+%F %T') GPU $G で add"
run_add() {  # line panel need out
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p105_gl2add.py --line $1 --panel $2 --need $3 --out $4
}
[ -f $D/add/d_e180_400/gl2_out.json ] || run_add D e180_400 $D/replay_d/e180_400_r0/need.json $D/add/d_e180_400
[ -f $D/add/d_mb116/gl2_out.json ] || run_add D mb116 $D/replay_d/mb32_r0/need.json $D/add/d_mb116
[ -f $D/add/p_e180_400/gl2_out.json ] || run_add P e180_400 $D/replay_p/e180_400_r0/need.json $D/add/p_e180_400
[ -f $D/add/p_mb116/gl2_out.json ] || run_add P mb116 $D/replay_p/mb116_r0/need.json $D/add/p_mb116
echo "=== $(date '+%F %T') r1 の再生"
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p105_replay_d.py --panel e180_400 --name e180_400_r1 --gl2add $D/add/d_e180_400/gl2_out.json > $L/d_e180_r1.log 2>&1 &
p1=$!
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p105_replay_d.py --panel mb116 --mids pep_free --name mb32_r1 --gl2add $D/add/d_mb116/gl2_out.json > $L/d_mb_r1.log 2>&1 &
p2=$!
CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p105_replay_p.py --panel e180_400 --name e180_400_r1 --gl2add $D/add/p_e180_400/gl2_out.json > $L/p_e180_r1.log 2>&1 &
p3=$!
CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p105_replay_p.py --panel mb116 --name mb116_r1 --gl2add $D/add/p_mb116/gl2_out.json > $L/p_mb_r1.log 2>&1 &
p4=$!
rc=0; for p in $p1 $p2 $p3 $p4; do wait $p || rc=$?; done
grep -h "CHECK\|STOP" $L/d_e180_r1.log $L/d_mb_r1.log $L/p_e180_r1.log $L/p_mb_r1.log | cut -c1-400
[ $rc -eq 0 ] || { echo "r1 の再生が止まった (rc $rc)"; exit $rc; }
echo "=== $(date '+%F %T') 採点 (a*)"
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p105_score.py --stage select
echo "=== $(date '+%F %T') p105-s0 DONE"
