#!/usr/bin/env bash
# PROP-107 段 0: gate 腕の GL2 の欠測の候補に add (GPU 1 枚、PROP-105 と同じ p105_gl2add.py、identity control つき) → r1 の再生 (CPU)。
set -uo pipefail
cd "$(dirname "$0")/.."
M=$(realpath data)/processed; L=$M/p107/logs; A=$M/p107/add; R=$M/p107/replay_d
G=$(scripts/gpu_pick.sh) || { echo "GPU が空かない"; exit 5; }
echo "=== $(date '+%F %T') add on GPU $G"
ad() { local n=$1 out=$2; shift 2
  [ -f $out/gl2_out.json ] && { echo "$out は済み"; return 0; }
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p105_gl2add.py --line D --panel $n --out $out "$@" > $L/add_$(basename $out).log 2>&1 || { echo "add $out が落ちた (rc $?)"; tail -5 $L/add_$(basename $out).log; exit 7; }; }
ad mb116 $A/d_mb116 --root $M/p104/t0 --need $R/mb32/need.json --need $R/pep84/need.json
for n in rest_0 rest_1 rest_2; do ad $n $A/d_$n --root $M/p105/s1/nb --comp $M/p105/s1/comp/$n --need $R/$n/need.json; done
echo "=== $(date '+%F %T') r1 の再生"
AR=base,gate0,gate3,gate5,gate8,gate999
run() { local nm=$1; shift
  [ -f $R/$nm/meta.json ] && { echo "$nm は済み"; return 0; }
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p107_replay_d.py --name $nm --arms $AR "$@" > $L/$nm.log 2>&1; }
ps=()
run mb32_r1 --panel mb116 --root $M/p104/t0 --mids pep_free --gl2add $M/p105/add/d_mb116/gl2_out.json --gl2add $A/d_mb116/gl2_out.json & ps+=($!)
run pep84_r1 --panel mb116 --root $M/p104/t0 --mids pep --gl2add $M/p105/add/d_mb116/gl2_out.json --gl2add $A/d_mb116/gl2_out.json & ps+=($!)
for n in rest_0 rest_1 rest_2; do
  run ${n}_r1 --panel $n --root $M/p105/s1/nb --base-cell10 $M/p105/s1/nb/$n/capture/cell10.pkl --comp $M/p105/s1/comp/$n \
    --gl2add $M/p105/add/d_s1_$n/gl2_out.json --gl2add $A/d_$n/gl2_out.json & ps+=($!)
done
rc=0; for p in "${ps[@]}"; do wait $p; r=$?; [ $r -eq 0 ] || rc=$r; done
grep -h "CHECK\|STOP" $L/*_r1.log | cut -c1-400
for n in d_mb116 d_rest_0 d_rest_1 d_rest_2; do python3 -c "import json; c=json.load(open('$A/$n/control.json')); print('$n', {k: v for k, v in c.items() if k not in ('control', 'pkg')})" | cut -c1-400; done
echo "p107-s0-add rc $rc"; exit $rc
