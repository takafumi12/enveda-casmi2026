#!/usr/bin/env bash
# PROP-107 段 0: 5 panel (MB32 は先に済ませた) × 6 腕の再生を CPU で並べて走らせる (正解は読まない)。
set -uo pipefail
cd "$(dirname "$0")/.."
M=$(realpath data)/processed; L=$M/p107/logs; mkdir -p $L
AR=base,gate0,gate3,gate5,gate8,gate999
run() { local nm=$1; shift
  [ -f $M/p107/replay_d/$nm/meta.json ] && { echo "$nm は済み"; return 0; }
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p107_replay_d.py --name $nm --arms $AR "$@" > $L/$nm.log 2>&1; }
ps=()
run pep84 --panel mb116 --root $M/p104/t0 --mids pep --gl2add $M/p105/add/d_mb116/gl2_out.json & ps+=($!)
run e180_400 --panel e180_400 --root $M/p104/t0 --gl2add $M/p105/add/d_e180_400/gl2_out.json & ps+=($!)
for n in rest_0 rest_1 rest_2; do
  run $n --panel $n --root $M/p105/s1/nb --base-cell10 $M/p105/s1/nb/$n/capture/cell10.pkl --comp $M/p105/s1/comp/$n --gl2add $M/p105/add/d_s1_$n/gl2_out.json & ps+=($!)
done
run jnp_c1 --panel jnp_c1 --root $M/p105/s1/nb --base-cell10 $M/p105/s1/nb/jnp_c1/capture/cell10.pkl --comp $M/p093/diag/jnp_c1/comp --gl2add $M/p105/add/d_s1_jnp_c1/gl2_out.json & ps+=($!)
rc=0; for p in "${ps[@]}"; do wait $p; r=$?; [ $r -eq 0 ] || rc=$r; done
grep -h "CHECK\|STOP\|Error\|assert" $L/*.log | cut -c1-400
echo "p107-s0-replay rc $rc"; exit $rc
