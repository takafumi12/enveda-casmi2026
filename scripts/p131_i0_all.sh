#!/usr/bin/env bash
# PROP-131 段 0 の I0 を 3 組で並べて走らせる (各 5 コア = 主 1 + 子 4、合計 15 ≤ 16: PROP-130 と並走のため)。どれかが落ちたら非 0 で終わる
set -u
cd "$(dirname "$0")/.." || exit 2
L=data/processed/p131/i0/logs; mkdir -p "$L"
scripts/run_limited.sh --cores 5 .venv_fwd/bin/python scripts/p131_i0.py --lanes jnp_c1 > "$L/g1.log" 2>&1 & p1=$!
scripts/run_limited.sh --cores 5 .venv_fwd/bin/python scripts/p131_i0.py --lanes e180_400 rest_0 mb32 visible_g > "$L/g2.log" 2>&1 & p2=$!
scripts/run_limited.sh --cores 5 .venv_fwd/bin/python scripts/p131_i0.py --lanes rest_1 rest_2 > "$L/g3.log" 2>&1 & p3=$!
rc=0
for p in $p1 $p2 $p3; do wait $p || rc=1; done
grep -h "\[p131\] I0" "$L"/g*.log | cut -c1-200
exit $rc
