#!/usr/bin/env bash
# PROP-086 段 1 ①③: 提出 NB の engine 2 (2 回採点) を手元で e180_400・mb116 (保存物と一致) と visible (計器の手元の側) に回す
#   nohup scripts/notify_run.sh p086-s1 data/processed/p086/logs/s1_chain.log -- bash scripts/p086_s1_chain.sh &
# 成否は evidence (各 panel の p086_check.json) で決める: ok が明示的に True で、今の scripts/p086_e2.py の commit で作った check がある panel は回さない (やり直しで成功が FAILED に見えない)、
# 最後に全 panel の check を読み、無い・ok でない panel があれば FAILED (ログの grep で成功を判定しない)。ログは追記 (失敗の痕跡を消さない)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
L=data/processed/p086/logs; mkdir -p $L
W=data/processed/p086/e2/e2k25
fail() { echo "[p086 s1] FAILED: $1"; exit 1; }
have() { [ -s $W/$1/p086_check.json ] && .venv/bin/python -c "import json,subprocess,sys; d=json.load(open('$W/$1/p086_check.json')); h=subprocess.run(['git','log','-1','--format=%H','--','scripts/p086_e2.py'],capture_output=True,text=True).stdout.strip(); sys.exit(0 if d.get('ok') is True and d.get('code_commit') == h else 1)"; }
echo "[p086 s1] start $(date)"
pids=""
if ! have e180_400 || ! have visible; then
  ( G=$(scripts/gpu_pick.sh) || exit 1
    if ! have e180_400; then CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p086_e2.py --panel e180_400 >> $L/s1_e180_400.log 2>&1 || exit 1; fi
    if ! have visible; then CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p086_e2.py --panel visible >> $L/s1_visible.log 2>&1 || exit 1; fi
  ) & pids="$pids $!"
  sleep 30
fi
if ! have mb116; then
  ( G=$(scripts/gpu_pick.sh) || exit 1
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p086_e2.py --panel mb116 >> $L/s1_mb116.log 2>&1 ) & pids="$pids $!"
fi
for p in $pids; do wait $p; done
bad=""
for p in e180_400 mb116 visible; do
  if have $p; then echo "[p086 s1] $p $(cut -c1-300 $W/$p/p086_check.json | tr -d '\n' | cut -c1-300)"; else bad="$bad $p"; fi
done
[ -z "$bad" ] || fail "check が無いか ok でない panel:$bad (logs: $L/s1_*.log)"
echo "[p086 s1] done $(date)"
