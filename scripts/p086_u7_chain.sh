#!/usr/bin/env bash
# PROP-086 U7 (PROP-084 採用時): p084 の土台で engine 2 の混ぜた採点 (4 panel、GPU) → 段 0 の再生 (3 panel、CPU) → 採点 (規則 rules.json + rules_u7.json)
#   nohup scripts/notify_run.sh p086-u7 data/processed/p086/logs/u7_chain.log -- bash scripts/p086_u7_chain.sh &
# 成否は evidence で決める (engine 2 = 各 panel の p086_check.json の ok・base、再生 = p086_variants.parquet、採点 = experiments/evidence/p086-u7/g0.json)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
L=data/processed/p086/logs; mkdir -p $L
W=data/processed/p086/e2p84/e2k25
fail() { echo "[p086 u7] FAILED: $1"; exit 1; }
ok84() { [ -s $W/$1/p086_check.json ] && .venv/bin/python -c "import json,sys; d=json.load(open('$W/$1/p086_check.json')); sys.exit(0 if d.get('ok') is True and d.get('base') == 'p084' else 1)"; }
echo "[p086 u7] start $(date)"
pids=""
run_e2() {   # $1 = panel 群 (同じ GPU で順に)
  G=""; for _i in $(seq 1 40); do G=$(scripts/gpu_pick.sh 2>/dev/null) && break; sleep 30; done; [ -n "$G" ] || { echo "[p086 u7] GPU が 20 分取れない"; exit 1; }
  for p in $1; do
    ok84 $p && continue
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 NUMBA_NUM_THREADS=10 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p086_e2.py --base p084 --panel $p >> $L/u7_e2_$p.log 2>&1 || exit 1
  done
}
( run_e2 "e180_400 visible" ) & pids="$pids $!"; sleep 40
( run_e2 "e180_rest1172" ) & pids="$pids $!"; sleep 40
( run_e2 "mb116" ) & pids="$pids $!"
for p in $pids; do wait $p; done
bad=""; for p in e180_400 e180_rest1172 mb116 visible; do ok84 $p || bad="$bad $p"; done
[ -z "$bad" ] || fail "engine 2 (p084) の check が無いか ok でない:$bad (logs: $L/u7_e2_*.log)"
echo "[p086 u7] engine 2 done $(date)"; for p in e180_400 e180_rest1172 mb116 visible; do echo "  $p $(tr -d '\n ' < $W/$p/p086_check.json | cut -c1-260)"; done
pids=""
for p in e180_400 e180_rest1172 mb116; do
  [ -s data/processed/p086/replay_p084/$p/p086_variants.parquet ] && continue
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p086_replay.py --base p084 --panel $p >> $L/u7_replay_$p.log 2>&1 & pids="$pids $!"
  sleep 5
done
for p in $pids; do wait $p; done
bad=""; for p in e180_400 e180_rest1172 mb116; do [ -s data/processed/p086/replay_p084/$p/p086_variants.parquet ] || bad="$bad $p"; done
[ -z "$bad" ] || fail "再生 (p084) の出力が無い:$bad (logs: $L/u7_replay_*.log)"
echo "[p086 u7] replay done $(date)"; grep -h "p086 replay\]" $L/u7_replay_*.log | cut -c1-200
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p086_score.py --base p084 >> $L/u7_score.log 2>&1
[ -s experiments/evidence/p086-u7/g0.json ] || fail "採点 (logs: $L/u7_score.log)"
grep -h "verdict" $L/u7_score.log | tail -1
echo "[p086 u7] done $(date)"
