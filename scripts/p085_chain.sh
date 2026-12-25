#!/usr/bin/env bash
# PROP-085 gate 0 の全段 (規則 experiments/evidence/p085-prereg/rules.json):
#   段 1 の engine 2 (identity の arm id = e180_400、e2k25 × 3 panel、GPU を起動時に取る) と 段 0 の神託の再生 (CPU) を並走
#   → 採点 oracle → stage1 (止め線で閉じるならここで終わる) → cands → gpu → replay (3 panel 並走) → stage2
#   nohup scripts/notify_run.sh p085-g0 data/processed/p085/logs/chain.log -- bash scripts/p085_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
L=data/processed/p085/logs; mkdir -p $L
fail() { echo "[p085] FAILED: $1"; [ -n "${2:-}" ] && tail -5 "$2"; exit 1; }
echo "[p085] start $(date)"
pids=""
( G=$(scripts/gpu_pick.sh) || exit 1
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 NUMBA_NUM_THREADS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p085_e2.py --arm id --panel e180_400 > $L/e2_id_e180_400.log 2>&1 || exit 1
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 NUMBA_NUM_THREADS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p085_e2.py --arm e2k25 --panel e180_400 > $L/e2_e2k25_e180_400.log 2>&1 ) & pids="$pids $!"
for p in e180_rest1172 mb116; do
  ( sleep 20; G=$(scripts/gpu_pick.sh) || exit 1
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 NUMBA_NUM_THREADS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p085_e2.py --arm e2k25 --panel $p > $L/e2_e2k25_$p.log 2>&1 ) & pids="$pids $!"
done
( for p in e180_400 e180_rest1172 mb116; do
    [ -s data/processed/p085/oracle/$p/p085_variants.parquet ] && continue
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p085_replay.py --stage oracle --panel $p > $L/oracle_$p.log 2>&1 || exit 1
  done ) & pids="$pids $!"
rc=0; for p in $pids; do wait $p || rc=1; done
[ $rc = 0 ] || fail "engine 2 / oracle (logs: $L/e2_*.log, $L/oracle_*.log)"
echo "[p085] engine 2 + oracle done $(date)"; grep -h '"arm"' $L/e2_*.log | cut -c1-300; grep -h "ALL DONE\|diff_vs_p076" $L/oracle_*.log
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p085_score.py --stage oracle > $L/score_oracle.log 2>&1 || fail "score oracle" $L/score_oracle.log
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p085_score.py --stage stage1 > $L/score_stage1.log 2>&1 || fail "score stage1" $L/score_stage1.log
close=$(.venv/bin/python -c "import json; print(json.load(open('experiments/evidence/p085-g0/stage1.json'))['close'])")
echo "[p085] stage1 close=$close $(date)"
if [ "$close" = "True" ]; then echo "[p085] CLOSED at stage 1 (段 2 は回さない)"; exit 0; fi
CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p085_replay.py --stage cands > $L/cands.log 2>&1 || fail cands $L/cands.log
grep -h "p085 cands" $L/cands.log | cut -c1-300
pids=""
for p in e180_rest1172 e180_400 mb116; do
  ( G=$(scripts/gpu_pick.sh) || exit 1
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python scripts/p085_replay.py --stage gpu --panel $p > $L/gpu_$p.log 2>&1 ) & pids="$pids $!"
  sleep 15
done
rc=0; for p in $pids; do wait $p || rc=1; done
[ $rc = 0 ] || fail "gpu (logs: $L/gpu_*.log)"
echo "[p085] gpu done $(date)"; grep -h "p085 gpu" $L/gpu_*.log
pids=""
for p in e180_rest1172 e180_400 mb116; do
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p085_replay.py --stage replay --panel $p > $L/replay_$p.log 2>&1 & pids="$pids $!"
done
rc=0; for p in $pids; do wait $p || rc=1; done
[ $rc = 0 ] || fail "replay (logs: $L/replay_*.log)"
echo "[p085] replay done $(date)"; grep -h "ALL DONE\|diff_vs_p076" $L/replay_*.log
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p085_score.py --stage stage2 > $L/score_stage2.log 2>&1 || fail "score stage2" $L/score_stage2.log
echo "[p085] stage2 done $(date)"
