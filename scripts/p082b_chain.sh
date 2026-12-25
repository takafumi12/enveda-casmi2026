#!/usr/bin/env bash
# PROP-082 作り直し b (規則 experiments/evidence/p082-prereg-b/rules.json):
#   予測 (GPU 1-3) → timsTOF の対の特徴 → M82b の学習と J/内部の検証 → 再生の対の logit (M82b) → 再生 3 腕 (none/d19g/d19gb) → 採点
# 起動: nohup scripts/notify_run.sh p082b data/processed/p082b/logs/chain.log -- bash scripts/p082b_chain.sh &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
L=data/processed/p082b/logs
mkdir -p "$L"
echo "[p082b] $(date +%T) dump start"
pids=()
for s in 0 1 2; do
  [ -s "data/processed/p082b/pred/tims_$s/done.json" ] && continue
  g=$((s+1)); first=$((8+8*s))
  CUDA_VISIBLE_DEVICES=$g CASMI_MEM_GB=0 CASMI_CPU_FIRST=$first scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p082b_gl_dump.py --names tims_$s > "$L/dump_$s.log" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc = 0 ] || { echo "[p082b] FAILED (dump)"; exit 1; }
for s in 0 1 2; do test -s "data/processed/p082b/pred/tims_$s/done.json"; done
echo "[p082b] $(date +%T) feat start"
CASMI_MAX_WORKERS=16 CASMI_CPU_FIRST=8 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p082b_feat.py > "$L/feat.log" 2>&1 || { echo "[p082b] FAILED (feat)"; tail -3 "$L/feat.log"; exit 1; }
echo "[p082b] $(date +%T) model start"
CASMI_MAX_WORKERS=16 CASMI_CPU_FIRST=8 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p082b_model.py > "$L/model.log" 2>&1 || { echo "[p082b] FAILED (model)"; tail -3 "$L/model.log"; exit 1; }
test -s experiments/evidence/p082b-eval/J.json
echo "[p082b] $(date +%T) pairs start"
for p in e180_400 e180_rest1172 mb116; do
  [ -s "data/processed/p082/pairs/${p}_b.parquet" ] && continue
  CASMI_MAX_WORKERS=16 CASMI_CPU_FIRST=8 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p082_pairs.py --panel $p --model data/processed/p082b/p082b_disc.txt --tag _b > "$L/pairs_$p.log" 2>&1 || { echo "[p082b] FAILED (pairs $p)"; exit 1; }
done
echo "[p082b] $(date +%T) replay start"
pids=()
for p in e180_400 e180_rest1172 mb116; do
  [ -s "data/processed/p082/replay3/$p/p082_meta.json" ] && continue
  first=$([ "$p" = e180_400 ] && echo 8 || ([ "$p" = mb116 ] && echo 16 || echo 24))
  P082_OUT=data/processed/p082/replay3 CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 CASMI_CPU_FIRST=$first scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p082_replay.py --panel $p --arms none,d19g,d19gb > "$L/replay_$p.log" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc = 0 ] || { echo "[p082b] FAILED (replay)"; for p in e180_400 e180_rest1172 mb116; do tail -2 "$L/replay_$p.log"; done; exit 1; }
echo "[p082b] $(date +%T) score start"
P082_RP=data/processed/p082/replay3 P082_EV=experiments/evidence/p082b-eval P082_ARMS=d19g,d19gb CASMI_MAX_WORKERS=16 CASMI_CPU_FIRST=8 \
  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p082_score.py --stage arms > "$L/score.log" 2>&1 || { echo "[p082b] FAILED (score)"; tail -3 "$L/score.log"; exit 1; }
test -s experiments/evidence/p082b-eval/arms.json
echo "[p082b] DONE"
