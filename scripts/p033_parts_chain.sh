#!/usr/bin/env bash
# PROP-033 §2.4 S2-S4 を 1 本の chain で: 部品の変種 (MB116 → 実走 v180・b421 (端点) → E180-400) → 採点・端点の検算。GPU は 1 枚 (引数)。
#   nohup scripts/notify_run.sh p033-parts data/processed/p033/logs/parts_chain.log -- bash scripts/p033_parts_chain.sh <gpu> &
# 前提: S0 の同一性 gate (experiments/evidence/p033-s0/identity_gate.json) が pass。でなければ何もせず exit 2
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
GPU=${1:?gpu}
P=data/processed/p033
EV=experiments/evidence/p033-parts
mkdir -p "$EV" "$P/logs"
python3 -c "import json,sys; sys.exit(0 if json.load(open('experiments/evidence/p033-s0/identity_gate.json'))['pass'] else 2)" || { echo "S0 gate 不通過 → 止める"; exit 2; }
G="env CUDA_VISIBLE_DEVICES=$GPU CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python"
W() { echo "$P/local/$1/kroot/kaggle/working"; }
step() { echo "$(date '+%F %T') ==== $*"; }
step parts mb116;      $G scripts/p033_parts.py --comp $P/panels/mb116 --work $P/local/parts_mb116 > $P/logs/parts_mb116.log 2>&1
step real v180 mb116;  $G scripts/p033_local.py --comp $P/panels/mb116 --work $P/local/real_v180_mb116 --rerun > $P/logs/real_v180_mb116.log 2>&1
step real b421 mb116;  $G scripts/p033_local.py --nb b421 --comp $P/panels/mb116 --work $P/local/real_b421_mb116 --rerun > $P/logs/real_b421_mb116.log 2>&1
S="scripts/run_limited.sh --cores 4 .venv/bin/python"
step endpoint mb116;   $S scripts/p033_endpoint.py --panel mb116 --parts "$(W parts_mb116)" --real-v180 "$(W real_v180_mb116)" --real-b421 "$(W real_b421_mb116)" --out $EV | tee $P/logs/endpoint_mb116.log
step score mb116;      $S scripts/p033_score.py --panel mb116 --variants "$(W parts_mb116)/p033_variants.parquet" --out $EV | tee $P/logs/score_mb116.log
step parts e180_400;   $G scripts/p033_parts.py --comp $P/panels/e180_400 --work $P/local/parts_e180_400 > $P/logs/parts_e180_400.log 2>&1
step score e180_400;   $S scripts/p033_score.py --panel e180_400 --variants "$(W parts_e180_400)/p033_variants.parquet" --out $EV | tee $P/logs/score_e180_400.log
cp "$(W parts_mb116)/p033_parts_meta.json" $EV/parts_meta_mb116.json; cp "$(W parts_e180_400)/p033_parts_meta.json" $EV/parts_meta_e180_400.json
cp "$(W parts_mb116)/p033_routes.parquet" $EV/routes_mb116.parquet; cp "$(W parts_e180_400)/p033_routes.parquet" $EV/routes_e180_400.parquet
step DONE
