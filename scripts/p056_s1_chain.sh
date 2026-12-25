#!/usr/bin/env bash
# PROP-056 段 1 → (通過なら) 段 2: 再生 (主 6 arm、3 panel、.venv_fwd) → noGL15 (base・P⊥) → 採点と線 (.venv) → 段 1 通過なら J-np の採点。
# nohup scripts/notify_run.sh p056-s1 data/processed/p056/logs/s1.log -- bash scripts/p056_s1_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
for p in mb116 e180_400 e180_rest1172 jsim; do
  test -s data/processed/p054/mf/${p}.parquet || { echo "mf が無い: $p"; exit 3; }
done
test -s experiments/evidence/p056-prereg/describe.json || { echo "describe.json が無い"; exit 3; }
grep -q '"id": "p056-prereg"' experiments/ledger.jsonl || { echo "p056-prereg が台帳に無い (数える前に記録する)"; exit 3; }
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p056_replay.py main mb116 e180_400 e180_rest1172
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p056_replay.py nogl mb116 e180_400 e180_rest1172
for d in replay replay_noGL15; do
  for p in mb116 e180_400 e180_rest1172; do
    test -s data/processed/p056/${d}/${p}/p054_variants.parquet || { echo "再生の出力が無い: $d $p"; exit 4; }
  done
done
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p056_score.py
test -s experiments/evidence/p056-g0/stage1.json || { echo "stage1.json が無い"; exit 5; }
if .venv/bin/python -c "import json,sys; sys.exit(0 if json.load(open('experiments/evidence/p056-g0/stage1.json'))['verdict_stage1'].startswith('pass') else 1)"; then
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p056_jscore.py
  test -s experiments/evidence/p056-g0/jsim.json || { echo "jsim.json が無い"; exit 6; }
else
  echo "段 1 不通過 → 段 2 は回さない"
fi
echo "p056 s1 chain done"
