#!/usr/bin/env bash
# PROP-147 追加の analyze (addenda p147-rule-bshape 2 版、tag p147-bme-final): B3me 守りなしの提出の C (final_train、16 seed) を学ぶ
# (scripts/p147/fit_b.py --stage final --arm B3me_full、B2_full・B3mn_full・B3mc_full と同じ作り)。完了 = log の最後が "p147-bme-final DONE"
#   python3 scripts/attention.py claim p147-bme-final --owner PROP-147
#   CASMI_OWNER=PROP-147 nohup scripts/notify_run.sh p147-bme-final data/processed/p147/logs/bme_final.log -- bash scripts/p147/bshape_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0 PYTHONPATH=$PWD/src CASMI_MAX_WORKERS=16
L=data/processed/p147/logs/s4f; mkdir -p $L
EV=experiments/evidence/p147-s4
FF=data/processed/p147/fit_b/final
grep -q '"p147-rule-bshape"' experiments/evidence/p147-rule/rule.json || { echo "$(date '+%F %T') CHAIN_FAILED: p147-rule-bshape が無い"; exit 1; }
if [ ! -s $FF/arms/B3me_full/pred.pkl ] || [ ! -s $EV/arms/B3me_full.json ]; then
  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage final --arm B3me_full > $L/B3me_full.log 2>&1 || { tail -n 5 $L/B3me_full.log | cut -c1-600; echo "$(date '+%F %T') CHAIN_FAILED: final B3me_full"; exit 1; }
fi
tail -n 2 $L/B3me_full.log | cut -c1-400
echo "$(date '+%F %T') p147-bme-final DONE"
