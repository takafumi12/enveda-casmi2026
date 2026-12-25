#!/usr/bin/env bash
# PROP-147 段 4 の前半 (tag p147-s4f): 提出用の C (final_train、16 seed) を B2・B3mn・B3mc で学ぶ (scripts/p147/fit_b.py --stage final、3 本並行 × 16 スレッド)
# → θ (fit_b.py --stage final_theta: 各腕の H の OOF の q50 と、今の C + pop の θ_off = δ_R の NP_full@R の OOF + 0.15·pop0、δ_R の θ の identity つき)
# 規則は値の前に rule.json の §2.6・addenda p147-rule-lb4。各段は出力があれば飛ぶ。完了 = log の最後が "p147-s4f DONE"
#   python3 scripts/attention.py claim p147-s4f --owner PROP-147
#   CASMI_OWNER=PROP-147 nohup scripts/notify_run.sh p147-s4f data/processed/p147/logs/s4f.log -- bash scripts/p147/s4_final_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0 PYTHONPATH=$PWD/src CASMI_MAX_WORKERS=16
L=data/processed/p147/logs/s4f; mkdir -p $L
EV=experiments/evidence/p147-s4
FF=data/processed/p147/fit_b/final
grep -q '"p147-rule-lb4"' experiments/evidence/p147-rule/rule.json || { echo "$(date '+%F %T') CHAIN_FAILED: p147-rule-lb4 が無い"; exit 1; }
for st in B2 B3mn B3mc; do
  [ -s $FF/arms/${st}_full/pred.pkl ] && [ -s $EV/arms/${st}_full.json ] || echo ${st}_full
done | \
  xargs -P 3 -I{} bash -c 'scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage final --arm {} > '$L'/{}.log 2>&1 || { echo "CHAIN_FAILED final {}"; tail -n 5 '$L'/{}.log | cut -c1-600; exit 255; }; echo "$(date "+%F %T") final {} 済み"'
if [ ! -s $EV/final_theta.json ]; then
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/fit_b.py --stage final_theta > $L/theta.log 2>&1 || { tail -n 5 $L/theta.log | cut -c1-600; echo "$(date '+%F %T') CHAIN_FAILED: final_theta"; exit 1; }
fi
grep -a "θ" $L/theta.log | tail -4 | cut -c1-400
echo "$(date '+%F %T') p147-s4f DONE"
