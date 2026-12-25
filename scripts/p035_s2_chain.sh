#!/usr/bin/env bash
# PROP-035 段 2: 前提がそろったら s2gl → s2pop を API の GPU (T4) で 1 本ずつ走らせ、終端を待つ。
#   nohup scripts/notify_run.sh p035-s2-chain data/processed/p035/logs/s2_chain.log -- bash scripts/p035_s2_chain.sh &
# 前提: (1) Dataset casmi26-p035s3-assets・casmi26-p035-fwd が ready (2) 手元 smoke p035-smoke-c4b が DONE (popularity 高速化後)
#       (3) PROP-039 の casmi26-p039-c1d-src が RUNNING でない (GPU 実行を重ねない) (4) API の GPU quota の残り ≥ 3.5 h
# 1 本ごとに quota を見直し、足りなければ exit 7 (司令が Web 起動に切り替える)。完了の印は P031_HEALTH_MARKS で NB ごとに。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
t0=$(date +%s)
quota_left() {
  .venv/bin/python - <<'EOF'
import re
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest
a = KaggleApi(); a.authenticate()
with a.build_kaggle_client() as k:
    q = k.kernels.kernels_api_client.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest()).to_dict()['gpuQuota']
sec = lambda s: float(re.match(r'\d+(?:\.\d+)?', str(s)).group(0))
print(int(sec(q['totalTimeAllowed']) - sec(q['timeUsed'])))
EOF
}
ready() { scripts/kg.sh datasets status "$1" 2>/dev/null | grep -q ready; }
until ready kanekotakafumi/casmi26-p035s3-assets && ready kanekotakafumi/casmi26-p035-fwd2; do
  [ $(( $(date +%s) - t0 )) -gt 21600 ] && { echo "Dataset が 6 h で ready にならない"; exit 2; }
  sleep 300
done
echo "Dataset ready $(date)"
until grep -qE '"chain":"p035-smoke-c4b","kind":"(DONE|FAILED|GONE)"' experiments/state/attention.jsonl; do sleep 120; done
grep -qE '"chain":"p035-smoke-c4b","kind":"DONE"' experiments/state/attention.jsonl || { echo "手元 smoke c4b が DONE でない"; exit 3; }
echo "smoke c4b DONE $(date)"
for v in gl pop; do
  while scripts/kg.sh kernels status kanekotakafumi/casmi26-p039-c1d-src 2>&1 | grep -q RUNNING; do sleep 600; done
  left=$(quota_left); echo "quota left ${left}s $(date)"
  [ -n "$left" ] && [ "$left" -ge 12600 ] || { echo "API の GPU quota が足りない (${left}s) → Web 起動に切り替え ($v から)"; exit 7; }
  scripts/kg.sh kernels push -p data/processed/kaggle_push/casmi26-p035-s2$v || { echo "push 失敗 $v"; exit 4; }
  sleep 120
  P031_HEALTH_MARKS='submission\.csv [0-9]+ 行;E2_POST_STATS;E2 vs p026' \
    bash scripts/p031_wait_kernel.sh kanekotakafumi/casmi26-p035-s2$v experiments/evidence/p035-s2/kaggle_s2$v || { echo "s2$v が通らない"; exit 5; }
  echo "s2$v COMPLETE $(date)"
done
echo P035_S2_CHAIN_DONE
