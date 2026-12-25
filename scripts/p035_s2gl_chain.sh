#!/usr/bin/env bash
# PROP-035 段 2a: 2b (s2pop-src の Web 実行) の終端を待ってから、閾値を置き直した s2gl を API の GPU で 1 本走らせて終端を待つ。
#   nohup scripts/notify_run.sh p035-s2gl-chain data/processed/p035/logs/s2gl_chain.log -- bash scripts/p035_s2gl_chain.sh &
# quota の残り < 3 h なら exit 7 (司令が Web 起動に切り替える: casmi26-p035-s2gl-src)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
until grep -qE '"chain":"p035-s2pop-web","kind":"(DONE|FAILED|GONE)"' experiments/state/attention.jsonl; do sleep 120; done
echo "2b 終端 $(date)"
left=$(.venv/bin/python - <<'PY'
import re
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest
a = KaggleApi(); a.authenticate()
with a.build_kaggle_client() as k:
    q = k.kernels.kernels_api_client.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest()).to_dict()['gpuQuota']
sec = lambda s: float(re.match(r'\d+(?:\.\d+)?', str(s)).group(0))
print(int(sec(q['totalTimeAllowed']) - sec(q['timeUsed'])))
PY
)
echo "quota left ${left}s"
[ -n "$left" ] && [ "$left" -ge 10800 ] || { echo "API の GPU quota が足りない (${left}s) → Web 起動 (casmi26-p035-s2gl-src)"; exit 7; }
scripts/kg.sh kernels push -p data/processed/kaggle_push/casmi26-p035-s2gl || { echo "push 失敗"; exit 4; }
sleep 120
P031_HEALTH_MARKS='submission\.csv [0-9]+ 行;E2_POST_STATS;GL vs local' \
  bash scripts/p031_wait_kernel.sh kanekotakafumi/casmi26-p035-s2gl experiments/evidence/p035-s2/kaggle_s2gl_v2 || { echo "s2gl v2 が通らない"; exit 5; }
echo P035_S2GL_DONE
