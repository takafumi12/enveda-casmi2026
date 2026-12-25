#!/usr/bin/env bash
# PROP-035 段 2a: 2b (s2pop-src の Web 実行) の終端を待ってから、閾値を置き直した s2gl を API の GPU で 1 本走らせて終端を待つ。
#   nohup scripts/notify_run.sh p035-s2gl-chain2 data/processed/p035/logs/s2gl_chain2.log -- bash scripts/p035_s2gl_chain2.sh &
# quota の残り < 3 h なら exit 7 (司令が Web 起動に切り替える: casmi26-p035-s2gl-src)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
until grep -qE '"chain":"p035-s2pop-web","kind":"(DONE|FAILED|GONE)"' experiments/state/attention.jsonl; do sleep 120; done
echo "2b 終端 $(date)"
# PROP-042 の Web 実行 (casmi26-p042-src v2、~25 分) と GPU を重ねない (司令 2026-10-11)。2b の終端から 60 分以内に v2 が現れなければ待たない
kver() { .venv/bin/python - "$1" <<'PY'
import sys
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
a = KaggleApi(); a.authenticate()
with a.build_kaggle_client() as k:
    r = ApiGetKernelRequest(); r.user_name = "kanekotakafumi"; r.kernel_slug = sys.argv[1]
    print(k.kernels.kernels_api_client.get_kernel(r).metadata.current_version_number)
PY
}
t2=$(date +%s); seen=0
while [ $(( $(date +%s) - t2 )) -lt 3600 ]; do
  v=$(kver casmi26-p042-src 2>/dev/null); st=$(scripts/kg.sh kernels status kanekotakafumi/casmi26-p042-src 2>&1 | tail -1)
  echo "$(date +%H:%M:%S) p042-src v=${v:-?} $st"
  if [ "${v:-0}" -ge 2 ]; then seen=1; break; fi
  sleep 120
done
if [ "$seen" = 1 ]; then
  until scripts/kg.sh kernels status kanekotakafumi/casmi26-p042-src 2>&1 | tail -1 | grep -qE "COMPLETE|ERROR|CANCEL"; do sleep 120; done
  echo "p042-src v2 終端 $(date)"
else
  echo "p042-src の v2 が 60 分で現れない → 待たずに 2a へ $(date)"
fi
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
