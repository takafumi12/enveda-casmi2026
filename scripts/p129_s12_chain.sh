#!/usr/bin/env bash
# PROP-129 段 1〜2 の chain。引数の stage を順に (既定 = trees freeze)。
#   段 1: CASMI_OWNER=PROP-129 nohup scripts/notify_run.sh p129-rule data/processed/p129/logs/rule.log -- bash scripts/p129_s12_chain.sh trees freeze &
#         (trees = H だけ、freeze = p129-rule を panel を見る前に) → 司令の台帳に p129-rule を記録してから
#   段 2: CASMI_OWNER=PROP-129 nohup scripts/notify_run.sh p129-s1 data/processed/p129/logs/s1.log -- bash scripts/p129_s12_chain.sh run score &
set -euo pipefail
cd "$(dirname "$0")/.."
ST=("$@"); [ "${#ST[@]}" -gt 0 ] || ST=(trees freeze)
for st in "${ST[@]}"; do
  echo "[p129 chain] stage $st $(date '+%F %T')"
  CASMI_MAX_WORKERS=32 scripts/run_limited.sh --cores 32 .venv/bin/python scripts/p129_fit.py --stage "$st"
done
echo "[p129 chain] done ${ST[*]} $(date '+%F %T')"
