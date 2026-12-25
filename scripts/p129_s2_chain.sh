#!/usr/bin/env bash
# PROP-129 段 4 (D) の chain。引数の stage を順に (既定 = trees freeze run pc2)。panel の点は見ない (score は p129-rule2 を台帳に記録してから)。
#   CASMI_OWNER=PROP-129 nohup scripts/notify_run.sh p129-s2 data/processed/p129/s2/logs/s2.log -- bash scripts/p129_s2_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
ST=("$@"); [ "${#ST[@]}" -gt 0 ] || ST=(trees freeze run pc2)
for st in "${ST[@]}"; do
  echo "[p129 s2 chain] stage $st $(date '+%F %T')"
  CASMI_MAX_WORKERS=32 scripts/run_limited.sh --cores 32 .venv/bin/python scripts/p129_s2.py --stage "$st"
done
echo "[p129 s2 chain] done ${ST[*]} $(date '+%F %T')"
