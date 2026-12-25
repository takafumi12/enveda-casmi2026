#!/usr/bin/env bash
# PROP-103 段 1 O1O2 の残りの再起動 (10-25)。1 回目の p103-s1-o12rest は lane replay が「合意の表の chain が終わったのに
# 4 本そろわない」で落ちた (e2ag が p084_parts.patch_engine の二重 patch で e180_400 を作れなかった)。lane c1 は走行中なので、
# 1 回目の chain (OLD_PID) の終了を待ってから scripts/p103_s1_o12_rest.sh を回し直す (c1・GL/ICE の GPU 段は成果物があれば飛ばす)。
# 合意の表の 4 本は E2AG_PID (作り直しの chain) を待つ。偽の結果を出さないため、4 本がそろわなければ rest.sh が落ちる。
#   python3 scripts/attention.py claim p103-s1-o12rest2 --owner PROP-103
#   OLD_PID=<pid> E2AG_PID=<pid> CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s1-o12rest2 data/processed/p103/logs/o12_rest2.log -- scripts/p103_s1_o12_rest2.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OLD_PID:?}" "${E2AG_PID:?}"
echo "=== $(date '+%F %T') 1 回目の o12rest (pid $OLD_PID) の終了を待つ"
while kill -0 "$OLD_PID" 2>/dev/null; do sleep 60; done
echo "=== $(date '+%F %T') 1 回目が終わった → rest.sh を再起動 (E2AG_PID=$E2AG_PID)"
E2AG_PID=$E2AG_PID scripts/p103_s1_o12_rest.sh
