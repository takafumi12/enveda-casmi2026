#!/usr/bin/env bash
# PROP-035: 既に走っている pid の終了を待ち、成果物の条件で成否を返す (notify_run.sh の下で使い、終端を attention に書かせる)。
#   nohup scripts/notify_run.sh <tag> <log> -- bash scripts/p035_wait.sh <pid> '<成功条件の shell 式>' &
# 成功条件は pid が消えた後に 1 回だけ評価する (成果物の存在・ログの文字列で判定。pgrep -f は使わない)
pid=$1; cond=$2
while kill -0 "$pid" 2>/dev/null; do sleep 20; done
if eval "$cond"; then echo "OK: $cond"; exit 0; else echo "NG: $cond"; exit 1; fi
