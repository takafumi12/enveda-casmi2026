#!/usr/bin/env bash
# PROP-026 段 2 手順 1: 固めた 2 Dataset を private で create (司令承認 2026-10-06)。既にあれば skip。
# zip の一時ファイルは subdir ごとに作って消える (最大は v4b の ~2.5 GB)。pctier は平置きで zip を作らない。
set -euo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
for ds in casmi26-p026-pctier casmi26-p026-b420-assets; do
  if scripts/kg.sh datasets status kanekotakafumi/$ds 2>/dev/null | grep -qi ready; then
    echo "skip $ds (ready)"; continue
  fi
  echo "create $ds  $(date)  disk: $(df -h / | tail -1 | awk '{print $4}')"
  scripts/kg.sh datasets create -p data/processed/kaggle_assets/$ds --dir-mode zip
  echo "created $ds  $(date)  disk: $(df -h / | tail -1 | awk '{print $4}')"
done
echo PUSH_DATASETS_DONE
