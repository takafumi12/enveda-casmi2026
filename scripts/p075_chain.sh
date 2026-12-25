#!/usr/bin/env bash
# PROP-075: 予測スペクトルの保存 (p075_gl_dump.py --sets J、別に起動済み) の完了を成果物で待ってから、診断の表 → 読みを回す。
#   nohup scripts/notify_run.sh p075-diag data/processed/p075/logs/chain.log -- bash scripts/p075_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
for i in $(seq 1 360); do      # 最長 3 h
  if .venv/bin/python -c "import json,sys; d=json.load(open('experiments/evidence/p075-diag/dump_check.json')); sys.exit(0 if 'J' in d else 1)" 2>/dev/null; then
    break
  fi
  if ! pgrep -f "p075_gl_dump.py --sets J" >/dev/null; then
    .venv/bin/python -c "import json,sys; d=json.load(open('experiments/evidence/p075-diag/dump_check.json')); sys.exit(0 if 'J' in d else 1)" || { echo "dump が J を書かずに終わった"; exit 1; }
  fi
  sleep 30
done
.venv/bin/python -c "import json,sys; d=json.load(open('experiments/evidence/p075-diag/dump_check.json')); sys.exit(0 if 'J' in d else 1)" || { echo "dump の J が待ちの上限までに来なかった"; exit 1; }
echo "[chain] dump OK $(date)"
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p075_diag.py
echo "[chain] diag OK $(date)"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p075_read.py
echo "[chain] read OK $(date)"
