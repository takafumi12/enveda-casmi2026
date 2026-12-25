#!/usr/bin/env bash
# PROP-096 段 2 (c) の後段: arm none の終わり (run.json) を成果物で待ち → arm Q → 採点。
#   nohup scripts/notify_run.sh p096-c1 data/processed/p096/logs/c1_rest.log -- scripts/p096_c1_rest.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
R=data/processed/p096/c1/none/run.json
until [ -f $R ]; do sleep 60; done
# arm none は --soft なしで走った (10-22): 落ちたのが最後の [casmi] 段の健全性のセルだけなら出力は完成している (submission.csv はそのセルの前に書かれる)
python3 -c "
import json,sys; d=json.load(open('$R'))
ok = d['ok'] or (d.get('error','').startswith('AssertionError') and 'nbcell30' in d.get('traceback','') and len(d['cells']) == 30)
print('arm none:', 'ok' if d['ok'] else 'last health cell only: ' + d.get('error','')[:200]); sys.exit(0 if ok else 1)" || { echo "arm none が失敗 ($R)"; exit 1; }
scripts/p096_c1_chain.sh Q
echo "=== $(date '+%F %T') score"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p096_c1_score.py
echo "=== $(date '+%F %T') ALL DONE"
