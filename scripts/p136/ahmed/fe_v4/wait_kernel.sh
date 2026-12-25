#!/usr/bin/env bash
# wait for a kernel to finish, download outputs, print the key log lines. usage: wait_kernel.sh <kernel> <outdir>
cd /c/Users/omen/Desktop/envedaCasmi
K=$1; O=$2
for i in $(seq 1 150); do s=$(python -m kaggle kernels status $K 2>&1 | tail -1); case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) break;; esac; sleep 60; done
echo "$s"; mkdir -p $O; python -m kaggle kernels output $K -p $O --file-pattern "submission.csv|run_manifest.json|.*\.log" -o > /dev/null 2>&1
cat $O/run_manifest.json 2>/dev/null
PYTHONIOENCODING=utf-8 python - "$O" <<'PY'
import json, re, sys, glob
f = glob.glob(sys.argv[1] + '/*.log')
if f:
    raw = open(f[0], encoding='utf-8').read()
    try: txt = ''.join(e.get('data', '') for e in json.loads(raw))
    except Exception: txt = raw
    for l in txt.split('\n'):
        if re.search(r'files match|pubchem lists|engine bank|self-test|engine ready|400/400|errors|ICE (input|meta|rerank|FAILED)|merge stats|done \(|ERROR|FAILED|Traceback|Error', l): print(l[:300])
PY
