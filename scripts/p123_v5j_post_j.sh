#!/usr/bin/env bash
# PROP-123 段 0c: J lane (j_c1np → j_c1x) の後段。各 lane の NB の run と capture (p123_v5j_chain.sh・p123_v5jx_chain.sh) が使える形になるのを
# 待って (run.json の中身で判定、使えない run.json が出たら止める、各 5 h まで) p123_v5j_post.sh <ln> を流す。
# usage: CASMI_OWNER=PROP-123 P123_E1JX_ROWS=<dir> nohup scripts/notify_run.sh p123-v5jj data/processed/p123/logs/v5jj.log -- bash scripts/p123_v5j_post_j.sh
set -uo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p123/v5j
st() { python3 - "$1" "$2" <<'PY'
import json, os, sys
w, kind = sys.argv[1], sys.argv[2]
p = os.path.join(w, 'run.json')
if not os.path.exists(p):
    print('wait'); sys.exit()
r = json.load(open(p))
if kind == 'cap':
    ok = r['ok'] and os.path.exists(os.path.join(w, 'kroot/kaggle/working/p111_feats.pkl'))
else:
    ok = {31, 32} <= {c['i'] for c in r['cells']} and os.path.exists(os.path.join(w, 'kroot/kaggle/working/submission.csv'))
print('ok' if ok else 'bad')
PY
}
for ln in j_c1np j_c1x; do
  for t in $(seq 1 300); do
    a=$(st $D/runs/$ln run); b=$(st $D/cap/$ln cap)
    [ $a = bad ] && { echo "CHAIN_FAILED NB の run が使えない: $ln"; exit 1; }
    [ $b = bad ] && { echo "CHAIN_FAILED capture が使えない: $ln"; exit 1; }
    [ $a = ok ] && [ $b = ok ] && break
    sleep 60
  done
  [ $a = ok ] && [ $b = ok ] || { echo "CHAIN_FAILED $ln の NB と capture が 5 h で揃わない"; exit 1; }
  echo "=== $(date '+%F %T') $ln の NB と capture が揃った"
  bash scripts/p123_v5j_post.sh $ln || exit 1
done
echo "p123 v5j post_j ALL DONE $(date '+%F %T')"
