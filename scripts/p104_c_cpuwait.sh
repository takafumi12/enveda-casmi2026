#!/usr/bin/env bash
# PROP-104 段 2: p104_c_push_chain.sh の push の後だけ (CPU の版 v3 が 60 分で終わらなかった、10-28 00:08)。push はしない。
# CPU の版の終端を待ち (上限 6 h)、cell 0 の GPU ガードで止まったか・pull した NB が手元と同じかを確かめる。
#   CASMI_OWNER=PROP-104 nohup scripts/notify_run.sh p104-s2cpu data/processed/p104/logs/s2cpu.log -- bash scripts/p104_c_cpuwait.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
PUSH=$(realpath data)/processed/kaggle_push/casmi26-p104c-src
KID=kanekotakafumi/casmi26-p103s-src
EV=experiments/evidence/p104-s2/upload
t0=$(date +%s)
while true; do
  sleep 300
  st=$(scripts/kg.sh kernels status $KID 2>&1 | tail -1); echo "$(date +%T) $st"
  case "$st" in *COMPLETE*|*ERROR*|*error*|*CANCEL*) break;; esac
  [ $(( $(date +%s) - t0 )) -gt 21600 ] && { echo "CHAIN_FAILED: 6 h で終わらない"; exit 6; }
done
rm -rf $EV/cpu_v; scripts/kg.sh kernels output $KID -p $EV/cpu_v > $EV/output.log 2>&1 || true
L=$(ls $EV/cpu_v/*.log 2>/dev/null | head -1)
[ -n "$L" ] && python3 -c "import json;L=json.load(open('$L'));open('$EV/cpu_v/kernel_log.txt','w').write(''.join(x.get('data','') for x in L))"
case "$st" in
  *ERROR*) { grep -q "GPU が無い" $EV/cpu_v/kernel_log.txt 2>/dev/null || { grep -q "No such file or directory: 'nvidia-smi'" $EV/cpu_v/kernel_log.txt && grep -q "PROP-032 追加" $EV/cpu_v/kernel_log.txt; }; } && echo "CPU 版は cell 0 の GPU ガードで止まった (期待どおり)" \
             || { echo "CHAIN_FAILED: ERROR だが GPU ガードの行が log に無い (要確認)"; exit 7; } ;;
  *) echo "CHAIN_FAILED: CPU 版が ERROR で止まらない ($st)"; exit 8;;
esac
rm -rf $EV/pulled; scripts/kg.sh kernels pull $KID -p $EV/pulled -m > $EV/pull.log 2>&1 || { cat $EV/pull.log; echo "CHAIN_FAILED: pull"; exit 9; }
python3 - "$PUSH/casmi26-p103s.ipynb" $EV/pulled <<'EOF' || { echo "CHAIN_FAILED: pull した NB が手元と違う"; exit 10; }
import json, sys, glob
a = json.load(open(sys.argv[1])); nb = glob.glob(sys.argv[2] + '/*.ipynb'); assert len(nb) == 1, nb
b = json.load(open(nb[0])); m = json.load(open(sys.argv[2] + '/kernel-metadata.json'))
sa = [(c['cell_type'], ''.join(c['source'])) for c in a['cells']]; sb = [(c['cell_type'], ''.join(c['source'])) for c in b['cells']]
print('pulled cells', len(sb), 'local', len(sa), 'identical', sa == sb, '| dataset_sources', sorted(m.get('dataset_sources', [])), '| gpu', m.get('enable_gpu'), 'internet', m.get('enable_internet'))
assert sa == sb
EOF
echo "=== $(date '+%F %T') p104-s2cpu DONE"
