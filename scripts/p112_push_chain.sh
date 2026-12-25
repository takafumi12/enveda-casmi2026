#!/usr/bin/env bash
# PROP-112 段 4 (p104_c_push_chain.sh の型): identity 通過 (p112-smoke) と submission-p112-rule の登録の後に
#   (1) scripts/p112_upload.sh own / assets: Dataset の新しい版を上げ、一覧で見えるまで待つ
#   (2) ds_wait で ready を確かめる
#   (3) 置くだけの src (CPU のみ) を push: data/processed/kaggle_push/casmi26-p112-src (id = kanekotakafumi/casmi26-p103s-src の新しい版)
#   (4) CPU の版が cell 0 の GPU ガードで止まるのを確かめ、push された NB を pull して手元 (0e3e9ee4) とセルの中身で照らす
# 提出・Web GPU はしない (ユーザー)。Web の版の own の版違いは cell 9 の [p102p] の assert が止める (p112-smoke の故障注入で発火済み)。
#   python3 scripts/attention.py claim p112-push --owner PROP-112
#   CASMI_OWNER=PROP-112 nohup scripts/notify_run.sh p112-push data/processed/p112/logs/push.log -- bash scripts/p112_push_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
PUSH=$(realpath data)/processed/kaggle_push/casmi26-p112-src
KID=kanekotakafumi/casmi26-p103s-src
EV=experiments/evidence/p112-smoke/upload; mkdir -p $EV
DONE=$(realpath data)/processed/p112
grep -q '"id": "submission-p112-rule"' experiments/ledger.jsonl || { echo "CHAIN_FAILED: submission-p112-rule が未登録"; exit 2; }
python3 -c "import json,hashlib;d=json.load(open('experiments/evidence/p112-smoke/make_nb.json'));assert hashlib.sha256(open('$PUSH/casmi26-p103s.ipynb','rb').read()).hexdigest()==d['out_sha']=='0e3e9ee441f60042287e5241f9ec53895347d5e38dc124616d9c141290cd9a64', 'NB が make_nb の出力と違う'" || { echo "CHAIN_FAILED: NB の sha"; exit 2; }
python3 -c "import json;d=json.load(open('$PUSH/kernel-metadata.json'));assert d['enable_gpu'] is False and d['enable_internet'] is False and d['is_private'] is True and d['id']=='$KID', d;assert sorted(d['dataset_sources'])==sorted('kanekotakafumi/'+x for x in 'casmi26-p103-own casmi26-p103-pcl casmi26-p103-pctier casmi26-p103-assets'.split()), d['dataset_sources']" || { echo "CHAIN_FAILED: kernel-metadata"; exit 2; }
for w in own assets; do
  if [ -f $DONE/upload_${w}_done.txt ]; then echo "skip upload $w (済み)"; continue; fi
  bash scripts/p112_upload.sh $w || { echo "CHAIN_FAILED: upload $w"; exit 3; }
  date '+%F %T' > $DONE/upload_${w}_done.txt
done
for DS in kanekotakafumi/casmi26-p103-own kanekotakafumi/casmi26-p103-assets; do
  bash scripts/ds_wait.sh $DS 60 > $EV/wait_$(basename $DS).log 2>&1 || { tail -n 5 $EV/wait_$(basename $DS).log; echo "CHAIN_FAILED: $DS が ready にならない"; exit 4; }
  echo "$DS: $(scripts/kg.sh datasets status $DS 2>&1 | tail -1)"
done
echo "=== $(date '+%F %T') push $KID (CPU のみ)"
scripts/kg.sh kernels push -p $PUSH > $EV/push.log 2>&1 || { cat $EV/push.log; echo "CHAIN_FAILED: push"; exit 5; }
grep -v Warning $EV/push.log
t0=$(date +%s)
while true; do
  sleep 120
  st=$(scripts/kg.sh kernels status $KID 2>&1 | tail -1); echo "$(date +%T) $st"
  case "$st" in *COMPLETE*|*ERROR*|*error*|*CANCEL*) break;; esac
  [ $(( $(date +%s) - t0 )) -gt 3600 ] && { echo "CHAIN_FAILED: 60 分で終わらない"; exit 6; }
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
assert any('87fcb3e39e7d6585854e75cb629f4623ddd889d38e190d5b030b35d96c78ee4f' in s for _, s in sb), 'pull した NB に 9c′ の sha が無い'
EOF
echo "=== $(date '+%F %T') p112 push DONE"
