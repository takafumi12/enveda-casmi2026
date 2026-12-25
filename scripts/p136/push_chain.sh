#!/usr/bin/env bash
# PROP-136 段 0 / 段 2 の push (p112_push_chain.sh の型): smoke と rule の登録の後に
#   (1) 役の Dataset (casmi26-p136-p か -rs) を create (済みなら飛ばす) し、ds_wait で見えるまで待つ
#   (2) 置くだけの src (CPU のみ) を push: data/processed/kaggle_push/casmi26-p136{p,a}-src
#   (3) CPU の版が cell 0 の GPU ガードで止まるのを確かめ、push された NB を pull して手元 (make_nb.json の out_sha) とセルの中身で照らす
# 提出・Web GPU はしない (ユーザー)。
#   python3 scripts/attention.py claim p136-push-<arm> --owner PROP-136
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-push-p data/processed/p136/logs/push_p.log -- bash scripts/p136/push_chain.sh P &
set -uo pipefail
cd "$(dirname "$0")/../.."
export TMPDIR=${TMPDIR:-/tmp}
ARM=$1
case "$ARM" in
  P) SLUG=casmi26-p136p-src; NB=casmi26-p136p.ipynb; DSN=casmi26-p136-p; RULE=submission-p136p-rule; I2=p136-smoke-p ;;
  Rs) SLUG=casmi26-p136a-src; NB=casmi26-p136a.ipynb; DSN=casmi26-p136-rs; RULE=submission-p136a-rule; I2=p136-smoke-a ;;
  *) echo "使い方: push_chain.sh P|Rs"; exit 2 ;;
esac
R=$(realpath data)/processed
PUSH=$R/kaggle_push/$SLUG
KID=kanekotakafumi/$SLUG
EV=experiments/evidence/$I2/upload; mkdir -p $EV
grep -q "\"id\": \"$RULE\"" experiments/ledger.jsonl || { echo "CHAIN_FAILED: $RULE が未登録"; exit 2; }
python3 -c "import json,sys;d=json.load(open('experiments/evidence/$I2/i2_check.json'));sys.exit(0 if d['pass_'] is True else 1)" || { echo "CHAIN_FAILED: I2 ($I2/i2_check.json) が通過していない"; exit 2; }
python3 -c "
import json,hashlib
d=json.load(open('experiments/evidence/p136-s0/make_nb.json'))['kernels']['$ARM']
h=hashlib.sha256(open('$PUSH/$NB','rb').read()).hexdigest()
assert h==d['out_sha'], ('NB が make_nb の出力と違う', h, d['out_sha'])
k=json.load(open('$PUSH/kernel-metadata.json'))
assert k['enable_gpu'] is False and k['enable_internet'] is False and k['is_private'] is True and k['id']=='$KID', k
assert sorted(k['dataset_sources'])==sorted(d['dataset_sources']), (k['dataset_sources'], d['dataset_sources'])
assert 'kanekotakafumi/$DSN' in k['dataset_sources']
print('NB', h[:12], 'Input', k['dataset_sources'])
" || { echo "CHAIN_FAILED: NB の sha か kernel-metadata"; exit 2; }
DONE=$R/p136/upload_${DSN}_done.txt
if [ -f $DONE ]; then echo "skip create $DSN (済み $(cat $DONE))"
else
  [ -z "$(find $R/kaggle_assets/$DSN -name __pycache__)" ] || { echo "CHAIN_FAILED: upload する木に __pycache__"; exit 3; }
  scripts/kg.sh datasets create -p $R/kaggle_assets/$DSN --dir-mode zip > $EV/create.log 2>&1 || { tail -c 600 $EV/create.log; echo "CHAIN_FAILED: create $DSN"; exit 3; }
  grep -a "Upload successful\|being created" $EV/create.log
  date '+%F %T' > $DONE
fi
bash scripts/ds_wait.sh kanekotakafumi/$DSN 60 > $EV/wait_$DSN.log 2>&1 || { tail -n 5 $EV/wait_$DSN.log; echo "CHAIN_FAILED: $DSN が見えない"; exit 4; }
echo "$DSN: $(scripts/kg.sh datasets status kanekotakafumi/$DSN 2>&1 | tail -1)"
scripts/kg.sh datasets files kanekotakafumi/$DSN > $EV/files_$DSN.txt 2>&1; head -20 $EV/files_$DSN.txt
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
python3 - "$PUSH/$NB" "$(ls $EV/pulled/*.ipynb | head -1)" "$EV/pulled/kernel-metadata.json" <<'EOF' || { echo "CHAIN_FAILED: pull した NB のセルが手元と違う"; exit 10; }
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
ca = ["".join(c["source"]) for c in a["cells"]]; cb = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in b["cells"]]
assert ca == cb, [i for i, (x, y) in enumerate(zip(ca, cb)) if x != y][:5] or (len(ca), len(cb))
m = json.load(open(sys.argv[3]))
print("pull: セル", len(cb), "が手元と一致。Input", m.get("dataset_sources"))
EOF
echo "=== $(date '+%F %T') p136 push $ARM DONE ($KID、版の番号は Web の版の一覧で)"
