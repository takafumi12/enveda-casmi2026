#!/usr/bin/env bash
# PROP-121 段 4 (p112_push_chain.sh・p103_s3_upload_chain.sh の型): identity 通過 (p121-smoke) と submission-p121-rule の登録の後に
#   (1) Dataset kanekotakafumi/casmi26-p121-a を datasets create (private、--dir-mode zip = 下位 dir の a121/・head/ は zip で上げ Kaggle が展開)
#       → 一覧で手元の全 file (下位 dir の path 込み) の size が一致するまで待つ (m4)
#   (2) ds_wait で ready
#   (3) 置くだけの src (CPU のみ) を push: data/processed/kaggle_push/casmi26-p121-src (id = kanekotakafumi/casmi26-p121-src、新規)
#   (4) CPU の版が cell 0 の GPU ガードで止まるのを確かめ、push された NB を pull して手元 (make_nb.json の out_sha) とセルの中身で照らす
# 提出・Web GPU はしない (ユーザー)。済んだ段は飛ばす (create 済みの印 data/processed/p121/upload_a_done.txt)
#   python3 scripts/attention.py claim p121-push --owner PROP-121
#   CASMI_OWNER=PROP-121 nohup scripts/notify_run.sh p121-push data/processed/p121/logs/push.log -- bash scripts/p121_push_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
PUSH=$(realpath data)/processed/kaggle_push/casmi26-p121-src
NBF=$PUSH/casmi26-p121.ipynb
KID=kanekotakafumi/casmi26-p121-src
DS=kanekotakafumi/casmi26-p121-a
EVS=experiments/evidence/p121-smoke
EV=$EVS/upload; mkdir -p $EV
DONE=$(realpath data)/processed/p121
A=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))['tree'])")
grep -q '"id": "submission-p121-rule"' experiments/ledger.jsonl || { echo "CHAIN_FAILED: submission-p121-rule が未登録"; exit 2; }
python3 -c "import json,sys;d=json.load(open('$EVS/identity.json'));p=d['pass'];print('identity pass',p);sys.exit(0 if all(p.values()) and (d.get('band') or {}).get('valid') else 1)" || { echo "CHAIN_FAILED: identity が pass でない"; exit 2; }
python3 -c "import json,hashlib;d=json.load(open('$EVS/make_nb.json'));assert hashlib.sha256(open('$NBF','rb').read()).hexdigest()==d['out_sha'], 'NB が make_nb の出力と違う'" || { echo "CHAIN_FAILED: NB の sha"; exit 2; }
python3 -c "import json,hashlib;d=json.load(open('$EVS/dataset.json'));assert hashlib.sha256(open(d['tree']+'/MANIFEST.json','rb').read()).hexdigest()==d['manifest_sha'], 'Dataset の木が dataset.json と違う'" || { echo "CHAIN_FAILED: Dataset の sha"; exit 2; }
python3 -c "import json;d=json.load(open('$PUSH/kernel-metadata.json'));assert d['enable_gpu'] is False and d['enable_internet'] is False and d['is_private'] is True and d['id']=='$KID', d;assert sorted(d['dataset_sources'])==sorted('kanekotakafumi/'+x for x in 'casmi26-p103-own casmi26-p103-pcl casmi26-p103-pctier casmi26-p103-assets casmi26-p121-a'.split()), d['dataset_sources']" || { echo "CHAIN_FAILED: kernel-metadata"; exit 2; }
n_pc=$(/usr/bin/find $A -name __pycache__ | wc -l); [ "$n_pc" = 0 ] || { echo "CHAIN_FAILED: __pycache__ が $n_pc"; exit 2; }
python3 -c "import json;d=json.load(open('$A/dataset-metadata.json'));assert d['id']=='$DS', d" || { echo "CHAIN_FAILED: dataset-metadata の id"; exit 2; }
if [ -f $DONE/upload_a_done.txt ]; then echo "skip create $DS (済み)"; else
  nloc=$(/usr/bin/find $A -type f ! -name dataset-metadata.json | wc -l)
  echo "=== $(date '+%F %T') create $DS (手元の file $nloc、private、dir-mode zip)"
  scripts/kg.sh datasets create -p $A --dir-mode zip > $EV/create.log 2>&1 || { tail -n 20 $EV/create.log; echo "CHAIN_FAILED: create"; exit 3; }
  grep -v Warning $EV/create.log | tail -n 3
  t0=$(date +%s)
  while true; do
    sleep 120
    scripts/kg.sh datasets files $DS --page-size 200 > $EV/files.txt 2>&1
    python3 - $A $EV/files.txt <<'EOF' && break
import os, sys
a, f = sys.argv[1], sys.argv[2]
loc = {os.path.relpath(os.path.join(r, x), a): os.path.getsize(os.path.join(r, x)) for r, _, fs in os.walk(a) for x in fs if x != 'dataset-metadata.json'}
rem = {}
for ln in open(f):
    p = ln.split()
    if len(p) >= 2 and p[1].isdigit():
        rem[p[0]] = int(p[1])
miss = sorted(k for k in loc if rem.get(k) != loc[k]); extra = sorted(set(rem) - set(loc))
print('一覧', len(rem), '/ 手元', len(loc), '| 合わない', miss[:5], '| 余分', extra[:5], flush=True)
sys.exit(0 if not miss and not extra else 1)
EOF
    [ $(( $(date +%s) - t0 )) -gt 5400 ] && { echo "CHAIN_FAILED: 90 分で一覧が手元と一致しない"; exit 4; }
  done
  echo "$(date +%T) $DS: 一覧の全 file (下位 dir 込み) の path と size が手元と一致"
  date '+%F %T' > $DONE/upload_a_done.txt
fi
bash scripts/ds_wait.sh $DS 60 > $EV/wait_a.log 2>&1 || { tail -n 5 $EV/wait_a.log; echo "CHAIN_FAILED: $DS が ready にならない"; exit 4; }
echo "$DS: $(scripts/kg.sh datasets status $DS 2>&1 | tail -1)"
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
MSHA=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))['manifest_sha'])")
python3 - "$NBF" $EV/pulled "$MSHA" <<'EOF' || { echo "CHAIN_FAILED: pull した NB が手元と違う"; exit 10; }
import json, sys, glob
a = json.load(open(sys.argv[1])); nb = glob.glob(sys.argv[2] + '/*.ipynb'); assert len(nb) == 1, nb
b = json.load(open(nb[0])); m = json.load(open(sys.argv[2] + '/kernel-metadata.json'))
sa = [(c['cell_type'], ''.join(c['source'])) for c in a['cells']]; sb = [(c['cell_type'], ''.join(c['source'])) for c in b['cells']]
print('pulled cells', len(sb), 'local', len(sa), 'identical', sa == sb, '| dataset_sources', sorted(m.get('dataset_sources', [])), '| gpu', m.get('enable_gpu'), 'internet', m.get('enable_internet'))
assert sa == sb
assert any(sys.argv[3] in s for _, s in sb), 'pull した NB に casmi26-p121-a の MANIFEST の sha が無い'
EOF
echo "=== $(date '+%F %T') p121 push DONE (Web の URL: https://www.kaggle.com/code/$KID)"
