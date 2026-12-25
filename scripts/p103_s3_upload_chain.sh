#!/usr/bin/env bash
# PROP-103 段 3 (I6 通過 p103-s3-i6 の後): δ′4 の Dataset 4 本を private で create → ready を待つ → 中身の本数を手元と照らす →
# 提出 NB casmi26-p103s-src を CPU のみ (enable_gpu false) で push → CPU の版が cell 0 の GPU ガードで止まるのを確かめる (提出物の offline smoke の Kaggle 側)。
#   python3 scripts/attention.py claim p103-s3-up --owner PROP-103
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s3-up data/processed/p103/logs/s3_up.log -- bash scripts/p103_s3_upload_chain.sh &
# 済んだ段は飛ばす (status ready の Dataset は create しない)。zip の一時ファイルは subdir ごと (最大 ~2.5 GB)。
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
A=$(realpath data)/processed/kaggle_assets
PUSH=$(realpath data)/processed/kaggle_push/casmi26-p103s-src
EV=experiments/evidence/p103-s3/upload; mkdir -p $EV
KID=kanekotakafumi/casmi26-p103s-src
DSS="casmi26-p103-own casmi26-p103-pcl casmi26-p103-pctier casmi26-p103-assets"
test "$(sha256sum $PUSH/casmi26-p103s.ipynb | cut -c1-8)" = 3974382a || { echo "NB の sha が 3974382a でない"; exit 2; }
for ds in $DSS; do
  if scripts/kg.sh datasets status kanekotakafumi/$ds 2>/dev/null | grep -qi ready; then echo "skip $ds (ready)"; continue; fi
  echo "=== $(date '+%F %T') create $ds  disk: $(df -h / | tail -1 | awk '{print $4}')"
  scripts/kg.sh datasets create -p $A/$ds --dir-mode zip > $EV/create_$ds.log 2>&1 || { tail -n 20 $EV/create_$ds.log; echo "CHAIN_FAILED: create $ds"; exit 3; }
  tail -n 3 $EV/create_$ds.log
done
for ds in $DSS; do
  bash scripts/ds_wait.sh kanekotakafumi/$ds 90 > $EV/wait_$ds.log 2>&1 || { tail -n 5 $EV/wait_$ds.log; echo "CHAIN_FAILED: $ds が ready にならない"; exit 4; }
  scripts/kg.sh datasets files kanekotakafumi/$ds --page-size 200 > $EV/files_$ds.txt 2>&1 || true
  echo "$(date '+%T') ready $ds  一覧の行 $(grep -vc '^name\|^----\|Warning' $EV/files_$ds.txt)  手元の file $(/usr/bin/find $A/$ds -type f ! -name dataset-metadata.json | wc -l)  手元の最上位 $(ls $A/$ds | grep -vc dataset-metadata.json)"
done
echo "=== $(date '+%F %T') push $KID (CPU のみ)"
python3 -c "import json;d=json.load(open('$PUSH/kernel-metadata.json'));assert d['enable_gpu'] is False and d['enable_internet'] is False and d['is_private'] is True and d['id']=='$KID', d;assert sorted(d['dataset_sources'])==sorted('kanekotakafumi/'+x for x in '$DSS'.split()), d['dataset_sources']"
scripts/kg.sh kernels push -p $PUSH > $EV/push.log 2>&1 || { cat $EV/push.log; echo "CHAIN_FAILED: push"; exit 5; }
cat $EV/push.log | grep -v Warning
t0=$(date +%s)
while true; do
  sleep 120
  st=$(scripts/kg.sh kernels status $KID 2>&1 | tail -1); echo "$(date +%T) $st"
  case "$st" in *COMPLETE*|*ERROR*|*error*|*CANCEL*) break;; esac
  [ $(( $(date +%s) - t0 )) -gt 3600 ] && { echo "CHAIN_FAILED: 60 分で終わらない"; exit 6; }
done
scripts/kg.sh kernels output $KID -p $EV/cpu_v > $EV/output.log 2>&1 || true
L=$(ls $EV/cpu_v/*.log 2>/dev/null | head -1)
[ -n "$L" ] && python3 -c "import json;L=json.load(open('$L'));open('$EV/cpu_v/kernel_log.txt','w').write(''.join(x.get('data','') for x in L))"
grep -h "p032\] gpu guard\|GPU が無い\|No such file or directory: 'nvidia-smi'" $EV/cpu_v/kernel_log.txt 2>/dev/null | head -3
# CPU の image には nvidia-smi が無く、cell 0 の _sp.run が FileNotFoundError で止まるのが既定の止まり方 (PROP-033・035・059 の CPU 版と同じ)。
# GPU が見えて False のときだけ「GPU が無い」の assert に届く。どちらも cell 0 (PROP-032 の guard) の行であることを確かめる
case "$st" in
  *ERROR*) { grep -q "GPU が無い" $EV/cpu_v/kernel_log.txt 2>/dev/null || { grep -q "No such file or directory: 'nvidia-smi'" $EV/cpu_v/kernel_log.txt && grep -q "PROP-032 追加" $EV/cpu_v/kernel_log.txt; }; } && echo "CPU 版は cell 0 の GPU ガードで止まった (期待どおり)" \
             || { echo "CHAIN_FAILED: ERROR だが GPU ガードの行が log に無い (要確認)"; exit 7; } ;;
  *) echo "CHAIN_FAILED: CPU 版が ERROR で止まらない ($st)"; exit 8;;
esac
echo "=== $(date '+%F %T') p103-s3-up DONE"
