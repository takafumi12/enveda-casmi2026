#!/usr/bin/env bash
# PROP-125 段 7 (p121_push_chain.sh の型): final (P1) pass・submission-p125-rule の登録の後に
#   (1) Dataset kanekotakafumi/casmi26-p125-c を datasets create (private、--dir-mode zip = c125/・models/ は zip で上げ Kaggle が展開)
#       → 一覧で手元の全 file (下位 dir の path 込み) の size が一致するまで待つ → ds_wait
#   (2) R4′ の入力 Dataset kanekotakafumi/casmi26-p125-r4p (private、C の表 2 つ) を同じく create → 一致まで待つ
#   (3) 置くだけの src 2 本 (CPU のみ) を push: casmi26-p125b-src・casmi26-p125d-src (新規)。CPU の版が cell 0 の GPU ガードで止まるのを確かめ、
#       pull した NB を手元 (make_nb.json の out_sha) とセルの中身で照らす
#   (4) R4′: CPU だけの script kernel kanekotakafumi/casmi26-p125-r4p を push → COMPLETE → 出力を手元と比べる (scripts/p125_r4p.py compare)
# 提出・Web GPU はしない (ユーザー)。済んだ段は飛ばす (印 data/processed/p125/upload_{c,r4p}_done.txt・push_{b,d,r4p}_done.txt)
#   python3 scripts/attention.py claim p125-push --owner PROP-125
#   CASMI_OWNER=PROP-125 nohup scripts/notify_run.sh p125-push data/processed/p125/logs/push.log -- bash scripts/p125_push_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
D=$(realpath data)/processed
EVS=experiments/evidence/p125-smoke
EV=experiments/evidence/p125-web-check/upload; mkdir -p $EV
DONE=$D/p125
CT=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))['tree'])")
RT=$D/kaggle_assets/casmi26-p125-r4p/casmi26-p125-r4p
MSHA=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))['manifest_sha'])")

# ---- 前提
grep -q '"id": "submission-p125-rule"' experiments/ledger.jsonl || { echo "CHAIN_FAILED: submission-p125-rule が未登録"; exit 2; }
python3 -c "import json,sys;d=json.load(open('$EVS/final.json'));print('push_condition',d['push_condition']);sys.exit(0 if d['push_condition'] is True else 1)" || { echo "CHAIN_FAILED: final の push_condition が true でない"; exit 2; }
for k in b d; do
  python3 - $k <<'EOF' || { echo "CHAIN_FAILED: NB $k の sha・metadata"; exit 2; }
import json, hashlib, sys, ast
k = sys.argv[1]; m = json.load(open('experiments/evidence/p125-smoke/make_nb.json'))
ks = m['kernels'] if isinstance(m['kernels'], dict) else ast.literal_eval(m['kernels'])
e = ks[k]; nb = e['out']; sha = hashlib.sha256(open(nb, 'rb').read()).hexdigest()
assert sha == e['out_sha'], ('NB が make_nb の出力と違う', k, sha[:12], e['out_sha'][:12])
md = json.load(open(nb.rsplit('/', 1)[0] + '/kernel-metadata.json'))
kid = f'kanekotakafumi/casmi26-p125{k}-src'
assert md['id'] == kid == e['kernel_id'] and md['enable_gpu'] is False and md['enable_internet'] is False and md['is_private'] is True, md
want = sorted('kanekotakafumi/' + x for x in 'casmi26-p103-own casmi26-p103-pcl casmi26-p103-pctier casmi26-p103-assets casmi26-p121-a casmi26-p125-c'.split())
assert sorted(md['dataset_sources']) == want, md['dataset_sources']
print('NB', k, sha[:8], 'metadata ok')
EOF
done
python3 -c "import hashlib;assert hashlib.sha256(open('$CT/MANIFEST.json','rb').read()).hexdigest()=='$MSHA', 'Dataset の木が dataset.json と違う'" || { echo "CHAIN_FAILED: Dataset の sha"; exit 2; }
python3 -c "import json;d=json.load(open('$CT/dataset-metadata.json'));assert d['id']=='kanekotakafumi/casmi26-p125-c', d" || { echo "CHAIN_FAILED: dataset-metadata の id"; exit 2; }
python3 -c "import json,hashlib;b=json.load(open('experiments/evidence/p125-web-check/r4prime_build.json'));m=json.load(open('$RT/r4p_manifest.json'));import os;assert all(hashlib.sha256(open('$RT/'+f,'rb').read()).hexdigest()==h for f,h in m['files'].items()) and m['files']==b['files'];assert hashlib.sha256(open('$D/kaggle_push/casmi26-p125-r4p/p125_r4p_kernel.py','rb').read()).hexdigest()==b['kernel_sha']" || { echo "CHAIN_FAILED: R4′ の木・kernel が build と違う"; exit 2; }
for t in $CT $RT; do n_pc=$(/usr/bin/find $t -name __pycache__ | wc -l); [ "$n_pc" = 0 ] || { echo "CHAIN_FAILED: $t に __pycache__ が $n_pc"; exit 2; }; done

upload() {   # $1 = 木, $2 = id, $3 = 印, $4 = 追加の引数
  local A=$1 DS=$2 MK=$3 X=${4:-}
  if [ -f $MK ]; then echo "skip create $DS (済み)"; else
    local nloc=$(/usr/bin/find $A -type f ! -name dataset-metadata.json | wc -l)
    echo "=== $(date '+%F %T') create $DS (手元の file $nloc、private $X)"
    scripts/kg.sh datasets create -p $A $X > $EV/create_${DS#*/}.log 2>&1 || { tail -n 20 $EV/create_${DS#*/}.log; echo "CHAIN_FAILED: create $DS"; exit 3; }
    grep -v Warning $EV/create_${DS#*/}.log | tail -n 3
    local t0=$(date +%s)
    while true; do
      sleep 120
      scripts/kg.sh datasets files $DS --page-size 200 > $EV/files_${DS#*/}.txt 2>&1
      python3 - $A $EV/files_${DS#*/}.txt <<'EOF' && break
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
      [ $(( $(date +%s) - t0 )) -gt 5400 ] && { echo "CHAIN_FAILED: 90 分で $DS の一覧が手元と一致しない"; exit 4; }
    done
    echo "$(date +%T) $DS: 一覧の全 file (下位 dir 込み) の path と size が手元と一致"
    date '+%F %T' > $MK
  fi
  bash scripts/ds_wait.sh $DS 60 > $EV/wait_${DS#*/}.log 2>&1 || { tail -n 5 $EV/wait_${DS#*/}.log; echo "CHAIN_FAILED: $DS が ready にならない"; exit 4; }
  echo "$DS: $(scripts/kg.sh datasets status $DS 2>&1 | tail -1)"
}
wait_kernel() {   # $1 = id → 終わりの status を echo
  local KID=$1 t0=$(date +%s) st
  while true; do
    sleep 120
    st=$(scripts/kg.sh kernels status $KID 2>&1 | tail -1); echo "$(date +%T) $st" >&2
    case "$st" in *COMPLETE*|*ERROR*|*error*|*CANCEL*) break;; esac
    [ $(( $(date +%s) - t0 )) -gt 3600 ] && { echo "TIMEOUT"; return; }
  done
  echo "$st"
}

upload $CT kanekotakafumi/casmi26-p125-c $DONE/upload_c_done.txt "--dir-mode zip"
upload $RT kanekotakafumi/casmi26-p125-r4p $DONE/upload_r4p_done.txt ""

# ---- src 2 本 (CPU のみ、置くだけ)
for k in b d; do
  KID=kanekotakafumi/casmi26-p125$k-src; PUSH=$D/kaggle_push/casmi26-p125$k-src; NBF=$PUSH/casmi26-p125$k.ipynb; E=$EV/$k; mkdir -p $E
  if [ -f $DONE/push_${k}_done.txt ]; then echo "skip push $KID (済み)"; continue; fi
  echo "=== $(date '+%F %T') push $KID (CPU のみ)"
  scripts/kg.sh kernels push -p $PUSH > $E/push.log 2>&1 || { cat $E/push.log; echo "CHAIN_FAILED: push $k"; exit 5; }
  grep -v Warning $E/push.log
  st=$(wait_kernel $KID); [ "$st" = TIMEOUT ] && { echo "CHAIN_FAILED: $k の CPU 版が 60 分で終わらない"; exit 6; }
  rm -rf $E/cpu_v; scripts/kg.sh kernels output $KID -p $E/cpu_v > $E/output.log 2>&1 || true
  L=$(ls $E/cpu_v/*.log 2>/dev/null | head -1)
  [ -n "$L" ] && python3 -c "import json;L=json.load(open('$L'));open('$E/cpu_v/kernel_log.txt','w').write(''.join(x.get('data','') for x in L))"
  case "$st" in
    *ERROR*) { grep -q "GPU が無い" $E/cpu_v/kernel_log.txt 2>/dev/null || { grep -q "No such file or directory: 'nvidia-smi'" $E/cpu_v/kernel_log.txt && grep -q "PROP-032 追加" $E/cpu_v/kernel_log.txt; }; } && echo "$k: CPU 版は cell 0 の GPU ガードで止まった (期待どおり)" \
               || { echo "CHAIN_FAILED: $k は ERROR だが GPU ガードの行が log に無い (要確認)"; exit 7; } ;;
    *) echo "CHAIN_FAILED: $k の CPU 版が ERROR で止まらない ($st)"; exit 8;;
  esac
  rm -rf $E/pulled; scripts/kg.sh kernels pull $KID -p $E/pulled -m > $E/pull.log 2>&1 || { cat $E/pull.log; echo "CHAIN_FAILED: pull $k"; exit 9; }
  python3 - "$NBF" $E/pulled "$MSHA" <<'EOF' || { echo "CHAIN_FAILED: pull した NB $k が手元と違う"; exit 10; }
import json, sys, glob
a = json.load(open(sys.argv[1])); nb = glob.glob(sys.argv[2] + '/*.ipynb'); assert len(nb) == 1, nb
b = json.load(open(nb[0])); m = json.load(open(sys.argv[2] + '/kernel-metadata.json'))
sa = [(c['cell_type'], ''.join(c['source'])) for c in a['cells']]; sb = [(c['cell_type'], ''.join(c['source'])) for c in b['cells']]
print('pulled cells', len(sb), 'local', len(sa), 'identical', sa == sb, '| dataset_sources', sorted(m.get('dataset_sources', [])), '| gpu', m.get('enable_gpu'), 'internet', m.get('enable_internet'))
assert sa == sb
assert any(sys.argv[3] in s for _, s in sb), 'pull した NB に casmi26-p125-c の MANIFEST の sha が無い'
EOF
  date '+%F %T' > $DONE/push_${k}_done.txt
  echo "$k: Web の URL https://www.kaggle.com/code/$KID"
done

# ---- R4′ (CPU だけの script kernel)
KID=kanekotakafumi/casmi26-p125-r4p-cpu; E=$EV/r4p; mkdir -p $E   # script 型は 409 だったので notebook 型 (11-04)
if [ -f $DONE/push_r4p_done.txt ]; then echo "skip push $KID (済み)"; else
  echo "=== $(date '+%F %T') push $KID (R4′、CPU のみ)"
  scripts/kg.sh kernels push -p $D/kaggle_push/casmi26-p125-r4p > $E/push.log 2>&1 || { cat $E/push.log; echo "CHAIN_FAILED: push r4p"; exit 5; }
  grep -v Warning $E/push.log
  st=$(wait_kernel $KID)
  rm -rf $DONE/r4p/kout; scripts/kg.sh kernels output $KID -p $DONE/r4p/kout > $E/output.log 2>&1 || true
  L=$(ls $DONE/r4p/kout/*.log 2>/dev/null | head -1)
  [ -n "$L" ] && python3 -c "import json;L=json.load(open('$L'));open('$E/kernel_log.txt','w').write(''.join(x.get('data','') for x in L))"
  case "$st" in *COMPLETE*) ;; *) tail -n 30 $E/kernel_log.txt 2>/dev/null; echo "CHAIN_FAILED: R4′ の kernel が COMPLETE でない ($st)"; exit 11;; esac
  date '+%F %T' > $DONE/push_r4p_done.txt
fi
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p125_r4p.py compare || { echo "CHAIN_FAILED: R4′ の比較が落ちた"; exit 12; }
python3 -c "import json,sys;d=json.load(open('experiments/evidence/p125-web-check/r4prime.json'));print('R4′ pass',d['pass'],'| kaggle lightgbm',d['kaggle']['lightgbm'],'| cpu',d['kaggle']['cpu']);sys.exit(0 if d['pass'] else 1)" \
  || { echo "CHAIN_FAILED: R4′ が線を越えた (要司令)"; exit 13; }
echo "=== $(date '+%F %T') p125 push DONE (Web の URL: https://www.kaggle.com/code/kanekotakafumi/casmi26-p125b-src ・ https://www.kaggle.com/code/kanekotakafumi/casmi26-p125d-src)"
