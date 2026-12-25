#!/usr/bin/env bash
# PROP-128 段 4 (p125_push_chain.sh の型、R4′ は無し): smoke (p128-smoke)・帯 (submission-p128-rule) の登録の後に
#   (1) 前提: NB 2 本の sha = make_nb.json の out_sha = smoke の run.json の nb_sha256、metadata (GPU off・internet off・private・
#       Dataset 7 本)、Dataset の木 = MANIFEST (c3b44164) の全 file の sha、__pycache__ 無し
#   (2) Dataset kanekotakafumi/casmi26-p128-c を datasets create (private、--dir-mode zip) → 一覧の path・size が手元と一致 → ds_wait
#   (3) 置くだけの src 2 本 (CPU のみ) を push: casmi26-p128d-src (δ)・casmi26-p128g-src (δ+守り)。CPU の版が cell 0 の GPU ガードで
#       止まるのを確かめ、pull した NB を手元とセルの中身で照らす
# 提出・Web GPU はしない (ユーザー)。済んだ段は飛ばす (印 data/processed/p128/upload_c_done.txt・push_{d,g}_done.txt)
#   python3 scripts/attention.py claim p128-push --owner PROP-128
#   CASMI_OWNER=PROP-128 nohup scripts/notify_run.sh p128-push data/processed/p128/logs/push.log -- bash scripts/p128_push_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
D=$(realpath data)/processed
EVS=experiments/evidence/p128-smoke
EV=experiments/evidence/p128-web-check/upload; mkdir -p $EV
DONE=$D/p128
CT=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))['tree'])")
MSHA=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))['manifest_sha'])")
[ "$MSHA" = c3b44164cc780eb97a00b139358d1e5aa326e67500599cf549fe9945f2c9c23f ] || { echo "CHAIN_FAILED: dataset.json の MANIFEST が c3b44164 でない"; exit 2; }

# ---- 前提
for id in p128-smoke submission-p128-rule; do
  grep -q "\"id\": \"$id\"" experiments/ledger.jsonl || { echo "CHAIN_FAILED: $id が未登録"; exit 2; }
done
for k in d g; do
  python3 - $k $D/p128/smoke <<'EOF' || { echo "CHAIN_FAILED: NB $k の sha・metadata"; exit 2; }
import json, hashlib, sys, os
k, sm = sys.argv[1], sys.argv[2]
m = json.load(open('experiments/evidence/p128-smoke/make_nb.json'))
e = m['kernels'][k]; nb = e['out']; sha = hashlib.sha256(open(nb, 'rb').read()).hexdigest()
want_sha = {'d': '4c8264958d695f18', 'g': 'f5b423ec02c6ebd1'}[k]
assert sha == e['out_sha'] and sha.startswith(want_sha), ('NB が make_nb の出力と違う', k, sha[:16], e['out_sha'][:16])
runs = {r: json.load(open(f'{sm}/{r}/run.json'))['nb_sha256'] for r in os.listdir(sm) if os.path.exists(f'{sm}/{r}/run.json')}
mine = sorted(r for r, s in runs.items() if s == sha)
assert mine and all(s in (m['kernels']['d']['out_sha'], m['kernels']['g']['out_sha']) for s in runs.values()), runs
md = json.load(open(nb.rsplit('/', 1)[0] + '/kernel-metadata.json'))
kid = f'kanekotakafumi/casmi26-p128{k}-src'
assert md['id'] == kid == e['kernel_id'] and md['enable_gpu'] is False and md['enable_internet'] is False and md['is_private'] is True, md
assert md['code_file'] == os.path.basename(nb), md['code_file']
want = sorted('kanekotakafumi/' + x for x in 'casmi26-p103-own casmi26-p103-pcl casmi26-p103-pctier casmi26-p103-assets casmi26-p121-a casmi26-p125-c casmi26-p128-c'.split())
assert sorted(md['dataset_sources']) == want == sorted(e['dataset_sources']), md['dataset_sources']
src = json.load(open(nb))
code = [''.join(c['source']) for c in src['cells'] if c['cell_type'] == 'code']
assert 'GPU が無い' in code[0] and '_os._exit(3)' in code[0], 'cell 0 に GPU ガードが無い'
assert f"P128_KERNEL = '{k}'" in ''.join(code)
print('NB', k, sha[:8], 'metadata ok | smoke の run', mine)
EOF
done
python3 - $CT $MSHA <<'EOF' || { echo "CHAIN_FAILED: Dataset の木が MANIFEST と違う"; exit 2; }
import json, hashlib, os, sys
T, msha = sys.argv[1], sys.argv[2]
assert hashlib.sha256(open(T + '/MANIFEST.json', 'rb').read()).hexdigest() == msha
m = json.load(open(T + '/MANIFEST.json'))
loc = {os.path.relpath(os.path.join(r, x), T) for r, _, fs in os.walk(T) for x in fs} - {'MANIFEST.json', 'dataset-metadata.json'}
assert loc == set(m['files']), ('木と MANIFEST の file が違う', sorted(loc ^ set(m['files'])))
bad = [f for f, h in m['files'].items() if hashlib.sha256(open(T + '/' + f, 'rb').read()).hexdigest() != h]
assert not bad, bad
d = json.load(open(T + '/dataset-metadata.json')); assert d['id'] == 'kanekotakafumi/casmi26-p128-c', d
print('Dataset の木', len(loc), 'file の sha が MANIFEST', msha[:8], 'と一致')
EOF
n_pc=$(/usr/bin/find $CT -name __pycache__ | wc -l); [ "$n_pc" = 0 ] || { echo "CHAIN_FAILED: $CT に __pycache__ が $n_pc"; exit 2; }
echo "前提: 全部通過"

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

upload $CT kanekotakafumi/casmi26-p128-c $DONE/upload_c_done.txt "--dir-mode zip"

# ---- src 2 本 (CPU のみ、置くだけ)。δ が先
for k in d g; do
  KID=kanekotakafumi/casmi26-p128$k-src; PUSH=$D/kaggle_push/casmi26-p128$k-src; NBF=$PUSH/casmi26-p128$k.ipynb; E=$EV/$k; mkdir -p $E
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
  python3 - "$NBF" $E/pulled "$MSHA" $k <<'EOF' || { echo "CHAIN_FAILED: pull した NB $k が手元と違う"; exit 10; }
import json, sys, glob
a = json.load(open(sys.argv[1])); nb = glob.glob(sys.argv[2] + '/*.ipynb'); assert len(nb) == 1, nb
b = json.load(open(nb[0])); m = json.load(open(sys.argv[2] + '/kernel-metadata.json'))
sa = [(c['cell_type'], ''.join(c['source'])) for c in a['cells']]; sb = [(c['cell_type'], ''.join(c['source'])) for c in b['cells']]
print('pulled cells', len(sb), 'local', len(sa), 'identical', sa == sb, '| dataset_sources', sorted(m.get('dataset_sources', [])), '| gpu', m.get('enable_gpu'), 'internet', m.get('enable_internet'))
assert sa == sb
assert any(sys.argv[3] in s for _, s in sb), 'pull した NB に casmi26-p128-c の MANIFEST の sha が無い'
assert any(f"P128_KERNEL = '{sys.argv[4]}'" in s for _, s in sb)
assert 'kanekotakafumi/casmi26-p128-c' in m.get('dataset_sources', [])
EOF
  rm -rf $E/pulled/*.ipynb   # NB 本文は手元に同じ物がある (evidence には metadata と照合の log だけ)
  date '+%F %T' > $DONE/push_${k}_done.txt
  echo "$k: Web の URL https://www.kaggle.com/code/$KID"
done
echo "=== $(date '+%F %T') p128 push DONE (Web の URL: δ https://www.kaggle.com/code/kanekotakafumi/casmi26-p128d-src → δ+守り https://www.kaggle.com/code/kanekotakafumi/casmi26-p128g-src)"
