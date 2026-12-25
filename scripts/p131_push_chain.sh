#!/usr/bin/env bash
# PROP-131 段 2 の準備 (scripts/p128_push_chain.sh の型、新しい Dataset は無し): 置くだけの src を CPU のみで push する。
#   (1) 前提: NB の sha = make_nb.json の out_sha = smoke の run.json の nb_sha256、metadata (GPU off・internet off・private・
#       Dataset 7 本 = p128 と同じ・docker image = p128 と同じ)、cell 0 の GPU ガード、Dataset 7 本が ready、NB に手元の path が無い
#   (2) push → CPU の版が cell 0 の GPU ガードで ERROR になるのを確かめ、pull した NB を手元とセルの中身で照らす
# 既定は δ+守り (g) だけ (§3.3 の R4 = Web の visible 1 本)。引数で d g も可。提出・Web GPU はしない (ユーザー)
#   python3 scripts/attention.py claim p131-push --owner PROP-131
#   CASMI_OWNER=PROP-131 nohup scripts/notify_run.sh p131-push data/processed/p131/logs/push.log -- bash scripts/p131_push_chain.sh g &
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
D=$(realpath data)/processed
EV=experiments/evidence/p131-web-check/upload; mkdir -p $EV
DONE=$D/p131
KS=${*:-g}

grep -q '"id": "p131-smoke"' experiments/ledger.jsonl || { echo "CHAIN_FAILED: p131-smoke が未登録"; exit 2; }
for k in $KS; do
  python3 - $k $D/p131/smoke $D/kaggle_push <<'EOF' || { echo "CHAIN_FAILED: NB $k の前提"; exit 2; }
import json, hashlib, sys, os
k, sm, kp = sys.argv[1:4]
m = json.load(open('experiments/evidence/p131-smoke/make_nb.json'))
e = m['kernels'][k]; nb = e['out']; sha = hashlib.sha256(open(nb, 'rb').read()).hexdigest()
want_sha = {'d': '2f1f86be54459d9e', 'g': '6c7e9d3049167cfc'}[k]
assert sha == e['out_sha'] and sha.startswith(want_sha), ('NB が make_nb の出力と違う', k, sha[:16], e['out_sha'][:16])
runs = {r: json.load(open(f'{sm}/{r}/run.json'))['nb_sha256'] for r in os.listdir(sm) if os.path.exists(f'{sm}/{r}/run.json')}
mine = sorted(r for r, s in runs.items() if s == sha)
assert mine, ('この NB で回した smoke の run が無い', runs)
md = json.load(open(nb.rsplit('/', 1)[0] + '/kernel-metadata.json'))
kid = f'kanekotakafumi/casmi26-p131{k}-src'
assert md['id'] == kid == e['kernel_id'] and md['enable_gpu'] is False and md['enable_internet'] is False and md['is_private'] is True, md
assert md['code_file'] == os.path.basename(nb), md['code_file']
want = sorted('kanekotakafumi/' + x for x in 'casmi26-p103-own casmi26-p103-pcl casmi26-p103-pctier casmi26-p103-assets casmi26-p121-a casmi26-p125-c casmi26-p128-c'.split())
assert sorted(md['dataset_sources']) == want == sorted(e['dataset_sources']), md['dataset_sources']
base = json.load(open(f'{kp}/casmi26-p128{k}-src/kernel-metadata.json'))
for f in ('dataset_sources', 'competition_sources', 'docker_image', 'kernel_sources', 'model_sources'):
    assert md[f] == base[f], ('p128 の metadata と違う', f, md[f], base[f])
src = json.load(open(nb))
code = [''.join(c['source']) for c in src['cells'] if c['cell_type'] == 'code']
assert len(code) == e['n_code'] == 45, len(code)
assert 'GPU が無い' in code[0] and '_os._exit(3)' in code[0], 'cell 0 に GPU ガードが無い'
assert f"P128_KERNEL = '{k}'" in ''.join(code)
bad = [(i, p) for i, c in enumerate(code) for p in ('/home/ubuntu', 'data/processed', 'enveda-' + 'wt', 'pip install --index', 'http://')
       if p in c]
assert not bad, ('NB に手元の path・internet の参照', bad)
print('NB', k, sha[:8], '| metadata ok (p128 と同じ Dataset 7・docker・internet off・GPU off) | smoke の run', mine)
EOF
done
for ds in p103-assets p103-pctier p103-pcl p103-own p121-a p125-c p128-c; do
  st=$(scripts/kg.sh datasets status kanekotakafumi/casmi26-$ds 2>&1 | tail -1)
  [ "$st" = ready ] || { echo "CHAIN_FAILED: casmi26-$ds が ready でない ($st)"; exit 3; }
done
echo "前提: 全部通過 (Dataset 7 本 ready)"

wait_kernel() {   # $1 = id → 終わりの status を echo
  local KID=$1 t0=$(date +%s) st
  while true; do
    sleep 60
    st=$(scripts/kg.sh kernels status $KID 2>&1 | tail -1); echo "$(date +%T) $st" >&2
    case "$st" in *COMPLETE*|*ERROR*|*error*|*CANCEL*) break;; esac
    [ $(( $(date +%s) - t0 )) -gt 3600 ] && { echo "TIMEOUT"; return; }
  done
  echo "$st"
}

for k in $KS; do
  KID=kanekotakafumi/casmi26-p131$k-src; PUSH=$D/kaggle_push/casmi26-p131$k-src; NBF=$PUSH/casmi26-p131$k.ipynb; E=$EV/$k; mkdir -p $E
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
  python3 - "$NBF" $E/pulled $k <<'EOF' || { echo "CHAIN_FAILED: pull した NB $k が手元と違う"; exit 10; }
import json, sys, glob
a = json.load(open(sys.argv[1])); nb = glob.glob(sys.argv[2] + '/*.ipynb'); assert len(nb) == 1, nb
b = json.load(open(nb[0])); m = json.load(open(sys.argv[2] + '/kernel-metadata.json'))
sa = [(c['cell_type'], ''.join(c['source'])) for c in a['cells']]; sb = [(c['cell_type'], ''.join(c['source'])) for c in b['cells']]
print('pulled cells', len(sb), 'local', len(sa), 'identical', sa == sb, '| dataset_sources', sorted(m.get('dataset_sources', [])), '| gpu', m.get('enable_gpu'), 'internet', m.get('enable_internet'), 'private', m.get('is_private'))
assert sa == sb
assert any(f"P128_KERNEL = '{sys.argv[3]}'" in s for _, s in sb)
assert any('P131_KEYS_SRC' in s for _, s in sb), 'pull した NB に PROP-131 の M1 が無い'
assert len(m.get('dataset_sources', [])) == 7 and 'kanekotakafumi/casmi26-p128-c' in m['dataset_sources']
EOF
  rm -rf $E/pulled/*.ipynb   # NB 本文は手元に同じ物がある (evidence には metadata と照合の log だけ)
  date '+%F %T' > $DONE/push_${k}_done.txt
  echo "$k: Web の URL https://www.kaggle.com/code/$KID"
done
echo "=== $(date '+%F %T') p131 push DONE"
