#!/usr/bin/env bash
# PROP-130 段階 ④ (scripts/p129_push_chain.sh (prop/129-relxrank 15db19e5) の写し): smoke (p130-smoke)・帯 (submission-p130-rule) の登録の後に
#   (1) 前提: NB の sha = make_nb.json の out_sha (19cb8a76) = smoke の全 run (8) の run.json の nb_sha256、metadata (GPU off・internet off・
#       private・Dataset 7 本 = p103 の 4 本 + p121-a・p125-c・casmi26-p130-c、docker image 等 = p128g と同じ)、cell 0 の GPU ガード、
#       NB に手元の path が無い、Dataset の木 = MANIFEST (5a82828f) の全 file の sha、__pycache__ 無し、既存の Dataset 6 本が ready
#   (2) Dataset kanekotakafumi/casmi26-p130-c を datasets create (private、--dir-mode zip) → 一覧の path・size が手元と一致 → ds_wait
#   (3) 置くだけの src (CPU のみ) casmi26-p130g-src を push。CPU の版が cell 0 の GPU ガードで止まるのを確かめ、pull した NB を手元とセルの中身で照らす
# 提出・Web GPU はしない (ユーザー)。済んだ段は飛ばす (印 data/processed/p130/upload_c_done.txt・push_src_done.txt)
# P130_CHECK_ONLY=1 なら前提の検査だけで終わる (Kaggle に書かない)
#   python3 scripts/attention.py claim p130-push --owner PROP-130
#   CASMI_OWNER=PROP-130 nohup scripts/notify_run.sh p130-push data/processed/p130/logs/push.log -- bash scripts/p130_push_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
D=$(realpath data)/processed
EVS=experiments/evidence/p130-smoke
EV=experiments/evidence/p130-web-check/upload; mkdir -p $EV
DONE=$D/p130
CT=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))['tree'])")
MSHA=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))['manifest_sha'])")
[ "$MSHA" = 5a82828f856bc6fc29d16df47b43e56e5a0a8e4e6a396b0c1b444105f03de157 ] || { echo "CHAIN_FAILED: dataset.json の MANIFEST が 5a82828f でない"; exit 2; }
KID=kanekotakafumi/casmi26-p130g-src; PUSH=$D/kaggle_push/casmi26-p130g-src; NBF=$PUSH/casmi26-p130g.ipynb

# ---- 前提
for id in p130-smoke submission-p130-rule; do
  grep -q "\"id\": \"$id\"" experiments/ledger.jsonl || { echo "CHAIN_FAILED: $id が未登録"; exit 2; }
done
python3 - $D/p130/smoke $D/kaggle_push <<'EOF' || { echo "CHAIN_FAILED: NB の前提"; exit 2; }
import json, hashlib, sys, os
sm, kp = sys.argv[1:3]
m = json.load(open('experiments/evidence/p130-smoke/make_nb.json'))
nb = m['out']; sha = hashlib.sha256(open(nb, 'rb').read()).hexdigest()
assert sha == m['out_sha'] and sha.startswith('19cb8a7662b47482'), ('NB が make_nb の出力と違う', sha[:16], m['out_sha'][:16])
runs = {r: json.load(open(f'{sm}/{r}/run.json'))['nb_sha256'] for r in os.listdir(sm) if os.path.exists(f'{sm}/{r}/run.json')}
assert len(runs) == 8 and all(s == sha for s in runs.values()), ('smoke の run の NB が違う', runs)
md = json.load(open(nb.rsplit('/', 1)[0] + '/kernel-metadata.json'))
assert md['id'] == 'kanekotakafumi/casmi26-p130g-src' == m['kernel_id'] and md['enable_gpu'] is False and md['enable_internet'] is False and md['is_private'] is True, md
assert md['code_file'] == os.path.basename(nb), md['code_file']
want = sorted('kanekotakafumi/' + x for x in 'casmi26-p103-own casmi26-p103-pcl casmi26-p103-pctier casmi26-p103-assets casmi26-p121-a casmi26-p125-c casmi26-p130-c'.split())
assert sorted(md['dataset_sources']) == want == sorted(m['dataset_sources']), md['dataset_sources']
base = json.load(open(f'{kp}/casmi26-p128g-src/kernel-metadata.json'))
for f in ('competition_sources', 'docker_image', 'kernel_sources', 'model_sources'):
    assert md[f] == base[f], ('p128g の metadata と違う', f, md[f], base[f])
src = json.load(open(nb))
code = [''.join(c['source']) for c in src['cells'] if c['cell_type'] == 'code']
assert len(code) == 45 == m['n_code'], len(code)
assert 'GPU が無い' in code[0] and '_os._exit(3)' in code[0], 'cell 0 に GPU ガードが無い'
s = ''.join(code)
assert "P128_KERNEL = 'g'" in s and 'P131_KEYS_SRC' in s and m['manifest_sha'] in s and repr(m['theta']) in s and 'delta_J_s' in s and "casmi26-p130-c/MANIFEST.json" in s, 'NB の印 (kernel g・M1・MANIFEST・θ・δ_J の重み・Dataset) が足りない'
bad = [(i, p) for i, c in enumerate(code) for p in ('/home/ubuntu', 'data/processed', 'enveda-' + 'wt', 'pip install --index', 'http://') if p in c]
assert not bad, ('NB に手元の path・internet の参照', bad)
print('NB', sha[:8], '| metadata ok (Dataset 7・docker = p128g・internet off・GPU off) | smoke の run', sorted(runs))
EOF
python3 - $CT $MSHA <<'EOF' || { echo "CHAIN_FAILED: Dataset の木が MANIFEST と違う"; exit 2; }
import json, hashlib, os, sys
T, msha = sys.argv[1], sys.argv[2]
assert hashlib.sha256(open(T + '/MANIFEST.json', 'rb').read()).hexdigest() == msha
m = json.load(open(T + '/MANIFEST.json'))
loc = {os.path.relpath(os.path.join(r, x), T) for r, _, fs in os.walk(T) for x in fs} - {'MANIFEST.json', 'dataset-metadata.json'}
assert loc == set(m['files']), ('木と MANIFEST の file が違う', sorted(loc ^ set(m['files'])))
bad = [f for f, h in m['files'].items() if hashlib.sha256(open(T + '/' + f, 'rb').read()).hexdigest() != h]
assert not bad, bad
d = json.load(open(T + '/dataset-metadata.json')); assert d['id'] == 'kanekotakafumi/casmi26-p130-c', d
print('Dataset の木', len(loc), 'file の sha が MANIFEST', msha[:8], 'と一致')
EOF
n_pc=$(/usr/bin/find $CT -name __pycache__ | wc -l); [ "$n_pc" = 0 ] || { echo "CHAIN_FAILED: $CT に __pycache__ が $n_pc"; exit 2; }
for ds in p103-assets p103-pctier p103-pcl p103-own p121-a p125-c; do
  st=$(scripts/kg.sh datasets status kanekotakafumi/casmi26-$ds 2>&1 | tail -1)
  [ "$st" = ready ] || { echo "CHAIN_FAILED: casmi26-$ds が ready でない ($st)"; exit 3; }
done
echo "前提: 全部通過 (既存の Dataset 6 本 ready)"
[ "${P130_CHECK_ONLY:-0}" = 1 ] && { echo "P130_CHECK_ONLY: 前提の検査だけで終わる"; exit 0; }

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
    sleep 60
    st=$(scripts/kg.sh kernels status $KID 2>&1 | tail -1); echo "$(date +%T) $st" >&2
    case "$st" in *COMPLETE*|*ERROR*|*error*|*CANCEL*) break;; esac
    [ $(( $(date +%s) - t0 )) -gt 3600 ] && { echo "TIMEOUT"; return; }
  done
  echo "$st"
}

upload $CT kanekotakafumi/casmi26-p130-c $DONE/upload_c_done.txt "--dir-mode zip"

# ---- src (CPU のみ、置くだけ)
E=$EV/src; mkdir -p $E
if [ -f $DONE/push_src_done.txt ]; then echo "skip push $KID (済み)"; else
  echo "=== $(date '+%F %T') push $KID (CPU のみ)"
  scripts/kg.sh kernels push -p $PUSH > $E/push.log 2>&1 || { cat $E/push.log; echo "CHAIN_FAILED: push"; exit 5; }
  grep -v Warning $E/push.log
  st=$(wait_kernel $KID); [ "$st" = TIMEOUT ] && { echo "CHAIN_FAILED: CPU 版が 60 分で終わらない"; exit 6; }
  rm -rf $E/cpu_v; scripts/kg.sh kernels output $KID -p $E/cpu_v > $E/output.log 2>&1 || true
  L=$(ls $E/cpu_v/*.log 2>/dev/null | head -1)
  [ -n "$L" ] && python3 -c "import json;L=json.load(open('$L'));open('$E/cpu_v/kernel_log.txt','w').write(''.join(x.get('data','') for x in L))"
  case "$st" in
    *ERROR*) { grep -q "GPU が無い" $E/cpu_v/kernel_log.txt 2>/dev/null || { grep -q "No such file or directory: 'nvidia-smi'" $E/cpu_v/kernel_log.txt && grep -q "PROP-032 追加" $E/cpu_v/kernel_log.txt; }; } && echo "CPU 版は cell 0 の GPU ガードで止まった (期待どおり)" \
               || { echo "CHAIN_FAILED: ERROR だが GPU ガードの行が log に無い (要確認)"; exit 7; } ;;
    *) echo "CHAIN_FAILED: CPU 版が ERROR で止まらない ($st)"; exit 8;;
  esac
  rm -rf $E/pulled; scripts/kg.sh kernels pull $KID -p $E/pulled -m > $E/pull.log 2>&1 || { cat $E/pull.log; echo "CHAIN_FAILED: pull"; exit 9; }
  python3 - "$NBF" $E/pulled "$MSHA" <<'EOF' || { echo "CHAIN_FAILED: pull した NB が手元と違う"; exit 10; }
import json, sys, glob
a = json.load(open(sys.argv[1])); nb = glob.glob(sys.argv[2] + '/*.ipynb'); assert len(nb) == 1, nb
b = json.load(open(nb[0])); m = json.load(open(sys.argv[2] + '/kernel-metadata.json'))
sa = [(c['cell_type'], ''.join(c['source'])) for c in a['cells']]; sb = [(c['cell_type'], ''.join(c['source'])) for c in b['cells']]
print('pulled cells', len(sb), 'local', len(sa), 'identical', sa == sb, '| dataset_sources', sorted(m.get('dataset_sources', [])), '| gpu', m.get('enable_gpu'), 'internet', m.get('enable_internet'), 'private', m.get('is_private'))
assert sa == sb
assert any(sys.argv[3] in s for _, s in sb), 'pull した NB に casmi26-p130-c の MANIFEST の sha が無い'
assert any('P131_KEYS_SRC' in s for _, s in sb), 'pull した NB に PROP-131 の M1 が無い'
assert len(m.get('dataset_sources', [])) == 7 and 'kanekotakafumi/casmi26-p130-c' in m['dataset_sources']
EOF
  rm -rf $E/pulled/*.ipynb   # NB 本文は手元に同じ物がある (evidence には metadata と照合の log だけ)
  date '+%F %T' > $DONE/push_src_done.txt
fi
scripts/kg.sh kernels status $KID 2>&1 | tail -1
echo "=== $(date '+%F %T') p130 push DONE (Web の URL: https://www.kaggle.com/code/$KID)"
