#!/usr/bin/env bash
# PROP-127 段 4 (p125_push_chain.sh の型、R4′ は除く): submission-p127-rule の登録の後に
#   (1) 前提: ledger に submission-p127-rule・p127-smoke の identity の summary が全部通過・NB の sha = make_nb の出力 = smoke の 9 run の nb_sha256・
#       kernel-metadata (id・gpu off・internet off・private・dataset_sources)・Dataset の木の MANIFEST の sha = dataset.json と中身の sha・__pycache__ 0
#   (2) Dataset casmi26-p127-c (新規、private、--dir-mode zip) を create → 一覧の path と size が手元と一致 → ready
#   (3) 置くだけの src (CPU のみ) casmi26-p127-src を push → CPU の版が cell 0 の GPU ガードで止まる → pull した NB の cell が手元と同じ・MANIFEST の sha を含む
# 提出・Web GPU はしない (ユーザー)。Kaggle 上のものは消さない。済んだ段は飛ばす (印 data/processed/p127/upload_c_done.txt・push_src_done.txt)
#   python3 scripts/attention.py claim p127-push --owner PROP-127
#   CASMI_OWNER=PROP-127 nohup scripts/notify_run.sh p127-push data/processed/p127/logs/push.log -- bash scripts/p127_push_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
D=$(realpath data)/processed
EVS=experiments/evidence/p127-smoke
EV=experiments/evidence/p127-web-check/upload; mkdir -p $EV
DONE=$D/p127
CT=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))['tree'])")
MSHA=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))['manifest_sha'])")
KID=kanekotakafumi/casmi26-p127-src
PUSH=$D/kaggle_push/casmi26-p127-src; NBF=$PUSH/casmi26-p127.ipynb

# ---- 前提
grep -q '"id": "submission-p127-rule"' experiments/ledger.jsonl || { echo "CHAIN_FAILED: submission-p127-rule が未登録"; exit 2; }
python3 - <<'EOF' || { echo "CHAIN_FAILED: smoke の identity の summary"; exit 2; }
import json
s = json.load(open('experiments/evidence/p127-smoke/identity.json'))['summary']
ks = ('G0', 'G1', 'G2', 'G3', 'sub', 'judge_rebuild', 'G2prime_other_zero', 'S1', 'S4', 'S5', 'T', 'm4_guard_same')
bad = [k for k in ks if s[k] is not True] + (['G4_over'] if s['G4_over'] else [])
print('identity summary', 'ok' if not bad else bad); assert not bad
EOF
python3 - "$NBF" "$KID" <<'EOF' || { echo "CHAIN_FAILED: NB の sha・metadata"; exit 2; }
import json, hashlib, sys, glob
nb, kid = sys.argv[1], sys.argv[2]
m = json.load(open('experiments/evidence/p127-smoke/make_nb.json'))
sha = hashlib.sha256(open(nb, 'rb').read()).hexdigest()
assert nb == m['out'] and sha == m['out_sha'], ('NB が make_nb の出力と違う', sha[:12], m['out_sha'][:12])
runs = sorted(glob.glob('data/processed/p127/smoke/*/run.json'))
rs = {r.split('/')[-2]: json.load(open(r))['nb_sha256'] for r in runs}
assert len(rs) == 9 and all(v == sha for v in rs.values()), ('smoke の run の NB の sha', rs)
md = json.load(open(nb.rsplit('/', 1)[0] + '/kernel-metadata.json'))
assert md['id'] == kid == m['kernel_id'] and md['enable_gpu'] is False and md['enable_internet'] is False and md['is_private'] is True, md
want = sorted('kanekotakafumi/' + x for x in 'casmi26-p103-own casmi26-p103-pcl casmi26-p103-pctier casmi26-p103-assets casmi26-p121-a casmi26-p125-c casmi26-p127-c'.split())
assert sorted(md['dataset_sources']) == want, md['dataset_sources']
print('NB', sha[:8], '= make_nb = smoke 9 run, metadata ok')
EOF
python3 - "$CT" "$MSHA" <<'EOF' || { echo "CHAIN_FAILED: Dataset の木"; exit 2; }
import json, hashlib, os, sys
T, msha = sys.argv[1], sys.argv[2]
assert hashlib.sha256(open(T + '/MANIFEST.json', 'rb').read()).hexdigest() == msha, 'MANIFEST の sha が dataset.json と違う'
fs = json.load(open(T + '/MANIFEST.json'))['files']
bad = [f for f, h in fs.items() if hashlib.sha256(open(os.path.join(T, f), 'rb').read()).hexdigest() != h]
loc = sorted(os.path.relpath(os.path.join(r, x), T) for r, _, xs in os.walk(T) for x in xs)
extra = sorted(set(loc) - set(fs) - {'MANIFEST.json', 'dataset-metadata.json'})
assert not bad and not extra, (bad, extra)
assert json.load(open(T + '/dataset-metadata.json'))['id'] == 'kanekotakafumi/casmi26-p127-c'
print('Dataset の木', msha[:8], 'file', len(fs), '中身の sha 一致')
EOF
n_pc=$(/usr/bin/find $CT -name __pycache__ | wc -l); [ "$n_pc" = 0 ] || { echo "CHAIN_FAILED: $CT に __pycache__ が $n_pc"; exit 2; }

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

upload $CT kanekotakafumi/casmi26-p127-c $DONE/upload_c_done.txt "--dir-mode zip"

# ---- src (CPU のみ、置くだけ)
E=$EV/src; mkdir -p $E
if [ -f $DONE/push_src_done.txt ]; then echo "skip push $KID (済み)"; else
  echo "=== $(date '+%F %T') push $KID (CPU のみ)"
  scripts/kg.sh kernels push -p $PUSH > $E/push.log 2>&1 || { cat $E/push.log; echo "CHAIN_FAILED: push src"; exit 5; }
  grep -v Warning $E/push.log
  st=$(wait_kernel $KID); [ "$st" = TIMEOUT ] && { echo "CHAIN_FAILED: CPU 版が 60 分で終わらない"; exit 6; }
  rm -rf $E/cpu_v; scripts/kg.sh kernels output $KID -p $E/cpu_v > $E/output.log 2>&1 || true
  L=$(ls $E/cpu_v/*.log 2>/dev/null | head -1)
  [ -n "$L" ] && python3 -c "import json;L=json.load(open('$L'));open('$E/cpu_v/kernel_log.txt','w').write(''.join(x.get('data','') for x in L))"
  case "$st" in
    *ERROR*) { grep -q "GPU が無い" $E/cpu_v/kernel_log.txt 2>/dev/null || { grep -q "No such file or directory: 'nvidia-smi'" $E/cpu_v/kernel_log.txt && grep -q "PROP-032 追加" $E/cpu_v/kernel_log.txt; }; } && echo "src: CPU 版は cell 0 の GPU ガードで止まった (期待どおり)" \
               || { echo "CHAIN_FAILED: ERROR だが GPU ガードの行が log に無い (要確認)"; exit 7; } ;;
    *) echo "CHAIN_FAILED: CPU 版が ERROR で止まらない ($st)"; exit 8;;
  esac
  rm -rf $E/pulled; scripts/kg.sh kernels pull $KID -p $E/pulled -m > $E/pull.log 2>&1 || { cat $E/pull.log; echo "CHAIN_FAILED: pull src"; exit 9; }
  python3 - "$NBF" $E/pulled "$MSHA" <<'EOF' || { echo "CHAIN_FAILED: pull した NB が手元と違う"; exit 10; }
import json, sys, glob, hashlib
a = json.load(open(sys.argv[1])); nb = glob.glob(sys.argv[2] + '/*.ipynb'); assert len(nb) == 1, nb
b = json.load(open(nb[0])); m = json.load(open(sys.argv[2] + '/kernel-metadata.json'))
sa = [(c['cell_type'], ''.join(c['source'])) for c in a['cells']]; sb = [(c['cell_type'], ''.join(c['source'])) for c in b['cells']]
src_sha = hashlib.sha256(json.dumps(sb, ensure_ascii=False).encode()).hexdigest()
print('pulled cells', len(sb), 'local', len(sa), 'identical', sa == sb, '| cell の文の sha', src_sha[:12], '| dataset_sources', sorted(m.get('dataset_sources', [])),
      '| gpu', m.get('enable_gpu'), 'internet', m.get('enable_internet'))
assert sa == sb
assert any(sys.argv[3] in s for _, s in sb), 'pull した NB に casmi26-p127-c の MANIFEST の sha が無い'
EOF
  rm -rf $E/pulled/*.ipynb   # NB の本体は git に入れない (data/processed/kaggle_push にある)
  date '+%F %T' > $DONE/push_src_done.txt
fi
echo "=== $(date '+%F %T') p127 push DONE (Web の URL: https://www.kaggle.com/code/$KID)"
