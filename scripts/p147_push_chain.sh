#!/usr/bin/env bash
# PROP-147 段 4 の push (scripts/p136d_push_chain.sh の Dataset 作成つきの型を 3 Dataset × 5 kernel に)。smoke の後段 (p147-smoke-post、addendum
# p147-rule-smk-a の規則 1〜4) と ledger p147-smoke の登録の後に:
#   (1) 前提: 欄ごとに NB の sha = make_nb.json の out_sha = smoke の 4 区画 (visible・fault・mm2a_0・mm2a_1) の nb_sha256、smoke の後段の
#       mismatch_cause.json・final.json が在り pass、cross.json が pass、metadata (GPU off・internet off・private・Dataset 8 本・docker 等 = p136d-src)、
#       cell 0 の GPU ガード、NB に手元の path が無い、Dataset の木 = MANIFEST の全 file の sha、__pycache__ 無し、既存の Dataset 8 本が ready
#   (2) Dataset 3 つ (casmi26-p147b2-c・p147b3n-c・p147b3c-c) を datasets create (private、--dir-mode zip) → 一覧の path・size が手元と一致 → ds_wait
#   (3) 置くだけの src (CPU のみ) 5 本を push。CPU の版が cell 0 の GPU ガードで止まるのを確かめ、pull した NB を手元とセルの中身で照らす
# 提出・Web GPU はしない (ユーザー)。済んだ段は飛ばす (印 data/processed/p147/push/{upload,push}_<名>_done.txt)
# P147_CHECK_ONLY=1 なら前提の検査だけで終わる (Kaggle に書かない)
#   python3 scripts/attention.py claim p147-push --owner PROP-147
#   CASMI_OWNER=PROP-147 nohup scripts/notify_run.sh p147-push data/processed/p147/logs/push.log -- bash scripts/p147_push_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
D=$(realpath data)/processed
EVS=experiments/evidence/p147-smoke
EV=experiments/evidence/p147-web/upload; mkdir -p $EV
DONE=$D/p147/push; mkdir -p $DONE
KP=$D/kaggle_push
KS="p147b2 p147b2o p147b3n p147b3c p147ap"
DSS="casmi26-p147b2-c casmi26-p147b3n-c casmi26-p147b3c-c"

# ---- 前提
grep -q '"id": "p147-smoke"' experiments/ledger.jsonl || { echo "CHAIN_FAILED: p147-smoke が未登録"; exit 2; }
python3 - $D/p147/smoke $KP <<'EOF' || { echo "CHAIN_FAILED: NB の前提"; exit 2; }
import json, hashlib, sys, os
sm, kp = sys.argv[1:3]
m = json.load(open('experiments/evidence/p147-smoke/make_nb.json'))['kernels']
ds = {v['name']: v for v in json.load(open('experiments/evidence/p147-s4/dataset.json'))}
base = json.load(open(f'{kp}/casmi26-p136d-src/kernel-metadata.json'))
cross = json.load(open('experiments/evidence/p147-smoke/cross.json'))
assert all(cross['pass_'].values()), ('cross が通っていない', cross['pass_'])
for x, k in m.items():
    nb = k['out']; sha = hashlib.sha256(open(nb, 'rb').read()).hexdigest()
    assert sha == k['out_sha'], ('NB が make_nb の出力と違う', x, sha[:16])
    if k['manifest_sha']:
        assert k['manifest_sha'] == ds[k['dataset']]['manifest_sha'] and k['theta'] == ds[k['dataset']]['theta'], ('make_nb と dataset.json が違う', x)
    md = json.load(open(os.path.join(os.path.dirname(nb), 'kernel-metadata.json')))
    assert md['id'] == k['kernel_id'] == f'kanekotakafumi/casmi26-{x}-src' and md['enable_gpu'] is False and md['enable_internet'] is False and md['is_private'] is True, md
    assert md['code_file'] == os.path.basename(nb), md['code_file']
    want = sorted(base['dataset_sources'][:]) if x == 'p147ap' else sorted(s.replace('casmi26-p136d-c', k['dataset']) for s in base['dataset_sources'])
    assert sorted(md['dataset_sources']) == want and len(want) == 8, ('Dataset が違う', x, md['dataset_sources'])
    for f in ('competition_sources', 'docker_image', 'kernel_sources', 'model_sources'):
        assert md[f] == base[f], ('p136d-src の metadata と違う', x, f)
    src = json.load(open(nb))
    code = [''.join(c['source']) for c in src['cells'] if c['cell_type'] == 'code']
    assert 'GPU が無い' in code[0] and '_os._exit(3)' in code[0], ('cell 0 に GPU ガードが無い', x)
    s = ''.join(code)
    assert f"P128_KERNEL = '{k['kernel']}'" in s and repr(k['theta']) in s and f"{k['dataset']}/MANIFEST.json" in s, ('NB の印 (kernel・θ・Dataset) が足りない', x)
    if k['manifest_sha']:
        assert k['manifest_sha'] in s and f"{k['arm']}_s{{_s}}.txt" in s, ('NB の印 (MANIFEST・腕の重み) が足りない', x)
    bad = [(i, p) for i, c in enumerate(code) for p in ('/home/ubuntu', 'data/processed', 'enveda-' + 'wt', 'pip install --index', 'http://') if p in c]
    assert not bad, ('NB に手元の path・internet の参照', x, bad)
    runs = {r: json.load(open(f'{sm}/{x}/{r}/run.json'))['nb_sha256'] for r in os.listdir(f'{sm}/{x}') if os.path.exists(f'{sm}/{x}/{r}/run.json')}
    need = {'visible', 'fault', 'mm2a_0', 'mm2a_1'}
    assert set(runs) == need and all(v == sha for v in runs.values()), ('smoke の run の区画か NB が違う', x, {r: v[:8] for r, v in runs.items()})
    mc = json.load(open(f'experiments/evidence/p147-smoke/{x}/mismatch_cause.json'))
    assert mc['pass_'] is True and os.path.isfile(f'experiments/evidence/p147-smoke/{x}/final.json'), ('smoke の後段 (規則 1〜3・final) が無いか通っていない', x)
    print(x, 'NB', sha[:8], '| metadata ok | smoke の run', sorted(runs), '| 規則 1〜3 pass')
EOF
for N in $DSS; do
  CT=$(python3 -c "import json;print({v['name']: v for v in json.load(open('experiments/evidence/p147-s4/dataset.json'))}['$N']['tree'])")
  MSHA=$(python3 -c "import json;print({v['name']: v for v in json.load(open('experiments/evidence/p147-s4/dataset.json'))}['$N']['manifest_sha'])")
  python3 - $CT $MSHA $N <<'EOF' || { echo "CHAIN_FAILED: Dataset の木 ($N) が MANIFEST と違う"; exit 2; }
import json, hashlib, os, sys
T, msha, n = sys.argv[1:4]
assert hashlib.sha256(open(T + '/MANIFEST.json', 'rb').read()).hexdigest() == msha
m = json.load(open(T + '/MANIFEST.json'))
loc = {os.path.relpath(os.path.join(r, f), T) for r, _, fs in os.walk(T) for f in fs} - {'MANIFEST.json', 'dataset-metadata.json'}
assert loc == set(m['files']), ('木と MANIFEST の file が違う', sorted(loc ^ set(m['files'])))
bad = [f for f, h in m['files'].items() if hashlib.sha256(open(T + '/' + f, 'rb').read()).hexdigest() != h]
assert not bad, bad
d = json.load(open(T + '/dataset-metadata.json')); assert d['id'] == 'kanekotakafumi/' + n, d
print('Dataset', n, 'の木', len(loc), 'file の sha が MANIFEST', msha[:8], 'と一致')
EOF
  n_pc=$(/usr/bin/find $CT -name __pycache__ | wc -l); [ "$n_pc" = 0 ] || { echo "CHAIN_FAILED: $CT に __pycache__ が $n_pc"; exit 2; }
done
for ds in p103-assets p103-pctier p103-pcl p103-own p121-a p125-c p136-rs p136d-c; do
  st=$(scripts/kg.sh datasets status kanekotakafumi/casmi26-$ds 2>&1 | tail -1)
  [ "$st" = ready ] || { echo "CHAIN_FAILED: casmi26-$ds が ready でない ($st)"; exit 3; }
done
echo "前提: 全部通過 (既存の Dataset 8 本 ready)"
[ "${P147_CHECK_ONLY:-0}" = 1 ] && { echo "P147_CHECK_ONLY: 前提の検査だけで終わる"; exit 0; }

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
    [ $(( $(date +%s) - t0 )) -gt $(( ${P147_KWAIT_MIN:-60} * 60 )) ] && { echo "TIMEOUT"; return; }
  done
  echo "$st"
}

for N in $DSS; do
  CT=$(python3 -c "import json;print({v['name']: v for v in json.load(open('experiments/evidence/p147-s4/dataset.json'))}['$N']['tree'])")
  upload $CT kanekotakafumi/$N $DONE/upload_${N}_done.txt "--dir-mode zip"
done

# ---- src (CPU のみ、置くだけ)。CPU の版は cell 0 のガードで数分で止まる
for X in $KS; do
  KID=kanekotakafumi/casmi26-$X-src; PUSH=$KP/casmi26-$X-src; NBF=$PUSH/casmi26-$X.ipynb
  DSN=$(python3 -c "import json;print(json.load(open('$EVS/make_nb.json'))['kernels']['$X']['dataset'])")
  E=$EV/src_$X; mkdir -p $E
  if [ -f $DONE/push_${X}_done.txt ]; then echo "skip push $KID (済み)"; continue; fi
  if grep -q "successfully pushed" $E/push.log 2>/dev/null; then
    echo "=== $(date '+%F %T') $KID は push 済み ($(grep -o 'Kernel version [0-9]*' $E/push.log))、CPU 版の終わりを待つ"
  else
    echo "=== $(date '+%F %T') push $KID (CPU のみ)"
    scripts/kg.sh kernels push -p $PUSH > $E/push.log 2>&1 || { cat $E/push.log; echo "CHAIN_FAILED: push $X"; exit 5; }
    grep -v Warning $E/push.log
  fi
  st=$(wait_kernel $KID); [ "$st" = TIMEOUT ] && { echo "CHAIN_FAILED: CPU 版 ($X) が ${P147_KWAIT_MIN:-60} 分で終わらない (QUEUED なら P147_KWAIT_MIN を延ばして再走、push はし直さない)"; exit 6; }
  rm -rf $E/cpu_v; scripts/kg.sh kernels output $KID -p $E/cpu_v > $E/output.log 2>&1 || true
  L=$(ls $E/cpu_v/*.log 2>/dev/null | head -1)
  [ -n "$L" ] && python3 -c "import json;L=json.load(open('$L'));open('$E/cpu_v/kernel_log.txt','w').write(''.join(x.get('data','') for x in L))"
  case "$st" in
    *ERROR*) { grep -q "GPU が無い" $E/cpu_v/kernel_log.txt 2>/dev/null || { grep -q "No such file or directory: 'nvidia-smi'" $E/cpu_v/kernel_log.txt && grep -q "PROP-032 追加" $E/cpu_v/kernel_log.txt; }; } && echo "CPU 版 ($X) は cell 0 の GPU ガードで止まった (期待どおり)" \
               || { echo "CHAIN_FAILED: ERROR だが GPU ガードの行が log に無い ($X、要確認)"; exit 7; } ;;
    *) echo "CHAIN_FAILED: CPU 版 ($X) が ERROR で止まらない ($st)"; exit 8;;
  esac
  rm -rf $E/pulled; scripts/kg.sh kernels pull $KID -p $E/pulled -m > $E/pull.log 2>&1 || { cat $E/pull.log; echo "CHAIN_FAILED: pull $X"; exit 9; }
  python3 - "$NBF" $E/pulled "$DSN" <<'EOF' || { echo "CHAIN_FAILED: pull した NB ($X) が手元と違う"; exit 10; }
import json, sys, glob
a = json.load(open(sys.argv[1])); nb = glob.glob(sys.argv[2] + '/*.ipynb'); assert len(nb) == 1, nb
b = json.load(open(nb[0])); m = json.load(open(sys.argv[2] + '/kernel-metadata.json'))
sa = [(c['cell_type'], ''.join(c['source'])) for c in a['cells']]; sb = [(c['cell_type'], ''.join(c['source'])) for c in b['cells']]
print('pulled cells', len(sb), 'local', len(sa), 'identical', sa == sb, '| dataset_sources', sorted(m.get('dataset_sources', [])), '| gpu', m.get('enable_gpu'), 'internet', m.get('enable_internet'), 'private', m.get('is_private'))
assert sa == sb
assert len(m.get('dataset_sources', [])) == 8 and 'kanekotakafumi/' + sys.argv[3] in m['dataset_sources']
EOF
  rm -rf $E/pulled/*.ipynb
  date '+%F %T' > $DONE/push_${X}_done.txt
  scripts/kg.sh kernels status $KID 2>&1 | tail -1
done
echo "=== $(date '+%F %T') p147 push DONE (Web の URL: $(for X in $KS; do printf 'https://www.kaggle.com/code/kanekotakafumi/casmi26-%s-src ' $X; done))"
