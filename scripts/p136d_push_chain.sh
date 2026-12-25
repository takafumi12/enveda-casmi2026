#!/usr/bin/env bash
# PROP-136 S3-6 の push (scripts/p137_push_chain.sh の写し): smoke (p136-smoke-d)・帯 (submission-p136d-rule) の登録の後に
#   (1) 前提: NB の sha = make_nb.json の out_sha (d 87bea85b) = smoke の run (visible・fault・mm2a_0・mm2a_1) の nb_sha256、
#       metadata (GPU off・internet off・private・Dataset 8 本 = p103 の 4 本 + p121-a・p125-c・casmi26-p136d-c・casmi26-p136-rs、docker image 等 = p130g と同じ)、
#       cell 0 の GPU ガード、NB に手元の path が無い、Dataset の木 = MANIFEST (93a7a3e6) の全 file の sha、__pycache__ 無し、既存の Dataset 7 本が ready
#   (2) Dataset kanekotakafumi/casmi26-p136d-c を datasets create (private、--dir-mode zip) → 一覧の path・size が手元と一致 → ds_wait
#   (3) 置くだけの src (CPU のみ) casmi26-p136d-src を push。CPU の版が cell 0 の GPU ガードで止まるのを確かめ、pull した NB を手元とセルの中身で照らす
# 提出・Web GPU はしない (ユーザー)。済んだ段は飛ばす (印 data/processed/p136/upload_d_done.txt・push_d_done.txt)
# P136D_CHECK_ONLY=1 なら前提の検査だけで終わる (Kaggle に書かない。submission-p136d-rule は問わない)
#   python3 scripts/attention.py claim p136-push-d --owner PROP-136
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-push-d data/processed/p136/logs/push_d.log -- bash scripts/p136d_push_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
D=$(realpath data)/processed
EVS=experiments/evidence/p136-smoke-d
EV=experiments/evidence/p136-web-d/upload; mkdir -p $EV
DONE=$D/p136
KP=$D/kaggle_push

# ---- 前提
NEED="p136-smoke-d"; [ "${P136D_CHECK_ONLY:-0}" = 1 ] || NEED="p136-smoke-d submission-p136d-rule"
for id in $NEED; do
  grep -q "\"id\": \"$id\"" experiments/ledger.jsonl || { echo "CHAIN_FAILED: $id が未登録"; exit 2; }
done
python3 - $D/p136/smoke_d $KP <<'EOF' || { echo "CHAIN_FAILED: NB の前提"; exit 2; }
import json, hashlib, sys, os
sm, kp = sys.argv[1:3]
m = json.load(open('experiments/evidence/p136-smoke-d/make_nb.json'))
ds = {v['x']: v for v in json.load(open('experiments/evidence/p136-smoke-d/dataset.json'))}
want_sha = {'d': '87bea85b2c81f43a'}
sha = {}
for x, k in m['kernels'].items():
    nb = k['out']; sha[x] = hashlib.sha256(open(nb, 'rb').read()).hexdigest()
    assert sha[x] == k['out_sha'] and sha[x].startswith(want_sha[x]), ('NB が make_nb の出力と違う', x, sha[x][:16])
    assert k['manifest_sha'] == ds[x]['manifest_sha'] and k['theta'] == ds[x]['theta'] and k['n_trees'] == ds[x]['n_trees'], ('make_nb と dataset.json が違う', x)
    md = json.load(open(nb.rsplit('/', 1)[0] + '/kernel-metadata.json'))
    assert md['id'] == 'kanekotakafumi/casmi26-p136d-src' == k['kernel_id'] and md['enable_gpu'] is False and md['enable_internet'] is False and md['is_private'] is True, md
    assert md['code_file'] == os.path.basename(nb), md['code_file']
    want = sorted('kanekotakafumi/' + y for y in f'casmi26-p103-own casmi26-p103-pcl casmi26-p103-pctier casmi26-p103-assets casmi26-p121-a casmi26-p125-c casmi26-p136d-c casmi26-p136-rs'.split())
    assert sorted(md['dataset_sources']) == want == sorted(k['dataset_sources']), md['dataset_sources']
    base = json.load(open(f'{kp}/casmi26-p130g-src/kernel-metadata.json'))
    for f in ('competition_sources', 'docker_image', 'kernel_sources', 'model_sources'):
        assert md[f] == base[f], ('p130g の metadata と違う', f, md[f], base[f])
    src = json.load(open(nb))
    code = [''.join(c['source']) for c in src['cells'] if c['cell_type'] == 'code']
    assert len(code) == 45, len(code)
    assert 'GPU が無い' in code[0] and '_os._exit(3)' in code[0], 'cell 0 に GPU ガードが無い'
    s = ''.join(code)
    assert "P128_KERNEL = 'g'" in s and 'P131_KEYS_SRC' in s and k['manifest_sha'] in s and repr(k['theta']) in s and f"{k['arm']}_s{{_s}}.txt" in s \
        and "casmi26-p136d-c/MANIFEST.json" in s and f"arm') == '{k['arm']}'" in s and f"current_iteration() == {k['n_trees']}" in s, ('NB の印 (kernel g・M1・MANIFEST・θ・腕の重み・木・Dataset) が足りない', x)
    bad = [(i, p) for i, c in enumerate(code) for p in ('/home/ubuntu', 'data/processed', 'enveda-' + 'wt', 'pip install --index', 'http://') if p in c]
    assert not bad, ('NB に手元の path・internet の参照', x, bad)
assert m['kernels']['d']['changed_vs_p130g'] == [9, 10, 11, 14, 15, 31, 39, 43, 44], ('p130g から変えた code セルが make_nb の記録と違う', m['kernels']['d']['changed_vs_p130g'])
assert all(not v['minus_vs_p136a'] or i == '31' for i, v in m['kernels']['d']['E2'].items()), 'E2 (engine 1 の 5 セルの α_d(R_s) からの差) が足し算だけでない'
runs = {r: json.load(open(f'{sm}/{r}/run.json'))['nb_sha256'] for r in os.listdir(sm) if os.path.exists(f'{sm}/{r}/run.json')}
need = {'visible', 'fault', 'mm2a_0', 'mm2a_1'}
assert set(runs) == need, ('smoke の区画が違う', sorted(set(runs) ^ need))
assert all(v == sha['d'] for r, v in runs.items()), ('smoke の run の NB が違う', {r: v[:8] for r, v in runs.items()})
print('NB d', sha['d'][:8], '| metadata ok (Dataset 8・docker = p130g・internet off・GPU off) | smoke の run', sorted(runs))
EOF
for X in d; do
  CT=$(python3 -c "import json;print({v['x']: v for v in json.load(open('$EVS/dataset.json'))}['$X']['tree'])")
  MSHA=$(python3 -c "import json;print({v['x']: v for v in json.load(open('$EVS/dataset.json'))}['$X']['manifest_sha'])")
  python3 - $CT $MSHA $X <<'EOF' || { echo "CHAIN_FAILED: Dataset の木 ($X) が MANIFEST と違う"; exit 2; }
import json, hashlib, os, sys
T, msha, x = sys.argv[1:4]
assert hashlib.sha256(open(T + '/MANIFEST.json', 'rb').read()).hexdigest() == msha
m = json.load(open(T + '/MANIFEST.json'))
loc = {os.path.relpath(os.path.join(r, f), T) for r, _, fs in os.walk(T) for f in fs} - {'MANIFEST.json', 'dataset-metadata.json'}
assert loc == set(m['files']), ('木と MANIFEST の file が違う', sorted(loc ^ set(m['files'])))
bad = [f for f, h in m['files'].items() if hashlib.sha256(open(T + '/' + f, 'rb').read()).hexdigest() != h]
assert not bad, bad
d = json.load(open(T + '/dataset-metadata.json')); assert d['id'] == 'kanekotakafumi/casmi26-p136d-c', d
print('Dataset', x, 'の木', len(loc), 'file の sha が MANIFEST', msha[:8], 'と一致')
EOF
  n_pc=$(/usr/bin/find $CT -name __pycache__ | wc -l); [ "$n_pc" = 0 ] || { echo "CHAIN_FAILED: $CT に __pycache__ が $n_pc"; exit 2; }
done
for ds in p103-assets p103-pctier p103-pcl p103-own p121-a p125-c p136-rs; do
  st=$(scripts/kg.sh datasets status kanekotakafumi/casmi26-$ds 2>&1 | tail -1)
  [ "$st" = ready ] || { echo "CHAIN_FAILED: casmi26-$ds が ready でない ($st)"; exit 3; }
done
echo "前提: 全部通過 (既存の Dataset 7 本 ready)"
[ "${P136D_CHECK_ONLY:-0}" = 1 ] && { echo "P136D_CHECK_ONLY: 前提の検査だけで終わる"; exit 0; }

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
    [ $(( $(date +%s) - t0 )) -gt $(( ${P136D_KWAIT_MIN:-60} * 60 )) ] && { echo "TIMEOUT"; return; }
  done
  echo "$st"
}

for X in d; do
  CT=$(python3 -c "import json;print({v['x']: v for v in json.load(open('$EVS/dataset.json'))}['$X']['tree'])")
  upload $CT kanekotakafumi/casmi26-p136d-c $DONE/upload_${X}_done.txt "--dir-mode zip"
done

# ---- src (CPU のみ、置くだけ)。CPU の版は cell 0 のガードで数分で止まる
for X in d; do
  KID=kanekotakafumi/casmi26-p136d-src; PUSH=$KP/casmi26-p136d-src; NBF=$PUSH/casmi26-p136d.ipynb
  MSHA=$(python3 -c "import json;print({v['x']: v for v in json.load(open('$EVS/dataset.json'))}['$X']['manifest_sha'])")
  E=$EV/src_$X; mkdir -p $E
  if [ -f $DONE/push_${X}_done.txt ]; then echo "skip push $KID (済み)"; continue; fi
  if grep -q "successfully pushed" $E/push.log 2>/dev/null; then   # 前の走りで push 済み (133 の 11-10 の型: CPU 版が QUEUED のまま時間切れ) → push し直さず待つ
    echo "=== $(date '+%F %T') $KID は push 済み ($(grep -o 'Kernel version [0-9]*' $E/push.log))、CPU 版の終わりを待つ"
  else
    echo "=== $(date '+%F %T') push $KID (CPU のみ)"
    scripts/kg.sh kernels push -p $PUSH > $E/push.log 2>&1 || { cat $E/push.log; echo "CHAIN_FAILED: push $X"; exit 5; }
    grep -v Warning $E/push.log
  fi
  st=$(wait_kernel $KID); [ "$st" = TIMEOUT ] && { echo "CHAIN_FAILED: CPU 版 ($X) が ${P136D_KWAIT_MIN:-60} 分で終わらない (QUEUED なら P136D_KWAIT_MIN を延ばして再走、push はし直さない)"; exit 6; }
  rm -rf $E/cpu_v; scripts/kg.sh kernels output $KID -p $E/cpu_v > $E/output.log 2>&1 || true
  L=$(ls $E/cpu_v/*.log 2>/dev/null | head -1)
  [ -n "$L" ] && python3 -c "import json;L=json.load(open('$L'));open('$E/cpu_v/kernel_log.txt','w').write(''.join(x.get('data','') for x in L))"
  case "$st" in
    *ERROR*) { grep -q "GPU が無い" $E/cpu_v/kernel_log.txt 2>/dev/null || { grep -q "No such file or directory: 'nvidia-smi'" $E/cpu_v/kernel_log.txt && grep -q "PROP-032 追加" $E/cpu_v/kernel_log.txt; }; } && echo "CPU 版 ($X) は cell 0 の GPU ガードで止まった (期待どおり)" \
               || { echo "CHAIN_FAILED: ERROR だが GPU ガードの行が log に無い ($X、要確認)"; exit 7; } ;;
    *) echo "CHAIN_FAILED: CPU 版 ($X) が ERROR で止まらない ($st)"; exit 8;;
  esac
  rm -rf $E/pulled; scripts/kg.sh kernels pull $KID -p $E/pulled -m > $E/pull.log 2>&1 || { cat $E/pull.log; echo "CHAIN_FAILED: pull $X"; exit 9; }
  python3 - "$NBF" $E/pulled "$MSHA" "$X" <<'EOF' || { echo "CHAIN_FAILED: pull した NB ($X) が手元と違う"; exit 10; }
import json, sys, glob
a = json.load(open(sys.argv[1])); nb = glob.glob(sys.argv[2] + '/*.ipynb'); assert len(nb) == 1, nb
b = json.load(open(nb[0])); m = json.load(open(sys.argv[2] + '/kernel-metadata.json')); x = sys.argv[4]
sa = [(c['cell_type'], ''.join(c['source'])) for c in a['cells']]; sb = [(c['cell_type'], ''.join(c['source'])) for c in b['cells']]
print('pulled cells', len(sb), 'local', len(sa), 'identical', sa == sb, '| dataset_sources', sorted(m.get('dataset_sources', [])), '| gpu', m.get('enable_gpu'), 'internet', m.get('enable_internet'), 'private', m.get('is_private'))
assert sa == sb
assert any(sys.argv[3] in s for _, s in sb), 'pull した NB に casmi26-p136d-c の MANIFEST の sha が無い'
assert any('P131_KEYS_SRC' in s for _, s in sb), 'pull した NB に PROP-131 の M1 が無い'
assert len(m.get('dataset_sources', [])) == 8 and 'kanekotakafumi/casmi26-p136d-c' in m['dataset_sources']
EOF
  rm -rf $E/pulled/*.ipynb   # NB 本文は手元に同じ物がある (evidence には metadata と照合の log だけ)
  date '+%F %T' > $DONE/push_${X}_done.txt
  scripts/kg.sh kernels status $KID 2>&1 | tail -1
done
echo "=== $(date '+%F %T') p136d push DONE (Web の URL: https://www.kaggle.com/code/kanekotakafumi/casmi26-p136d-src)"
