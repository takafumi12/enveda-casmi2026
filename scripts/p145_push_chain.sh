#!/usr/bin/env bash
# PROP-145 の push (scripts/p143_push_chain.sh の写し、Dataset の作成は無い): smoke (p145-smoke)・帯 (submission-p145-rule) の登録の後に
#   (1) 前提: NB の sha = make_nb.json の out_sha = smoke の run (visible・fault・mm2a_0・mm2a_1) の nb_sha256、
#       metadata (GPU off・internet off・private・Dataset 8 本 = PROP-143 の NB と同じ、docker image 等 = p130g と同じ)、cell 0 の GPU ガード、
#       NB に手元の path が無い、off の印 (P145_W・θ_off・pop0) が在る、Dataset casmi26-p143-c の木 = MANIFEST (759fe9eb)、Kaggle の Dataset 8 本が ready
#   (2) 置くだけの src (CPU のみ) casmi26-p145-src を push。CPU の版が cell 0 の GPU ガードで止まるのを確かめ、pull した NB を手元とセルの中身で照らす
# 提出・Web GPU はしない (ユーザー)。済んだ段は飛ばす (印 data/processed/p145/push_done.txt)
# P145_CHECK_ONLY=1 なら前提の検査だけで終わる (Kaggle に書かない。submission-p145-rule は問わない、casmi26-p143-c が ready でなければ警告だけ)
# P145_PRE_SMOKE=1 (CHECK_ONLY と併せて) なら smoke の ledger と run の照合も飛ばす (smoke の前に NB と metadata だけ確かめる)
#   python3 scripts/attention.py claim p145-push --owner PROP-145
#   CASMI_OWNER=PROP-145 nohup scripts/notify_run.sh p145-push data/processed/p145/logs/push.log -- bash scripts/p145_push_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
D=$(realpath data)/processed
EVS=experiments/evidence/p145-smoke
EV=experiments/evidence/p145-web/upload; mkdir -p $EV
DONE=$D/p145; mkdir -p $DONE
KP=$D/kaggle_push
CHK=${P145_CHECK_ONLY:-0}; PRE=${P145_PRE_SMOKE:-0}
[ "$PRE" = 1 ] && [ "$CHK" != 1 ] && { echo "CHAIN_FAILED: P145_PRE_SMOKE は P145_CHECK_ONLY=1 と併せてだけ使う"; exit 2; }

# ---- 前提
NEED="p145-smoke"; [ "$CHK" = 1 ] || NEED="p145-smoke submission-p145-rule"; [ "$PRE" = 1 ] && NEED=""
for id in $NEED; do
  grep -q "\"id\": \"$id\"" experiments/ledger.jsonl || { echo "CHAIN_FAILED: $id が未登録"; exit 2; }
done
python3 - $D/p145/smoke $KP $PRE <<'EOF' || { echo "CHAIN_FAILED: NB の前提"; exit 2; }
import json, hashlib, sys, os
sm, kp, pre = sys.argv[1], sys.argv[2], sys.argv[3] == '1'
m = json.load(open('experiments/evidence/p145-smoke/make_nb.json'))
ds = json.load(open('experiments/evidence/p145-smoke/dataset.json'))[0]
th = json.load(open('experiments/evidence/p145-smoke/nb_theta.json'))['choice']['theta']
nb = m['out']; sha = hashlib.sha256(open(nb, 'rb').read()).hexdigest()
assert sha == m['out_sha'], ('NB が make_nb の出力と違う', sha[:16])
assert m['manifest_sha'] == ds['manifest_sha'] and m['theta'] == th == ds['theta_nb'], ('make_nb・dataset.json・nb_theta.json の θ・MANIFEST が違う')
md = json.load(open(nb.rsplit('/', 1)[0] + '/kernel-metadata.json'))
assert md['id'] == 'kanekotakafumi/casmi26-p145-src' == m['kernel_id'] and md['enable_gpu'] is False and md['enable_internet'] is False and md['is_private'] is True, md
assert md['code_file'] == os.path.basename(nb), md['code_file']
want = sorted('kanekotakafumi/' + y for y in 'casmi26-p103-own casmi26-p103-pcl casmi26-p103-pctier casmi26-p103-assets casmi26-p121-a casmi26-p125-c casmi26-p143-c casmi26-p136-rs'.split())
assert sorted(md['dataset_sources']) == want == sorted(m['dataset_sources']), md['dataset_sources']
m143 = json.load(open(f'{kp}/casmi26-p143-src/kernel-metadata.json'))
assert sorted(m143['dataset_sources']) == want, '143 の NB と Dataset が違う'
base = json.load(open(f'{kp}/casmi26-p130g-src/kernel-metadata.json'))
for f in ('competition_sources', 'docker_image', 'kernel_sources', 'model_sources'):
    assert md[f] == base[f], ('p130g の metadata と違う', f, md[f], base[f])
src = json.load(open(nb))
code = [''.join(c['source']) for c in src['cells'] if c['cell_type'] == 'code']
assert len(code) == 45, len(code)
assert 'GPU が無い' in code[0] and '_os._exit(3)' in code[0], 'cell 0 に GPU ガードが無い'
s = ''.join(code)
assert "P128_KERNEL = 'g'" in s and 'P131_KEYS_SRC' in s and m['manifest_sha'] in s and "casmi26-p143-c/MANIFEST.json" in s \
    and f'P145_W, P145_THETA, P145_THETA_C = 0.15, {th!r}, P128_THETA_ON' in s and 'P128_THETA_ON = P145_THETA' in s \
    and "_ct128['pop0'] = _p0145" in s and f'P128_THETA_ON == {th!r}' in s, 'NB の印 (kernel g・M1・MANIFEST・off の w・θ_off・pop0) が足りない'
bad = [(i, p) for i, c in enumerate(code) for p in ('/home/ubuntu', 'data/processed', 'enveda-' + 'wt', 'pip install --index', 'http://') if p in c]
assert not bad, ('NB に手元の path・internet の参照', bad)
assert m['changed_cells'] == [1, 21, 51, 55], ('143 の NB から変えたセルが make_nb の記録と違う', m['changed_cells'])
assert m['base_sha'].startswith('803b9f03'), m['base_sha']
if not pre:
    runs = {r: json.load(open(f'{sm}/{r}/run.json'))['nb_sha256'] for r in os.listdir(sm) if os.path.exists(f'{sm}/{r}/run.json')}
    need = {'visible', 'fault', 'mm2a_0', 'mm2a_1'}
    assert set(runs) == need, ('smoke の区画が違う', sorted(set(runs) ^ need))
    assert all(v == sha for r, v in runs.items()), ('smoke の run の NB が違う', {r: v[:8] for r, v in runs.items()})
    sf = json.load(open('experiments/evidence/p145-smoke/smoke_final.json'))
    assert sf['pass_']['health'] and sf['pass_']['theta'], ('smoke_final の health・θ が通っていない', sf['pass_'])
    if not sf['pass_']['identity_vs_143']:
        # 11-14 ユーザー決定 (判断メモ版 3 の B): identity は上流の run ごとの揺れの分子を除いて読む (mismatch_cause.json)。
        # 除いた残りで |差| > 1e-3 の行は区画ごとに ≤ 1 (mm2a_0 の GLACIER の GPU の揺れ 1 行)、最大 ≤ 0.005。ledger p145-smoke に例外の記録が要る
        mc = json.load(open('experiments/evidence/p145-smoke/mismatch_cause.json'))['identity_by_upstream']
        assert set(mc) == {'visible', 'mm2a_0', 'mm2a_1'}, sorted(mc)
        assert all(v['clean_bad_rows'] <= 1 and v['clean_max_abs'] <= 0.005 for v in mc.values()), ('上流の揺れを除いても identity が外れる', mc)
        led = [json.loads(l) for l in open('experiments/ledger.jsonl') if '"id": "p145-smoke"' in l]
        assert len(led) == 1 and led[0]['metric']['nb_assert'].get('exception'), 'ledger p145-smoke に nb_assert の例外の記録が無い'
        print('identity は上流の揺れの分子を除いて通過 (mismatch_cause.json)、nb_assert は例外 (ledger p145-smoke)')
print('NB', sha[:8], '| θ_off', th, '| metadata ok (Dataset 8・docker = p130g・internet off・GPU off) |', 'smoke の照合は飛ばした (PRE_SMOKE)' if pre else 'smoke の run 4 区画と smoke_final ok')
EOF
CT=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))[0]['tree'])")
MSHA=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))[0]['manifest_sha'])")
python3 - $CT $MSHA <<'EOF' || { echo "CHAIN_FAILED: Dataset の木 casmi26-p143-c が MANIFEST と違う"; exit 2; }
import json, hashlib, os, sys
T, msha = sys.argv[1:3]
assert hashlib.sha256(open(T + '/MANIFEST.json', 'rb').read()).hexdigest() == msha
m = json.load(open(T + '/MANIFEST.json'))
loc = {os.path.relpath(os.path.join(r, f), T) for r, _, fs in os.walk(T) for f in fs} - {'MANIFEST.json', 'dataset-metadata.json'}
assert loc == set(m['files']), ('木と MANIFEST の file が違う', sorted(loc ^ set(m['files'])))
bad = [f for f, h in m['files'].items() if hashlib.sha256(open(T + '/' + f, 'rb').read()).hexdigest() != h]
assert not bad, bad
print('Dataset casmi26-p143-c の木', len(loc), 'file の sha が MANIFEST', msha[:8], 'と一致')
EOF
n_pc=$(/usr/bin/find $CT -name __pycache__ | wc -l); [ "$n_pc" = 0 ] || { echo "CHAIN_FAILED: $CT に __pycache__ が $n_pc"; exit 2; }
for ds in p103-assets p103-pctier p103-pcl p103-own p121-a p125-c p136-rs p143-c; do
  st=$(scripts/kg.sh datasets status kanekotakafumi/casmi26-$ds 2>&1 | tail -1)
  if [ "$st" != ready ]; then
    if [ "$CHK" = 1 ] && [ "$ds" = p143-c ]; then echo "警告: casmi26-p143-c が ready でない ($st、PROP-143 の push 待ち。本番の push の前には要る)"; continue; fi
    echo "CHAIN_FAILED: casmi26-$ds が ready でない ($st)"; exit 3
  fi
done
echo "前提: 全部通過"
[ "$CHK" = 1 ] && { echo "P145_CHECK_ONLY: 前提の検査だけで終わる"; exit 0; }

wait_kernel() {   # $1 = id → 終わりの status を echo
  local KID=$1 t0=$(date +%s) st
  while true; do
    sleep 60
    st=$(scripts/kg.sh kernels status $KID 2>&1 | tail -1); echo "$(date +%T) $st" >&2
    case "$st" in *COMPLETE*|*ERROR*|*error*|*CANCEL*) break;; esac
    [ $(( $(date +%s) - t0 )) -gt $(( ${P145_KWAIT_MIN:-60} * 60 )) ] && { echo "TIMEOUT"; return; }
  done
  echo "$st"
}

# ---- src (CPU のみ、置くだけ)。CPU の版は cell 0 のガードで数分で止まる
KID=kanekotakafumi/casmi26-p145-src; PUSH=$KP/casmi26-p145-src; NBF=$PUSH/casmi26-p145.ipynb
E=$EV/src; mkdir -p $E
if [ -f $DONE/push_done.txt ]; then echo "skip push $KID (済み)"; exit 0; fi
if grep -q "successfully pushed" $E/push.log 2>/dev/null; then
  echo "=== $(date '+%F %T') $KID は push 済み ($(grep -o 'Kernel version [0-9]*' $E/push.log))、CPU 版の終わりを待つ"
else
  echo "=== $(date '+%F %T') push $KID (CPU のみ)"
  scripts/kg.sh kernels push -p $PUSH > $E/push.log 2>&1 || { cat $E/push.log; echo "CHAIN_FAILED: push"; exit 5; }
  grep -v Warning $E/push.log
fi
st=$(wait_kernel $KID); [ "$st" = TIMEOUT ] && { echo "CHAIN_FAILED: CPU 版が ${P145_KWAIT_MIN:-60} 分で終わらない (QUEUED なら P145_KWAIT_MIN を延ばして再走、push はし直さない)"; exit 6; }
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
assert any(sys.argv[3] in s for _, s in sb), 'pull した NB に casmi26-p143-c の MANIFEST の sha が無い'
assert any('P145_THETA' in s for _, s in sb), 'pull した NB に PROP-145 の off の印が無い'
assert len(m.get('dataset_sources', [])) == 8 and 'kanekotakafumi/casmi26-p143-c' in m['dataset_sources']
EOF
rm -rf $E/pulled/*.ipynb
date '+%F %T' > $DONE/push_done.txt
scripts/kg.sh kernels status $KID 2>&1 | tail -1
echo "=== $(date '+%F %T') p145 push DONE (Web の URL: https://www.kaggle.com/code/kanekotakafumi/casmi26-p145-src)"
