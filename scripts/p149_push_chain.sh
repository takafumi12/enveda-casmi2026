#!/usr/bin/env bash
# PROP-149 の push (F1 版 2026-11-15: smoke2・evidence p149-smoke2・P1 は段の健全性の前のセル 56、版 1 の出力 upload/・push_done.txt は残す) (scripts/p145_push_chain.sh の型、Dataset の作成は無い = δ_R の 8 本のまま): smoke (p149-smoke)・線の置き直し (submission-p149-rule-r2) の登録の後に
#   (1) 前提: NB の sha = make_nb.json の out_sha = smoke の run (visible・fault・mm2a_0・mm2a_1) の nb_sha256、
#       metadata (GPU off・internet off・private・Dataset 8 本・docker 等 = δ_R の casmi26-p136d-src と同じ)、cell 0 の GPU ガード、
#       NB に手元の path が無い、P1 のセル 57 の印が在る、smoke_final の (a)(b)(e) と mismatch_cause の規則 1〜3 が通過、Dataset casmi26-p136d-c の木 = MANIFEST、
#       Kaggle の Dataset 8 本が ready
#   (2) 置くだけの src (CPU のみ) casmi26-p149-src を push。CPU の版が cell 0 の GPU ガードで止まるのを確かめ、pull した NB を手元とセルの中身で照らす
# 提出・Web GPU はしない (ユーザー)。済んだ段は飛ばす (印 data/processed/p149/push2_done.txt、版 1 は push_done.txt)
# P149_CHECK_ONLY=1 なら前提の検査だけで終わる (Kaggle に書かない)
#   python3 scripts/attention.py claim p149-push --owner PROP-149
#   CASMI_OWNER=PROP-149 nohup scripts/notify_run.sh p149-push data/processed/p149/logs/push.log -- bash scripts/p149_push_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
D=$(realpath data)/processed
EVS=experiments/evidence/p149-smoke2
EV=experiments/evidence/p149-web/upload2; mkdir -p $EV
DONE=$D/p149; mkdir -p $DONE
KP=$D/kaggle_push
CHK=${P149_CHECK_ONLY:-0}

# ---- 前提
for id in p149-smoke2 submission-p149-rule submission-p149-rule-r2 submission-p149-rule-r2-fix; do
  grep -q "\"id\": \"$id\"" experiments/ledger.jsonl || { echo "CHAIN_FAILED: $id が未登録"; exit 2; }
done
python3 - $D/p149/smoke2 $KP <<'EOF' || { echo "CHAIN_FAILED: NB の前提"; exit 2; }
import json, hashlib, sys, os
sm, kp = sys.argv[1], sys.argv[2]
m = json.load(open('experiments/evidence/p149-smoke2/make_nb.json'))
nb = m['out']; sha = hashlib.sha256(open(nb, 'rb').read()).hexdigest()
assert sha == m['out_sha'], ('NB が make_nb の出力と違う', sha[:16])
assert m['base_sha'].startswith('87bea85b') and m['changed_cells'] == [1] and m['added_cells'] == [56] and m['order']['p1_code_ordinal'] == 44 and m['order']['h56_code_ordinal'] == 45, m
md = json.load(open(nb.rsplit('/', 1)[0] + '/kernel-metadata.json'))
assert md['id'] == 'kanekotakafumi/casmi26-p149-src' == m['kernel_id'] and md['enable_gpu'] is False and md['enable_internet'] is False and md['is_private'] is True, md
assert md['code_file'] == os.path.basename(nb), md['code_file']
base = json.load(open(f'{kp}/casmi26-p136d-src/kernel-metadata.json'))
for f in ('dataset_sources', 'competition_sources', 'docker_image', 'kernel_sources', 'model_sources'):
    assert md[f] == base[f], ('δ_R の metadata と違う', f)
assert len(md['dataset_sources']) == 8
src = json.load(open(nb))
code = [''.join(c['source']) for c in src['cells'] if c['cell_type'] == 'code']
assert len(code) == 46 == m['n_code'], len(code)
assert 'GPU が無い' in code[0] and '_os._exit(3)' in code[0], 'cell 0 に GPU ガードが無い'
assert code[44].startswith('# [PROP-149] P1') and all(k in code[44] for k in ('p149_health.json', 'submission_delta.csv', 'p1_in.parquet', '[He]', 'popprobe', "os.replace('submission.csv', 'submission_delta.csv')", 'p1_written.json')), 'P1 のセル 56 (code 44) の印が無い'
assert code[45].startswith('# [PROP-026 追加] 段の健全性') and code[45] is code[-1], '段の健全性が P1 の後ろの最後のセルでない'
bad = [(i, p) for i, c in enumerate(code) for p in ('/home/ubuntu', 'data/processed', 'enveda-' + 'wt', 'pip install --index', 'http://') if p in c]
assert not bad, ('NB に手元の path・internet の参照', bad)
runs = {r: json.load(open(f'{sm}/{r}/run.json'))['nb_sha256'] for r in os.listdir(sm) if os.path.exists(f'{sm}/{r}/run.json')}
need = {'visible', 'fault', 'mm2a_0', 'mm2a_1'}
assert set(runs) == need, ('smoke の区画が違う', sorted(set(runs) ^ need))
assert all(v == sha for v in runs.values()), ('smoke の run の NB が違う', {r: v[:8] for r, v in runs.items()})
sf = json.load(open('experiments/evidence/p149-smoke2/smoke_final.json'))
assert all(sf['pass_'][k] for k in ('delta_vs_ref', 'rebuild', 'validate')) and sf.get('resim_needed_vs_r2') is False, ('smoke_final が通っていない', sf['pass_'], sf.get('resim_needed_vs_r2'))
mc = json.load(open('experiments/evidence/p149-smoke2/mismatch_cause.json'))
assert mc['pass_'] and set(mc['lanes']) == {'visible', 'mm2a_0', 'mm2a_1'}, 'A の表の不一致が §6.2 の規則 1〜3 で通っていない'
print('NB', sha[:8], '| metadata = δ_R (Dataset 8・internet off・GPU off) | smoke の run 4 区画・smoke_final・mismatch_cause ok')
EOF
CT=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))[0]['tree'])")
MSHA=$(python3 -c "import json;print(json.load(open('$EVS/dataset.json'))[0]['manifest_sha'])")
python3 - $CT $MSHA <<'EOF' || { echo "CHAIN_FAILED: Dataset の木 casmi26-p136d-c が MANIFEST と違う"; exit 2; }
import json, hashlib, os, sys
T, msha = sys.argv[1:3]
assert hashlib.sha256(open(T + '/MANIFEST.json', 'rb').read()).hexdigest() == msha
m = json.load(open(T + '/MANIFEST.json'))
loc = {os.path.relpath(os.path.join(r, f), T) for r, _, fs in os.walk(T) for f in fs} - {'MANIFEST.json', 'dataset-metadata.json'}
assert loc == set(m['files']), ('木と MANIFEST の file が違う', sorted(loc ^ set(m['files'])))
bad = [f for f, h in m['files'].items() if hashlib.sha256(open(T + '/' + f, 'rb').read()).hexdigest() != h]
assert not bad, bad
print('Dataset casmi26-p136d-c の木', len(loc), 'file の sha が MANIFEST', msha[:8], 'と一致')
EOF
for ds in p103-assets p103-pctier p103-pcl p103-own p121-a p125-c p136d-c p136-rs; do
  st=$(scripts/kg.sh datasets status kanekotakafumi/casmi26-$ds 2>&1 | tail -1)
  [ "$st" = ready ] || { echo "CHAIN_FAILED: casmi26-$ds が ready でない ($st)"; exit 3; }
done
echo "前提: 全部通過"
[ "$CHK" = 1 ] && { echo "P149_CHECK_ONLY: 前提の検査だけで終わる"; exit 0; }

wait_kernel() {   # $1 = id → 終わりの status を echo
  local KID=$1 t0=$(date +%s) st
  while true; do
    sleep 60
    st=$(scripts/kg.sh kernels status $KID 2>&1 | tail -1); echo "$(date +%T) $st" >&2
    case "$st" in *COMPLETE*|*ERROR*|*error*|*CANCEL*) break;; esac
    [ $(( $(date +%s) - t0 )) -gt $(( ${P149_KWAIT_MIN:-60} * 60 )) ] && { echo "TIMEOUT"; return; }
  done
  echo "$st"
}

# ---- src (CPU のみ、置くだけ)。CPU の版は cell 0 のガードで数分で止まる
KID=kanekotakafumi/casmi26-p149-src; PUSH=$KP/casmi26-p149-src; NBF=$PUSH/casmi26-p149.ipynb
E=$EV/src; mkdir -p $E
if [ -f $DONE/push2_done.txt ]; then echo "skip push $KID (済み)"; exit 0; fi
if grep -q "successfully pushed" $E/push.log 2>/dev/null; then
  echo "=== $(date '+%F %T') $KID は push 済み ($(grep -o 'Kernel version [0-9]*' $E/push.log))、CPU 版の終わりを待つ"
else
  echo "=== $(date '+%F %T') push $KID (CPU のみ)"
  scripts/kg.sh kernels push -p $PUSH > $E/push.log 2>&1 || { cat $E/push.log; echo "CHAIN_FAILED: push"; exit 5; }
  grep -v Warning $E/push.log
fi
st=$(wait_kernel $KID); [ "$st" = TIMEOUT ] && { echo "CHAIN_FAILED: CPU 版が ${P149_KWAIT_MIN:-60} 分で終わらない (QUEUED なら P149_KWAIT_MIN を延ばして再走、push はし直さない)"; exit 6; }
rm -rf $E/cpu_v; scripts/kg.sh kernels output $KID -p $E/cpu_v > $E/output.log 2>&1 || true
L=$(ls $E/cpu_v/*.log 2>/dev/null | head -1)
[ -n "$L" ] && python3 -c "import json;L=json.load(open('$L'));open('$E/cpu_v/kernel_log.txt','w').write(''.join(x.get('data','') for x in L))"
case "$st" in
  *ERROR*) { grep -q "GPU が無い" $E/cpu_v/kernel_log.txt 2>/dev/null || { grep -q "No such file or directory: 'nvidia-smi'" $E/cpu_v/kernel_log.txt && grep -q "PROP-032 追加" $E/cpu_v/kernel_log.txt; }; } && echo "CPU 版は cell 0 の GPU ガードで止まった (期待どおり)" \
             || { echo "CHAIN_FAILED: ERROR だが GPU ガードの行が log に無い (要確認)"; exit 7; } ;;
  *) echo "CHAIN_FAILED: CPU 版が ERROR で止まらない ($st)"; exit 8;;
esac
rm -rf $E/pulled; scripts/kg.sh kernels pull $KID -p $E/pulled -m > $E/pull.log 2>&1 || { cat $E/pull.log; echo "CHAIN_FAILED: pull"; exit 9; }
python3 - "$NBF" $E/pulled <<'EOF' || { echo "CHAIN_FAILED: pull した NB が手元と違う"; exit 10; }
import json, sys, glob
a = json.load(open(sys.argv[1])); nb = glob.glob(sys.argv[2] + '/*.ipynb'); assert len(nb) == 1, nb
b = json.load(open(nb[0])); m = json.load(open(sys.argv[2] + '/kernel-metadata.json'))
sa = [(c['cell_type'], ''.join(c['source'])) for c in a['cells']]; sb = [(c['cell_type'], ''.join(c['source'])) for c in b['cells']]
print('pulled cells', len(sb), 'local', len(sa), 'identical', sa == sb, '| dataset_sources', len(m.get('dataset_sources', [])), '| gpu', m.get('enable_gpu'), 'internet', m.get('enable_internet'), 'private', m.get('is_private'))
assert sa == sb
assert len(m.get('dataset_sources', [])) == 8 and 'kanekotakafumi/casmi26-p136d-c' in m['dataset_sources']
EOF
rm -rf $E/pulled/*.ipynb
date '+%F %T' > $DONE/push2_done.txt
scripts/kg.sh kernels status $KID 2>&1 | tail -1
echo "=== $(date '+%F %T') p149 push DONE (Web の URL: https://www.kaggle.com/code/kanekotakafumi/casmi26-p149-src)"
