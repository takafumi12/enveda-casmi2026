#!/usr/bin/env bash
# scripts/smoke_lib.sh の単体の確かめ (GPU・本物の NB を使わない、~1 分)。偽の nbrun (sleep して run.json を書くだけ) で 3 経路を回す:
#   F: visible の後の検査で落ちる (visible の区画が upload する木に __pycache__ を作る → panel の区画を始めずに止まる)
#   W: ロックで待つ (別の holder がロックを持つ間は待ち、log に「ロックを待っている」、離したら進む) / 空き GPU が多ければ待たない
#   P: 通る (visible 2 本・fault・panel 3 区画・1 区画は 1 回目に落ちて再走で通る・答えの一致は strict と揺れで一致)
# 器の本物のロック・GPU の予約・器より前の chain の検出は使わない (偽の dir と関数の上書き)。
#   usage: bash scripts/smoke_lib_selftest.sh <空の作業 dir>   (exit 0 = 3 経路とも期待どおり)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
T=${1:?作業 dir を渡す}; mkdir -p "$T"; T=$(realpath "$T")
[ -z "$(ls -A "$T")" ] || { echo "作業 dir が空でない: $T"; exit 2; }
mkdir -p "$T/stub" "$T/tree/pkg" "$T/comp/raw" "$T/comp/panel" "$T/claim" "$T/ref/visible_d/kroot/kaggle/working" "$T/ref/visible_g/kroot/kaggle/working"
# 偽の NB 2 本と make_nb.json
echo '{"cells": ["d"]}' > "$T/nb_d.ipynb"; echo '{"cells": ["g"]}' > "$T/nb_g.ipynb"
mkdir -p "$T/ev"
python3 -c "
import json,hashlib,sys
t=sys.argv[1]; h=lambda p: hashlib.sha256(open(p,'rb').read()).hexdigest()
json.dump({'kernels': {'d': {'out': t+'/nb_d.ipynb', 'out_sha': h(t+'/nb_d.ipynb')}, 'g': {'out': t+'/nb_g.ipynb', 'out_sha': h(t+'/nb_g.ipynb')}}}, open(t+'/ev/make_nb.json','w'))
" "$T"
# 偽の nbrun: --nb --comp --work、--fault なら MANIFEST の文言で落ちる。STUB_PYC=1 なら visible で木に __pycache__ を作る。
# STUB_FAIL_ONCE=<区画> ならその区画の 1 回目だけ ok=false。submission.csv は区画名と NB で決まる (参照と一致させる)。visible_g は 0 付近の揺れを入れる
cat > "$T/stub/nbrun.py" <<'EOF'
import argparse, hashlib, json, os, sys, time
ap = argparse.ArgumentParser(); ap.add_argument('--nb'); ap.add_argument('--comp'); ap.add_argument('--work'); ap.add_argument('--fault', action='store_true')
ap.add_argument('--stop-after', default=''); ap.add_argument('--soft', action='append', default=[])
a = ap.parse_args()
name = os.path.basename(a.work); wk = os.path.join(a.work, 'kroot/kaggle/working'); os.makedirs(wk, exist_ok=True)
time.sleep(float(os.environ.get('STUB_SLEEP', '1')))
ok, err = True, None
if a.fault:
    ok, err = False, 'AssertionError: casmi26-p999-c のファイルが MANIFEST と違う'
if os.environ.get('STUB_PYC') == '1' and name.startswith('visible'):
    os.makedirs(os.path.join(os.environ['STUB_TREE'], 'pkg/__pycache__'), exist_ok=True)
flag = os.path.join(os.path.dirname(a.work), f'.failed_once_{name}')
if os.environ.get('STUB_FAIL_ONCE') == name and not os.path.exists(flag):
    open(flag, 'w').close(); ok, err = False, 'AssertionError: 偽の 1 回目の落ち'
if ok:
    open(os.path.join(wk, 'submission.csv'), 'w').write(f'molecule_id,smiles\nm1,C{name}\n')
    os.makedirs(os.path.join(wk, 'p999'), exist_ok=True)
    lib = 1e-15 if name == 'visible_g' else 3e-15
    import pandas as pd
    pd.DataFrame(dict(molecule_id=['m1', 'm1'], lib=[lib, 0.0], lib_rank=[1, 2] if name != 'visible_g' else [2, 1], smiles=['C', 'CC'])).to_parquet(os.path.join(wk, 'p999/ctab.parquet'))
json.dump(dict(ok=ok, error=err, secs=1, soft_fail=[], cells=[{'i': 1}], comp=a.comp, nb_sha256=hashlib.sha256(open(a.nb, 'rb').read()).hexdigest()),
          open(os.path.join(a.work, 'run.json'), 'w'))
print('[stub nbrun]', name, 'ok', ok, 'PYTHONDONTWRITEBYTECODE', os.environ.get('PYTHONDONTWRITEBYTECODE'))
EOF
cat > "$T/stub/usable.py" <<'EOF'
import json, os, sys
w = sys.argv[1]; sha = sys.argv[sys.argv.index('--sha') + 1]
try:
    r = json.load(open(os.path.join(w, 'run.json')))
    ok = bool(r['ok']) and r['nb_sha256'] == sha and os.path.exists(os.path.join(w, 'kroot/kaggle/working/submission.csv'))
    why = 'ok' if ok else f"ok={r['ok']} sha={r['nb_sha256'] == sha}"
except Exception as e:
    ok, why = False, repr(e)
if '--why' in sys.argv:
    print(('usable' if ok else 'NOT usable'), os.path.basename(w), why)
sys.exit(0 if ok else 1)
EOF
cat > "$T/stub/gpu_pick.sh" <<'EOF'
#!/usr/bin/env bash
[ "${1:-}" = --list ] && { for i in 1 2 3; do echo "GPU $i: 10 MiB, 0 %"; done; exit 0; }
c=$(cat "$STUB_GPU_N" 2>/dev/null || echo 0); echo $(( c + 1 )) > "$STUB_GPU_N"; echo $(( c % 2 + 1 ))
EOF
chmod +x "$T/stub/gpu_pick.sh"
# 参照の答え (visible_d は strict、visible_g は 0 付近の揺れ = 揺れで一致)
for n in visible_d visible_g; do
  printf 'molecule_id,smiles\nm1,C%s\n' "$n" > "$T/ref/$n/kroot/kaggle/working/submission.csv"; echo '{"ok": true}' > "$T/ref/$n/run.json"
done
mkdir -p "$T/ref/visible_d/kroot/kaggle/working/p999" "$T/ref/visible_g/kroot/kaggle/working/p999"
"$ROOT/.venv/bin/python" -c "
import pandas as pd, sys
for n, lib, rk in (('visible_d', 3e-15, [1, 2]), ('visible_g', 3e-15, [1, 2])):
    pd.DataFrame(dict(molecule_id=['m1', 'm1'], lib=[lib, 0.0], lib_rank=rk, smiles=['C', 'CC'])).to_parquet(sys.argv[1] + f'/ref/{n}/kroot/kaggle/working/p999/ctab.parquet')
" "$T"

# 施策の chain の形 (器の使い方の見本を兼ねる)。器の本物のロック・予約・器より前の chain の検出は偽に差し替える
mkchain() {  # 名前 (smoke の dir と lock を分ける)
  cat > "$T/chain_$1.sh" <<EOF
#!/usr/bin/env bash
SMK_PROP=999
SMK_D=$T/run_$1; SMK_EV=$T/ev_$1
SMK_NB=$T/nb_g.ipynb
SMK_VISIBLE="visible_d=$T/nb_d.ipynb visible_g=$T/nb_g.ipynb"
SMK_LANES="${SMK_TEST_LANES:-jnp_c1 e180_400 mb32}"
SMK_NBRUN_PY=$T/stub/nbrun.py; SMK_USABLE_PY=$T/stub/usable.py; SMK_PY_NB=$ROOT/.venv/bin/python
SMK_UPLOAD_TREES=$T/tree
SMK_FAULT_MSG='casmi26-p999-c のファイルが MANIFEST と違う'; SMK_FAULT_STOP='# [PROP-999] load'
SMK_REF_SMOKE=$T/ref
SMK_MATCH_ARGS=(--no-default-pat --pat 'submission*.csv' --pat 'p999/*')
SMK_LANE_ARGS=(--soft "# [PROP-062 追加] 式=AssertionError(['x'])")
SMK_GPU_PICK=$T/stub/gpu_pick.sh; SMK_CLAIM=$T/claim; SMK_LOCK=$T/smoke.lock; SMK_POLL_S=1; SMK_PICK_TRIES=5; SMK_B_DELAY=1
source $ROOT/scripts/smoke_lib.sh
smk_comp() { case \$1 in visible*|fault) echo $T/comp/raw ;; *) echo $T/comp/panel ;; esac; }
smk_legacy_running() { return 1; }
smk_free_gpus() { echo "\${STUB_FREE:-0}"; }
smk_final() { echo "[chain] 施策の最後の検査 (偽)"; }
smk_main
EOF
  mkdir -p "$T/ev_$1"; cp "$T/ev/make_nb.json" "$T/ev_$1/"
}
export STUB_TREE=$T/tree STUB_GPU_N=$T/gpu_n
fail=0
chk() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

echo "--- F: visible の後の検査で落ちる"
mkchain F
STUB_PYC=1 bash "$T/chain_F.sh" > "$T/F.log" 2>&1; rcF=$?
chk "F の exit が非 0" '[ $rcF != 0 ]'
chk "F は visible の後の __pycache__ で止まる" 'grep -q "CHAIN_FAILED: upload する木に __pycache__ がある (visible の後)" "$T/F.log"'
chk "F は panel の区画を始めない" '[ ! -e "$T/run_F/smoke/jnp_c1" ] && ! grep -q "段 2" "$T/F.log"'
chk "F の子は PYTHONDONTWRITEBYTECODE=1" 'grep -q "PYTHONDONTWRITEBYTECODE 1" "$T/run_F/logs/smoke_visible_d.log"'
rm -rf "$T/tree/pkg/__pycache__"

echo "--- W: ロックで待つ"
mkchain W
( flock 8; echo held > "$T/held"; sleep 6 ) 8>"$T/smoke.lock" &
HP=$!
for i in $(seq 1 50); do [ -f "$T/held" ] && break; sleep 0.1; done
echo "PROP-998 pid $HP (偽の holder)" > "$T/smoke.lock.owner"
t0=$(date +%s)
SMK_TEST_LANES=mb32 bash "$T/chain_W.sh" > "$T/W.log" 2>&1; rcW=$?
t1=$(date +%s)
wait $HP
chk "W は通る" '[ $rcW = 0 ] && grep -q "p999 smoke DONE" "$T/W.log"'
chk "W は待っている旨を log に出す" 'grep -q "smoke のロックを待っている (他の smoke が走行中: PROP-998" "$T/W.log"'
chk "W はロックが空いてから進む (≥ 4 秒)" '[ $(( t1 - t0 )) -ge 4 ]'
chk "W のロックの owner は PROP-999" 'grep -q "^PROP-999" "$T/smoke.lock.owner"'
mkchain W2
( flock 8; sleep 5 ) 8>"$T/smoke.lock" & HP=$!; sleep 0.5
STUB_FREE=4 SMK_TEST_LANES=mb32 bash "$T/chain_W2.sh" > "$T/W2.log" 2>&1; rcW2=$?
kill $HP 2>/dev/null; wait $HP 2>/dev/null
chk "W2 は空き GPU 4 枚で待たずに並行" '[ $rcW2 = 0 ] && grep -q "ロックを待たずに並行で進む (空き GPU 4 枚" "$T/W2.log"'

echo "--- P: 通る (1 区画は 1 回目に落ちて再走)"
mkchain P
STUB_FAIL_ONCE=e180_400 bash "$T/chain_P.sh" > "$T/P.log" 2>&1; rcP=$?
chk "P は通る" '[ $rcP = 0 ] && grep -q "p999 smoke DONE" "$T/P.log"'
chk "P の fault は発火" 'grep -q "fault: 発火" "$T/P.log"'
chk "P の e180_400 は再走で通る" 'grep -q "e180_400 が usable でない → GPU a で 1 回だけ再走" "$T/P.log" && grep -q "usable e180_400 ok" "$T/P.log"'
chk "P の答えの一致: visible_d は strict・visible_g は揺れで一致" 'python3 -c "import json,sys;d=json.load(open(sys.argv[1]))[\"pairs\"];sys.exit(0 if d[\"visible_d\"][\"verdict\"]==\"strict\" and d[\"visible_g\"][\"verdict\"]==\"jitter\" else 1)" "$T/ev_P/answer_match_visible.json"'
chk "P の .smk_meta.json に器の sha" 'grep -q lib_sha "$T/run_P/smoke/.smk_meta.json"'
chk "P の 2 回目の起動は全区画を skip" 'bash "$T/chain_P.sh" > "$T/P2.log" 2>&1 && [ $(grep -c "^skip" "$T/P2.log") -ge 6 ]'
echo "--- 結果: $([ $fail = 0 ] && echo '3 経路とも期待どおり' || echo '期待と違う経路がある') (log は $T/{F,W,W2,P,P2}.log)"
exit $fail
