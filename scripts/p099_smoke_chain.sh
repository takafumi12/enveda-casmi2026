#!/usr/bin/env bash
# PROP-099 段 1 の smoke (規則 p099-impl-rule): 提出 NB そのもの (casmi26-p099-src) を main の p096_nbrun.py で手元に通す。
#   visible (可視 12 の commit の分岐、cell 4 まで) / 故障注入 (W 0 → msa_used の assert で落ちるはず) / E180 400 (cell 4 まで) /
#   jnp_c1 (全セル、cell 17 は none の capture を inject、最後の健全性は none と同じ失敗だけ --soft) → 照合 (scripts/p099_smoke_cmp.py)
#   nohup scripts/notify_run.sh p099-smoke data/processed/p099/logs/smoke_chain.log -- scripts/p099_smoke_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p099/logs
MR=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
NB=data/processed/kaggle_push/casmi26-p099-src/casmi26-p099.ipynb
DS=data/processed/kaggle_assets/casmi26-p099-msa
SM=data/processed/p099/smoke
C4='V17_PATCH = "'
H17='# all molecules -> base lists'
C1N=$MR/data/processed/p096/c1/none
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {  # name comp [extra args...]
  local name=$1 comp=$2; shift 2
  [ -f $SM/$name/run.json ] && { echo "skip $name"; return 0; }
  G=$(pick); echo "=== $(date '+%F %T') $name (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python $MR/scripts/p096_nbrun.py --nb ${NBX:-$NB} --comp $comp \
    --work $SM/$name --input casmi26-p099-msa=${DSX:-$DS} "$@" > $L/smoke_$name.log 2>&1 || true
  python3 -c "import json;d=json.load(open('$SM/$name/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:200], round(d.get('secs',0)))"
}
run visible data/raw --stop-after "$C4"
python3 - <<PY
import json
nb=json.load(open('$NB')); s=json.dumps(nb)
assert s.count("P099_W='0.3'")==1
open('$SM/nb_w0.ipynb','w').write(s.replace("P099_W='0.3'","P099_W='0'"))
PY
NBX=$SM/nb_w0.ipynb run fault_w0 data/raw --stop-after "$C4"
python3 -c "import json,sys;d=json.load(open('$SM/fault_w0/run.json'));e=d.get('error') or '';print('fault_w0 fired:', 'msa が付いた分子が足りない' in e);sys.exit(0 if 'msa が付いた分子が足りない' in e else 1)"
run e180_400 $MR/data/processed/p033/panels/e180_400 --stop-after "$C4"
# jnp_c1 は p099-c1 の腕 M と同じ head (_c1 = np-examples 抜き) で照合する: Dataset の head 2 つを差し替えた写しと、sha256 を合わせた NB
DS1=$SM/ds_c1; mkdir -p $DS1
for f in $(ls $DS); do ln -sfn "$(readlink -f $DS/$f)" $DS1/$f; done
rm -f $DS1/p099_heads.pt $DS1/mol_head.npz
cp data/processed/p099/heads_c1.pt $DS1/p099_heads.pt; cp data/processed/p099/qz/mol_head_c1.npz $DS1/mol_head.npz
python3 - <<PY
import json, hashlib
h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
s = open('$NB').read()
for f in ('p099_heads.pt', 'mol_head.npz'):
    a, b = h('$DS/' + f), h('$DS1/' + f)
    assert s.count(a) == 1, f
    s = s.replace(a, b)
open('$SM/nb_c1.ipynb', 'w').write(s)
PY
PK=$(ls $C1N/capture/cell*.pkl)
DSX=$DS1 NBX=$SM/nb_c1.ipynb run jnp_c1 $MR/data/processed/p093/diag/jnp_c1/comp --inject "$H17=$PK" --soft '# [PROP-026 追加] 段の健全性' --soft-from $C1N/run.json
echo "=== $(date '+%F %T') cmp"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p099_smoke_cmp.py
echo "=== $(date '+%F %T') DONE"
