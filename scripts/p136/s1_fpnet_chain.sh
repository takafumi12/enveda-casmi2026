#!/usr/bin/env bash
# PROP-136 段 1 (予測器): Ahmed の 06_train_fpnet.py (scripts/p136/ahmed/、MIT) で 5 本を学ぶ。前段 = scripts/p136/prep_work.py
#   R_s (提出用、work_s = Ahmed の fold を外す・pool_v1): A (seed 7・K 63)・B (seed 11・K 95)・full (holdout なし・seed 23・K 63)
#   R_m (測る版、work_m = up1 の行・pool_v1 − excl_keys): A_m (seed 7・K 63)・B_m (seed 11・K 95)。最後の step の EMA (_lastema.pt) を使う
# 空いた GPU を取って最大 3 本を並べる。済んだ lane は成果物の有無で飛ばす (再起動できる)。
#   python3 scripts/attention.py claim p136-s1fp --owner PROP-136
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-s1fp data/processed/p136/logs/s1fp.log -- scripts/p136/s1_fpnet_chain.sh &
# 終わると data/processed/p136/fpnet/outputs.json に sha256 と最後の VAL の行を書く
set -euo pipefail
cd "$(dirname "$0")/../.."
WT=$(pwd)
P=$(realpath data)/processed/p136
O=$P/fpnet; L=$P/logs
mkdir -p $O $L
for w in s m; do test -s $P/work_$w/prep.json && test -s $P/work_$w/pool_fp.npy; done
test -s $P/work_m/row_excl.npy && test -s $P/work_m/val.npz
NTR_S=$(.venv/bin/python -c "import json;print(json.load(open('$P/work_s/prep.json'))['n_train_hold'])")
NTR_F=$(.venv/bin/python -c "import json;print(json.load(open('$P/work_s/prep.json'))['n_train_full'])")
NTR_M=$(.venv/bin/python -c "import json;print(json.load(open('$P/work_m/prep.json'))['n_train'])")
pick() { for k in $(seq 1 600); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }

lane() {   # lane <name> <work> <expect_ntr> <args...>
  local name=$1 w=$2 ntr=$3; shift 3
  local out=$O/fpnet_$name.pt fin=$O/fpnet_$name.pt
  [ "$w" = m ] && fin=$O/fpnet_${name}_lastema.pt
  if [ -s "$fin" ]; then echo "$name 済み"; return 0; fi
  local G; G=$(pick)
  echo "=== $(date '+%F %T') $name (GPU $G, work_$w) $*"
  local envx=(P136_EXPECT_NTR=$ntr)
  [ "$w" = m ] && envx+=(P136_ROW_EXCL=$P/work_m/row_excl.npy P136_VAL_NPZ=$P/work_m/val.npz P136_SAVE_LAST_EMA=1 P136_VAL_POOL=$P/work_s)
  ( cd $P/work_$w/.. && mkdir -p run_$w && cd run_$w && ln -sfn $P/work_$w work && \
    env "${envx[@]}" PYTHONPATH=$WT/scripts/p136/ahmed CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 \
      $WT/scripts/run_limited.sh --cores 8 $WT/.venv_p136/bin/python $WT/scripts/p136/ahmed/scripts/06_train_fpnet.py \
      --steps 40000 --out "$out" "$@" ) > $L/fp_$name.log 2>&1 || { tail -n 30 $L/fp_$name.log; return 1; }
  test -s "$fin"
  grep -q "^done; best" $L/fp_$name.log
  echo "=== $(date '+%F %T') $name DONE"
}

# smoke: 測る版の経路 (行の mask・検証の pool・最後の EMA の保存) を 201 step で通してから本番を並べる
if [ ! -s $O/smoke_m_lastema.pt ]; then
  G=$(pick)
  ( cd $P && mkdir -p run_m && cd run_m && ln -sfn $P/work_m work && \
    env P136_EXPECT_NTR=$NTR_M P136_ROW_EXCL=$P/work_m/row_excl.npy P136_VAL_NPZ=$P/work_m/val.npz P136_SAVE_LAST_EMA=1 \
      P136_VAL_POOL=$P/work_s PYTHONPATH=$WT/scripts/p136/ahmed CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 \
      $WT/scripts/run_limited.sh --cores 8 $WT/.venv_p136/bin/python $WT/scripts/p136/ahmed/scripts/06_train_fpnet.py \
      --steps 201 --val_every 201 --holdout "" --K 95 --seed 11 --out $O/smoke_m.pt ) > $L/fp_smoke_m.log 2>&1 \
    || { tail -n 30 $L/fp_smoke_m.log; exit 1; }
  test -s $O/smoke_m_lastema.pt; grep "VAL step" $L/fp_smoke_m.log
  rm -f $L/../gpu_smoke_done; sleep 5
fi

pids=()
lane s_a s "$NTR_S" --seed 7 & pids+=($!); sleep 90
lane m_a m "$NTR_M" --holdout "" --seed 7 & pids+=($!); sleep 90
lane s_b s "$NTR_S" --K 95 --seed 11 & pids+=($!); sleep 90
lane m_b m "$NTR_M" --holdout "" --K 95 --seed 11 & pids+=($!); sleep 90
lane s_full s "$NTR_F" --holdout "" --val_every 40000 --seed 23 & pids+=($!)
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc -eq 0 ] || { echo "lane が落ちた"; exit 1; }

.venv/bin/python - <<EOF
import hashlib, json, glob, os
O = "$O"; L = "$L"
def sha(p):
    h = hashlib.sha256(); f = open(p, 'rb')
    for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
out = {}
for n in ["s_a", "s_b", "s_full", "m_a", "m_b"]:
    f = f"{O}/fpnet_{n}_lastema.pt" if n.startswith("m_") else f"{O}/fpnet_{n}.pt"
    lines = open(f"{L}/fp_{n}.log").read().splitlines()
    out[n] = dict(file=f, sha256=sha(f), last_val=[l for l in lines if "VAL step" in l][-1:],
                  train_line=[l for l in lines if l.startswith("[Data]")], args=[l for l in lines if l.startswith("args")])
json.dump(out, open(f"{O}/outputs.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v["last_val"] for k, v in out.items()}, ensure_ascii=False))
EOF
echo "=== $(date '+%F %T') p136-s1fp ALL DONE"
