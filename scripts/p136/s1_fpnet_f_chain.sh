#!/usr/bin/env bash
# PROP-136 段 1 (予測器、論点 11 の全 train の view): A_f・B_f を学ぶ (δ の NB の view 用)。器は s1_fpnet_chain.sh と同じ (smoke は済み)
#   A_f = holdout なし・seed 7・K 63 (A と同じ seed・K)、B_f = holdout なし・K 95・seed 11 (B と同じ)。検証は学習内なので最後の 1 回だけ (s_full と同じ)
# 空いた GPU を取って最大 3 本を並べる。済んだ lane は成果物の有無で飛ばす (再起動できる)。
#   python3 scripts/attention.py claim p136-s1ff --owner PROP-136
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-s1ff data/processed/p136/logs/s1ff.log -- scripts/p136/s1_fpnet_f_chain.sh &
# 終わると data/processed/p136/fpnet/outputs_f.json に sha256 と最後の VAL の行を書く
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

pids=()
lane a_f s "$NTR_F" --holdout "" --val_every 40000 --seed 7 & pids+=($!); sleep 90
lane b_f s "$NTR_F" --holdout "" --val_every 40000 --K 95 --seed 11 & pids+=($!)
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
for n in ["a_f", "b_f"]:
    f = f"{O}/fpnet_{n}_lastema.pt" if n.startswith("m_") else f"{O}/fpnet_{n}.pt"
    lines = open(f"{L}/fp_{n}.log").read().splitlines()
    out[n] = dict(file=f, sha256=sha(f), last_val=[l for l in lines if "VAL step" in l][-1:],
                  train_line=[l for l in lines if l.startswith("[Data]")], args=[l for l in lines if l.startswith("args")])
json.dump(out, open(f"{O}/outputs_f.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v["last_val"] for k, v in out.items()}, ensure_ascii=False))
EOF
echo "=== $(date '+%F %T') p136-s1ff ALL DONE"
