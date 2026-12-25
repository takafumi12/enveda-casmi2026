#!/usr/bin/env bash
# PROP-136 段 1 (DreaMS の fine-tune): Ahmed の dreams_ft/review_fixes/train_dreams_fp.py (scripts/p136/ahmed/、MIT) で 3 本を学ぶ。
#   d_s (R_s の D、work_s = Ahmed の fold を外す・pool_v1、recipe のまま seed 11・kill の規則あり)
#   d_m (R_m の D_m、work_m = up1 の行・pool_v1 − excl_keys、fold は外さない・検証は予測器と同じ val.npz・kill の規則なし)
#   d_f (R_s の全 train の view D_f、論点 11、work_s で fold を外さない・seed 11・kill の規則なし)
# どれも最後の step 20,000 の EMA を extract_step20k_ema.py で包み直す (fe_D と同じ選び方、検証の値で選ばない)。
# 書き換え: train_dreams_fp.py に P136_ROOT・P136_HOLD_FOLDS・P136_VAL_NPZ・引数の print・el 4 桁、v2lib.py に P136_ROOT と src の補い
#   python3 scripts/attention.py claim p136-s1d --owner PROP-136
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-s1d data/processed/p136/logs/s1d.log -- scripts/p136/s1_dreams_chain.sh &
#   smoke だけ: SMOKE=1 scripts/p136/s1_dreams_chain.sh
# 終わると data/processed/p136/dreams/outputs.json に sha256 を書く
set -euo pipefail
cd "$(dirname "$0")/../.."
WT=$(pwd)
P=$(realpath data)/processed/p136
O=$P/dreams; L=$P/logs
mkdir -p $O $L
SSL=$(realpath data)/external/dreams/hf/ssl_model.ckpt
test -s $SSL
NTR_S=$(.venv/bin/python -c "import json;print(json.load(open('$P/work_s/prep.json'))['n_train_hold'])")
NTR_F=$(.venv/bin/python -c "import json;print(json.load(open('$P/work_s/prep.json'))['n_train_full'])")
NTR_M=$(.venv/bin/python -c "import json;print(json.load(open('$P/work_m/prep.json'))['n_train'])")
pick() { for k in $(seq 1 900); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }

mkroot() {   # mkroot <root> <work>: Ahmed の相対 path (work/...・data/external/dreams/ssl_model.ckpt) を作る
  local r=$1 w=$2
  mkdir -p $r/work/analysis/fpnet_v2 $r/work/analysis/dreams_ft/{ckpt,evals,logs} $r/data/external/dreams
  for f in $P/work_$w/*; do ln -sfn "$(realpath $f)" $r/work/$(basename $f); done
  ln -sfn $P/ahmed_pkg/fpnet_v2/np_split.parquet $r/work/analysis/fpnet_v2/np_split.parquet
  ln -sfn $SSL $r/data/external/dreams/ssl_model.ckpt
}

lane() {   # lane <name> <work> <steps> <env...> -- <args...>
  local name=$1 w=$2 steps=$3; shift 3
  local envx=(); while [ "$1" != "--" ]; do envx+=("$1"); shift; done; shift
  local r=$P/run_d_$name fin=$O/dreams_$name.pt
  if [ -s "$fin" ]; then echo "$name 済み"; return 0; fi
  mkroot $r $w
  local G; G=$(pick)
  echo "=== $(date '+%F %T') $name (GPU $G, work_$w) steps $steps ${envx[*]} $*"
  ( cd $r && env "${envx[@]}" P136_ROOT=$r PYTHONPATH=$WT/scripts/p136/ahmed:$WT/scripts/p136/ahmed/fpnet_v2:$WT/scripts/p136/ahmed/dreams_ft \
      CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=4 \
      $WT/scripts/run_limited.sh --cores 6 $WT/.venv_p136/bin/python $WT/scripts/p136/ahmed/dreams_ft/review_fixes/train_dreams_fp.py \
      --name $name --steps $steps --bs 128 --n_peaks 60 --grad_ckpt --attn_bf16 --mem_cap_gb 9 "$@" ) > $L/d_$name.log 2>&1 \
    || { tail -n 30 $L/d_$name.log; return 1; }
  grep -q "^\[dfp\] done" $L/d_$name.log
  if [ "$steps" -ge 20000 ]; then
    ( cd $r && $WT/.venv_p136/bin/python $WT/scripts/p136/ahmed/dreams_ft/extract_step20k_ema.py --run_dir work/analysis/dreams_ft \
        --name $name --step $steps --out $fin ) >> $L/d_$name.log 2>&1
    test -s "$fin"
  fi
  echo "=== $(date '+%F %T') $name DONE"
}

ENV_M=(P136_HOLD_FOLDS= P136_EXPECT_NTR=$NTR_M P136_ROW_EXCL=$P/work_m/row_excl.npy P136_VAL_NPZ=$P/work_m/val.npz P136_VAL_POOL=$P/work_s)
# smoke: 測る版の経路 (fold を外さない・行の mask・検証の組と pool) を 201 step で通してから本番を並べる
if ! grep -q "^\[dfp\] done" $L/d_smoke_m.log 2>/dev/null; then
  lane smoke_m m 201 "${ENV_M[@]}" -- --val_every 201 --kill_step 0 --no_save
  grep -E "^args|^\[Data\]|^\[dfp\]|^step 200" $L/d_smoke_m.log
fi
[ "${SMOKE:-0}" = 1 ] && exit 0

lane d_s s 20000 P136_EXPECT_NTR=$NTR_S -- --save_every 4000 &  p1=$!; sleep 120
lane d_m m 20000 "${ENV_M[@]}" -- --save_every 4000 --kill_step 0 &  p2=$!; sleep 120
lane d_f s 20000 P136_HOLD_FOLDS= P136_EXPECT_NTR=$NTR_F -- --save_every 4000 --kill_step 0 &  p3=$!
rc=0; for p in $p1 $p2 $p3; do wait "$p" || rc=1; done
[ $rc -eq 0 ] || { echo "lane が落ちた"; exit 1; }

.venv/bin/python - <<EOF
import hashlib, json
O = "$O"; L = "$L"
def sha(p):
    h = hashlib.sha256(); f = open(p, 'rb')
    for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
out = {}
for n in ["d_s", "d_m", "d_f"]:
    f = f"{O}/dreams_{n}.pt"; lines = open(f"{L}/d_{n}.log").read().splitlines()
    out[n] = dict(file=f, sha256=sha(f), data=[l for l in lines if l.startswith("[Data]") or l.startswith("[dfp]")][:4],
                  args=[l for l in lines if l.startswith("args")])
json.dump(out, open(f"{O}/outputs.json", "w"), indent=1, ensure_ascii=False)
print("outputs.json", list(out))
EOF
echo "=== $(date '+%F %T') p136-s1d ALL DONE"
