#!/usr/bin/env bash
# PROP-136 段 1 (模擬の問い → 族の特徴 → ranker): README §2.3 Step 1・2・4 を tab_<name> の根で回す。
#   Step 1: simulate_v1ctx.py を 6 shard・seed 21 (1 GPU に 6 本、各 2 core、Ahmed の launch_sim1x.sh と同じ thread の env)
#           bank = 予測器 A、model view = A・B・D (根の work/ に scripts/p136/prep_sim.py が link を張る)
#   検査 : scripts/p136/sim_check.py sim (構造 5,350・恒等式 draw − 候補 0 件 = 行に残った問い)
#   Step 2: build_feats.py --fams ids,derivation,frag2,analog_struct,model_views,fragnet (FE_SIM・FE_CTX・FE_FEATS)
#   Step 4: train_v4_ranker.py (500 木 × seed 0〜3・lr 0.03・--only v4b_only.txt・threads 12) → $P/ranker/ranker_<name>.pkl
#   検査 : sim_check.py ranker (160 列の名前の集合が ranker_v4b.json と一致)
# 済んだ段は成果物の有無で飛ばす (simulate_v1ctx は shard ごとに再開できる)。
#   python3 scripts/attention.py claim p136-s1sim-<name> --owner PROP-136
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-s1sim-<name> data/processed/p136/logs/s1sim_<name>.log -- scripts/p136/s1_sim_chain.sh <name> &
#   R_m (name=m) は先に scripts/p136/sim_m_queries.py と prep_sim.py m <sids.txt> (問いの sid は tab_m/sim_m/sids.txt)
set -euo pipefail
name=${1:?name}
cd "$(dirname "$0")/../.."
WT=$(pwd)
P=$(realpath data)/processed/p136
R=$P/tab_$name; W=$R/work; FE=$W/analysis/fe_v4; S=$W/analysis/v1fe/sim1x
L=$P/logs; RK=$P/ranker
PY=$WT/.venv_p136/bin/python
mkdir -p $S $L $RK $P/numba_cache_sim
test -s $WT/experiments/evidence/p136-s1/prep_sim_$name.json
test -L $W/fpnet_a.pt && test -L $W/fpnet_b.pt && test -L $W/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt && test -L $W/train_fp_sel.npy
# R_m: 論点 2 の仕様の表 (scripts/p136/sim_m_queries.py が問いの sid・ppm の pool を作る)。simulate_v1ctx.py の P136_SIM_MODE=m で
#      up1 の外す行を参照から隠し、c1 は写しでない自分の行だけ戻す (hinj と同じ)。R_s は env なし (Ahmed のまま)
SIMENV=()
if [ "$name" = m ]; then
  SM=$R/sim_m
  test -s $SM/sids.txt && test -s $SM/ppm_pool.npy && test -s $W/row_excl.npy
  test -s $WT/experiments/evidence/p136-s1/sim_m_queries.json
  SIMENV=(P136_SIM_MODE=m P136_SIDS_FILE=$SM/sids.txt P136_PPM_NPY=$SM/ppm_pool.npy P136_ROW_EXCL=$W/row_excl.npy)
fi
# 写しの中の simulate_v1ctx.py を scripts/p136/ahmed の物 (drawlog の数えを足した版) にそろえる
cp $WT/scripts/p136/ahmed/fe_v4/simulate_v1ctx.py $FE/simulate_v1ctx.py
export PYTHONIOENCODING=utf-8 NUMBA_CACHE_DIR=$P/numba_cache_sim

FAMS=ids,derivation,frag2,analog_struct,model_views,fragnet
feats_build() {   # build_feats.py は procs を 3 までに切り、60 秒より新しい ctx を飛ばす (Ahmed のまま)
  ( cd $R && env FE_SIM=$S/rows FE_CTX=$S/ctx FE_FEATS=$S/feats NUMBA_NUM_THREADS=1 CASMI_MAX_WORKERS=3 \
      $WT/scripts/run_limited.sh --cores 3 $PY -u work/analysis/fe_v4/build_feats.py --fams $FAMS --procs 3 )
}
rm -f $S/.sim_done

pick() { for k in $(seq 1 600); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }

if [ ! -s $S/rows_5_meta.parquet ] || [ $(ls $S/rows_[0-5]_meta.parquet 2>/dev/null | wc -l) -lt 6 ]; then
  G=$(pick)
  echo "=== $(date '+%F %T') sim $name (GPU $G, 6 shard)"
  pids=()
  for s in 0 1 2 3 4 5; do
    if [ -s $S/rows_${s}_meta.parquet ]; then echo "shard $s 済み"; continue; fi
    # OMP_NUM_THREADS を run_limited の前に置くと nproc が縮むので、thread の env は run_limited の後ろで渡す
    ( cd $R && env CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=2 \
        $WT/scripts/run_limited.sh --cores 2 env NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "${SIMENV[@]}" \
        $PY -u work/analysis/fe_v4/simulate_v1ctx.py \
        --out $S/rows --ctx $S/ctx --shard $s --nshard 6 --seed 21 ) > $L/sim_${name}_$s.log 2>&1 &
    pids+=($!); sleep 20
  done
  # Ahmed の build_sim1x_loop.sh と同じく、模擬の走行中も 5 分おきに族の特徴を作る (60 秒より古い ctx だけ読む)
  ( while [ ! -e $S/.sim_done ]; do sleep 300; feats_build >> $L/feats_$name.log 2>&1 || true; done ) & lp=$!
  rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  touch $S/.sim_done
  [ $rc -eq 0 ] || { echo "sim の shard が落ちた"; for s in 0 1 2 3 4 5; do tail -n 5 $L/sim_${name}_$s.log; done; exit 1; }
  for s in 0 1 2 3 4 5; do grep -q "^\[sim1x\] done shard $s" $L/sim_${name}_$s.log || grep -q "\[sim1x\] done shard $s" $L/sim_${name}_$s.log; done
  echo "=== $(date '+%F %T') sim $name DONE"
fi
( cd $WT && scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p136/sim_check.py sim $name $S 5350 )

echo "=== $(date '+%F %T') build_feats $name (最後の 1 回)"
[ -n "${lp:-}" ] && wait $lp || true
sleep 70
feats_build >> $L/feats_$name.log 2>&1 || { tail -n 30 $L/feats_$name.log; exit 1; }
tail -n 3 $L/feats_$name.log
nctx=$(ls $S/ctx/*.pkl | wc -l)
for f in ${FAMS//,/ }; do n=$(ls $S/feats/$f/*.npz 2>/dev/null | wc -l); [ "$n" -eq "$nctx" ] || { echo "feats $f: $n / ctx $nctx"; exit 1; }; done
echo "=== $(date '+%F %T') build_feats $name DONE ($nctx ctx)"

out=$W/analysis/v1fe/ranker_v4b.pkl
if [ ! -s $RK/ranker_$name.pkl ]; then
  echo "=== $(date '+%F %T') ranker $name"
  ( cd $R && env FE_SIM=$S/rows FE_CTX=$S/ctx FE_FEATS=$S/feats CASMI_MAX_WORKERS=12 \
      $WT/scripts/run_limited.sh --cores 12 $PY -u work/analysis/fe_v4/train_v4_ranker.py --no_lock \
      --fams derivation,frag2,analog_struct,model_views,fragnet --only "$(cat $FE/v4b_only.txt)" \
      --rounds 500 --lr 0.03 --seeds 0,1,2,3 --threads 12 --out $out ) > $L/ranker_$name.log 2>&1 \
    || { tail -n 30 $L/ranker_$name.log; exit 1; }
  grep -q "^saved" $L/ranker_$name.log
  cp $out $RK/ranker_$name.pkl; cp ${out%.pkl}.json $RK/ranker_$name.json
fi
( cd $WT && scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p136/sim_check.py ranker $name $RK/ranker_$name.pkl )
sha256sum $RK/ranker_$name.pkl
echo "p136-s1sim-$name ALL DONE"
