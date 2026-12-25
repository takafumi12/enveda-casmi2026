#!/usr/bin/env bash
# PROP-140 段 1a・1d (GPU): Q_ps を 80k で 8 本学ぶ。recipe は p134/up1_chain.sh (up1) と p102_s4_qfull_chain.sh (full) のまま、
# 擬似の行 (pp_ps.npz、batch +64、装置の印 5) だけ足す。40k の続きからは学ばない (m3: p008 の loader の乱数を step で進める口が無く、
# 続きにすると前半の batch の並びを繰り返す → 新しく 80k を回す)。
#   順 (queue): up1 single s7・s17 → up1 merged s7・s17 → full single s7・s17 → full merged s7・s17。GPU 3 枚 (gpu_pick) の worker が順に取る
#   出力: data/processed/p140/q_ps_up1/fp_{single,merged}_all_q_ps_up1_s{7,17}_{last,s40000}.pt (+ .json の hist)
#         data/processed/p140/q_ps_full/fp_{single,merged}_all_q_ps_full_s{7,17}_{last,s40000}.pt
#   検査: 各本の hist の最後の step が 80000。up1 single の 40k の val は段 0 の q_ps_s{7,17} の 40k と並べて log に出す (記述)
#   python3 scripts/attention.py claim p140-s1 --owner PROP-140
#   CASMI_OWNER=PROP-140 nohup scripts/notify_run.sh p140-s1 data/processed/p140/logs/s1_chain.log -- scripts/p140/s1_chain.sh &
# 済んだ本は last.pt の有無で飛ばす (再起動できる)。完了 = log 末尾「p140-s1 完了」、失敗は「🔴」の行
set -euo pipefail
cd "$(dirname "$0")/../.."
P=$(realpath data)/processed
RV=$P/splits/roles_v1
PS=$P/p140/pseudo/pp_ps.npz
L=$P/p140/logs
Q=$P/p140/s1_queue
mkdir -p $L $P/p140/q_ps_up1 $P/p140/q_ps_full
test -s $PS && test -s $RV/spectra.parquet && test -s $RV/excl_keys.parquet
trap 'echo "🔴 p140-s1 が落ちた (行 $LINENO) $(date +%T)"' ERR
JOBS=(up1:single:7 up1:single:17 up1:merged:7 up1:merged:17 full:single:7 full:single:17 full:merged:7 full:merged:17)
echo 0 > $Q
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
next() { flock $Q.lock bash -c "n=\$(cat $Q); echo \$((n+1)) > $Q; echo \$n"; }

run1() {   # run1 <ver> <view> <seed> <gpu>
  local V=$1 VIEW=$2 s=$3 G=$4 O=$P/p140/q_ps_$1 TAG=_q_ps_$1_s$3 X
  if [ -s $O/fp_${VIEW}_all${TAG}_last.pt ]; then echo "$V $VIEW s$s 済み"; return 0; fi
  if [ "$V" = up1 ]; then X="--exclude-rows $RV/spectra.parquet --exclude-keys $RV/excl_keys.parquet --no-j-filter"; else X="--include-j"; fi
  echo "=== $(date '+%F %T') Q_ps $V $VIEW s$s (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_gpu/bin/python scripts/p008_fpnet.py \
    --half -1 --view $VIEW --bits ahmed $X --patience 1000000 --steps 80000 --max-minutes 900 --save-at 40000 --save-last \
    --seed $s --loaders 7 --tag $TAG --out-dir $O --pseudo $PS --pseudo-bs 64 > $O/q${TAG}_${VIEW}.log 2>&1 \
    || { echo "🔴 $V $VIEW s$s"; tail -n 30 $O/q${TAG}_${VIEW}.log; return 1; }
  test -s $O/fp_${VIEW}_all${TAG}_last.pt && test -s $O/fp_${VIEW}_all${TAG}_s40000.pt
  .venv/bin/python -c "
import json,sys
h=json.load(open('$O/fp_${VIEW}_all${TAG}.json'))['hist']
print('$V $VIEW s$s last step', h[-1]['step'], {k: h[-1][k] for k in h[-1] if 'val' in k})
v40=[x for x in h if x['step']==40000]; print('  40k', v40[0] if v40 else None)
sys.exit(0 if h[-1]['step']==80000 else 1)"
  if [ "$V$VIEW" = up1single ]; then grep "VAL step 40000" $P/p140/q_ps/q_ps_s$s.log | sed 's/^/  段 0 の 40k: /' || true; fi
}

worker() {
  local G n; G=$(pick); echo "worker GPU $G $(date +%T)"
  while :; do
    n=$(next); [ "$n" -ge ${#JOBS[@]} ] && break
    IFS=: read -r V VIEW s <<< "${JOBS[$n]}"
    run1 $V $VIEW $s $G
  done
  echo "worker GPU $G 終わり $(date +%T)"
}

echo "=== $(date '+%F %T') p140-s1 start (8 本)"
pids=()
for w in 1 2 3; do worker > $L/s1_worker$w.log 2>&1 & pids+=($!); sleep 150; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
for w in 1 2 3; do echo "--- worker $w"; tail -n 25 $L/s1_worker$w.log; done
[ $rc -eq 0 ] || { echo "🔴 worker が落ちた"; exit 1; }
for V in up1 full; do for VIEW in single merged; do for s in 7 17; do test -s $P/p140/q_ps_$V/fp_${VIEW}_all_q_ps_${V}_s${s}_last.pt; done; done; done
.venv/bin/python - <<PY
import hashlib, json, glob, os
out = {}
for p in sorted(glob.glob('$P/p140/q_ps_*/fp_*_last.pt')):
    out[os.path.relpath(p, '$P')] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
os.makedirs('experiments/evidence/p140-s1', exist_ok=True)
json.dump(out, open('experiments/evidence/p140-s1/q_ps_outputs.json', 'w'), indent=1)
print(len(out), '本の sha を experiments/evidence/p140-s1/q_ps_outputs.json に')
PY
echo "p140-s1 完了 $(date +%T)"
