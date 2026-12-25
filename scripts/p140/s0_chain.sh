#!/usr/bin/env bash
# PROP-140 段 0 の GPU の流れ (0a の残り → peak store → 0c の identity control → Q_ps single s7・s17 を 40k → single の z)
#   CASMI_OWNER=PROP-140 nohup scripts/notify_run.sh p140-s0 data/processed/p140/logs/s0_chain.log -- bash scripts/p140/s0_chain.sh &
# 完了の判定: data/processed/p140/q_ps/fp_single_all_q_ps_s{7,17}_s40000.pt と data/processed/p140/qz/{ev1,h}_ps_s{7,17}.npz、
#   experiments/evidence/p140-rule/identity.json (pass true)。途中から再開できる (済んだ段は成果物で飛ばす)
# 11-12 (2 回目): 1 回目は shard 1 の GLACIER が結合 7 本の原子で IndexError になり、set -e で落ちたが段の log に閉じていて
#   この log に理由が残らなかった → ERR の trap と、段ごとの log の末尾をこの log に写す step / waitp を足した。
#   p003_fwd_predict.py の canon に status "degree" (結合 > MAX_ATOM_BONDS の原子) を足した。
#   shard 0 (chain の外) は featurize の cache (件数 8192) で worker 1 つが 40 GB に育ち、空きメモリ 50 GB まで来たので止めた
#   → --feat-cache 256 で両 shard を回し直す
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
trap 'rc=$?; echo "🔴 s0_chain 失敗 (行 $LINENO、exit $rc): $BASH_COMMAND $(date +%T)"' ERR
PS=data/processed/p140/pseudo; QID=data/processed/p140/qid; QPS=data/processed/p140/q_ps; EVR=experiments/evidence/p140-rule
mkdir -p $QID $QPS data/processed/p140/logs
pick() { for i in $(seq 1 120); do G=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$G"; return 0; }; sleep 60; done; echo "GPU が 2 時間空かない" >&2; return 1; }
waitf() { for i in $(seq 1 360); do [ -f "$1" ] && return 0; sleep 60; done; echo "$1 が 6 時間現れない" >&2; return 1; }
# step <log> <cmd...>: 段の出力は段の log へ。失敗したら段の log の末尾をこの log に写して同じ exit で返す
step() { local lg=$1; shift; local rc=0; "$@" > "$lg" 2>&1 || rc=$?
  if [ $rc -ne 0 ]; then echo "🔴 段の失敗 (exit $rc): $* → $lg の末尾:"; tail -n 25 "$lg"; fi; return $rc; }
# waitp <pid> <log>: 背景の段を待ち、失敗なら段の log の末尾を写す
waitp() { local rc=0; wait "$1" || rc=$?
  if [ $rc -ne 0 ]; then echo "🔴 背景の段の失敗 (pid $1、exit $rc) → $2 の末尾:"; tail -n 25 "$2"; fi; return $rc; }
# ---- 0a: GLACIER の擬似の生成、shard ごとに GPU 1 枚 (2 枚取れれば並行)。.done があれば飛ばす
gpids=(); gsh=()
for sh in 0 1; do
  [ -f $PS/pred_ps_$sh.parquet.done ] && { echo "shard $sh は済み"; continue; }
  if pgrep -f "jobs_ps_${sh}[.]parquet" >/dev/null; then echo "shard $sh が別に走っている → 止める" >&2; exit 1; fi
  G=$(pick); echo "shard $sh → GPU $G $(date +%T)"
  step $PS/gen_shard$sh.log env DGLBACKEND=pytorch CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 \
    .venv_fwd/bin/python scripts/p003_fwd_predict.py --model glacier --jobs $PS/jobs_ps_$sh.parquet --out $PS/pred_ps_$sh.parquet --feat-cache 256 &
  gpids+=($!); gsh+=($sh); sleep 120
done
for k in "${!gpids[@]}"; do waitp "${gpids[$k]}" $PS/gen_shard${gsh[$k]}.log; done
for sh in 0 1; do test -f $PS/pred_ps_$sh.parquet.done; done
[ -f $PS/pp_ps.npz ] || step data/processed/p140/logs/pp_ps.log env CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p140/pp_ps.py
test -f $PS/pp_ps.npz
# ---- 0c identity control (M1): 未改修の trainer (main の p008) の再実行の差 → 許容。改修の trainer を擬似 0 (--pseudo-bs 0) で
BASEARGS="--half -1 --view single --bits ahmed --exclude-keys data/processed/splits/roles_v1/excl_keys.parquet --exclude-rows data/processed/splits/roles_v1/spectra.parquet --no-j-filter --steps 80000 --patience 1000000 --seed 7 --loaders 5"
if [ ! -f $EVR/identity.json ]; then
  git show main:scripts/p008_fpnet.py > scripts/_p008_main_ref.py
  G1=$(pick); CUDA_VISIBLE_DEVICES=$G1 CASMI_MEM_GB=0 CASMI_MAX_WORKERS=6 scripts/run_limited.sh --cores 6 .venv_gpu/bin/python scripts/_p008_main_ref.py \
    $BASEARGS --tag _id_main_s7 --out-dir $QID --max-minutes 8 > $QID/id_main.log 2>&1 & p1=$!
  sleep 90
  G2=$(pick); CUDA_VISIBLE_DEVICES=$G2 CASMI_MEM_GB=0 CASMI_MAX_WORKERS=6 scripts/run_limited.sh --cores 6 .venv_gpu/bin/python scripts/p008_fpnet.py \
    $BASEARGS --tag _id_ps0_s7 --out-dir $QID --stop-at 2000 --pseudo $PS/pp_ps.npz --pseudo-bs 0 > $QID/id_ps0.log 2>&1 & p2=$!
  wait $p1 || echo "未改修の側の exit $? (--max-minutes 8 で止まる。step 2000 の hist があれば足りる)"; waitp $p2 $QID/id_ps0.log
  rm -f scripts/_p008_main_ref.py
  .venv/bin/python - <<'P'
import json
ref = [h for h in json.load(open('data/processed/p134/q_up1/fp_single_all_q_up1_s7.json'))['hist'] if h['step'] == 2000][0]
a = [h for h in json.load(open('data/processed/p140/qid/fp_single_all_id_main_s7.json'))['hist'] if h['step'] == 2000][0]
b = [h for h in json.load(open('data/processed/p140/qid/fp_single_all_id_ps0_s7.json'))['hist'] if h['step'] == 2000][0]
out = dict(stored=ref, rerun_main=a, modified_ps0=b, rule='許容 = max(2 × |未改修の再実行 − 保存|, 0.005)、改修 (擬似 0) − 保存 が許容の内で通る')
ok = True
for k in ('val_hardneg_top1', 'val_bce'):
    tol = max(2 * abs(a[k] - ref[k]), 0.005); d = abs(b[k] - ref[k])
    out[k] = dict(tol=tol, diff_rerun=abs(a[k] - ref[k]), diff_modified=d, ok=d <= tol); ok &= d <= tol
out['pass'] = bool(ok)
json.dump(out, open('experiments/evidence/p140-rule/identity.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
assert ok, 'identity control が許容の外 → 改修を見直す (司令に返す)'
P
fi
python3 -c "import json,sys; sys.exit(0 if json.load(open('$EVR/identity.json'))['pass'] else 1)"
# ---- 0c 本体: Q_ps single s7・s17、base と同じ schedule (--steps 80000) で 40k まで (optimizer の状態も保存、m3)
pids=()
for s in 7 17; do
  [ -f $QPS/fp_single_all_q_ps_s${s}_s40000.pt ] && continue
  G=$(pick); echo "Q_ps s$s → GPU $G $(date +%T)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_gpu/bin/python scripts/p008_fpnet.py \
    ${BASEARGS/--seed 7 --loaders 5/--seed $s --loaders 7} --tag _q_ps_s$s --out-dir $QPS --save-at 40000 --save-opt --stop-at 40000 \
    --pseudo $PS/pp_ps.npz --pseudo-bs 64 --max-minutes 600 > $QPS/q_ps_s$s.log 2>&1 &
  pids+=($!); sleep 120
done
k=0; for s in 7 17; do [ -f $QPS/fp_single_all_q_ps_s${s}_s40000.pt ] && continue; waitp "${pids[$k]}" $QPS/q_ps_s$s.log; k=$((k+1)); done
for s in 7 17; do test -f $QPS/fp_single_all_q_ps_s${s}_s40000.pt; done
# ---- single の z (CPU): EV1 (G0-2) と H (G0-3)。base の H も
CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=12 scripts/run_limited.sh --cores 12 .venv_gpu/bin/python scripts/p140/qz_single.py --sets ev1,h \
  --ckpt ps_s7=$QPS/fp_single_all_q_ps_s7_s40000.pt,ps_s17=$QPS/fp_single_all_q_ps_s17_s40000.pt
[ -f data/processed/p140/qz/h_base_s7.npz ] || CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=12 scripts/run_limited.sh --cores 12 .venv_gpu/bin/python scripts/p140/qz_single.py --sets h \
  --ckpt base_s7=data/processed/p134/q_up1/fp_single_all_q_up1_s7_s40000.pt,base_s17=data/processed/p134/q_up1/fp_single_all_q_up1_s17_s40000.pt
echo "p140-s0 完了 $(date +%T)"
