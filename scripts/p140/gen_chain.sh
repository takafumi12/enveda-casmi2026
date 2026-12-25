#!/usr/bin/env bash
# PROP-140 段 0a: PS 42 万構造 × [M+H]+ × CE 2 つ (40・60 eV) の GLACIER の擬似を GPU 2 枚で (shard 0・1 を並行) → Q の peak store (pp_ps.npz)
#   CASMI_OWNER=PROP-140 nohup scripts/notify_run.sh p140-gen data/processed/p140/pseudo/gen_chain.log -- bash scripts/p140/gen_chain.sh &
# 完了の判定: data/processed/p140/pseudo/pp_ps.npz と experiments/evidence/p140-rule/pp_ps.json (pred_ps_{0,1}.parquet.done も)
set -euo pipefail
cd "$(dirname "$0")/../.."
PS=data/processed/p140/pseudo
pick() {  # 空きを待って取る (最大 60 分)。2 枚目が取れなければ 1 枚目の shard の後に同じ流れで回す
  for i in $(seq 1 60); do G=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$G"; return 0; }; sleep 60; done; return 1; }
pids=()
for s in 0 1; do
  if [ -f $PS/pred_ps_$s.parquet.done ]; then echo "shard $s は済み"; continue; fi
  if [ "$s" = 1 ] && [ ${#pids[@]} -gt 0 ] && ! G=$(scripts/gpu_pick.sh 2>/dev/null); then
    echo "2 枚目の GPU が空いていない → shard 0 の後に回す"; wait "${pids[0]}"; pids=(); G=$(pick)
  elif [ "$s" = 0 ] || [ ${#pids[@]} -eq 0 ]; then G=$(pick); fi
  echo "shard $s → GPU $G $(date +%T)"
  DGLBACKEND=pytorch CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 \
    .venv_fwd/bin/python scripts/p003_fwd_predict.py --model glacier --jobs $PS/jobs_ps_$s.parquet --out $PS/pred_ps_$s.parquet \
    > $PS/gen_shard$s.log 2>&1 &
  pids+=($!)
  sleep 60
done
for p in "${pids[@]}"; do wait "$p"; done
for s in 0 1; do test -f $PS/pred_ps_$s.parquet.done || { echo "shard $s の .done が無い"; exit 1; }; done
echo "生成済み $(date +%T) → peak store"
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p140/pp_ps.py
test -f $PS/pp_ps.npz
echo "p140-gen 完了 $(date +%T)"
