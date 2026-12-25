#!/usr/bin/env bash
# PROP-067 学習 → 評価の chain (p067-prereg の後)。前処理 (p067_prep.sh) の完了を待ってから:
#   主 3 本 (F25_s1・F50_s1・F25_s2) を GPU 1-3 で並走 → 最初に空いた GPU で副 F25Na_s1
#   各 arm の後: valsplit (E・O / MSG の val loss) → export → GL の点付け (p067_eval_gl.py score)
#   主 3 本の後: judge (O,F25_s1,F25_s2,F50_s1) → replay (E180・MB116) → score。F25Na の後: judge を Na 込みで再実行
# コア: 学習 7 (loader 6) × 3 + 点付け 3 = 24 以内。CASMI_CPU_FIRST で重ならないように置く
# 実行: P67_RUN_TAG=chain4 nohup scripts/notify_run.sh p067-chain4 data/processed/p067/logs/chain4.log -- bash scripts/p067_chain.sh &
# ログの名前には run の印 P67_RUN_TAG を付ける (上書きで証拠が消えないように、2026-10-15 司令)。既にある名前なら止める
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
L=data/processed/p067/logs
EV=experiments/evidence/p067-train
mkdir -p "$L" "$EV"
log() { echo "[p067 chain $(date +%H:%M:%S)] $*"; }
RT=${P67_RUN_TAG:?run の印 P67_RUN_TAG を付ける (例 chain4)}
ls "$L/${RT}_"* >/dev/null 2>&1 && { log "run の印 $RT のログが既にある"; exit 3; }

# 前処理の完了を待つ (成果物で判定、prep が終端を書かずに消えたら止める)
until grep -q "prep done" "$L/prep.log" 2>/dev/null; do
  if ! pgrep -f "bash scripts/p067_prep[.]sh" >/dev/null; then
    grep -q "prep done" "$L/prep.log" || { log "前処理が完了せずに終わった"; exit 4; }
  fi
  sleep 120
done
log "前処理 完了"; cat experiments/evidence/p067-data/magma_cover.json

gpu_free() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1!=0 && $2<1000 {print $1}'; }

run_arm() {   # $1 tag $2 arm $3 seed $4 gpu $5 cpu_first
  local tag=$1 arm=$2 seed=$3 gpu=$4 cf=$5
  log "train $tag ($arm, seed $seed) on GPU $gpu cores $cf+"
  CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 CASMI_CPU_FIRST=$cf CASMI_MAX_WORKERS=6 \
    scripts/run_limited.sh --cores 7 bash scripts/p067_train.sh "$arm" "$seed" "$tag" > "$L/${RT}_train_$tag.log" 2>&1 || { log "train $tag FAILED"; return 1; }
  CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 CASMI_CPU_FIRST=$cf \
    scripts/run_limited.sh --cores 3 .venv_fwd/bin/python scripts/p067_valsplit.py --tag "$tag" --arm "$arm" > "$L/${RT}_valsplit_$tag.log" 2>&1 || log "valsplit $tag FAILED (続行)"
  CASMI_CPU_FIRST=$cf scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p067_eval_gl.py --stage export --tag "$tag" > "$L/${RT}_export_$tag.log" 2>&1 || { log "export $tag FAILED"; return 1; }
  CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 CASMI_CPU_FIRST=$cf \
    scripts/run_limited.sh --cores 3 .venv_fwd/bin/python scripts/p067_eval_gl.py --stage score --tag "$tag" --ckpt "data/processed/p067/ckpt/$tag.pt" > "$L/${RT}_score_$tag.log" 2>&1 || { log "score $tag FAILED"; return 1; }
  log "arm $tag 完了"
}

cf_of() { case $1 in 1) echo 8;; 2) echo 15;; *) echo 22;; esac; }
mapfile -t G < <(gpu_free)
log "空いている GPU: ${G[*]:-なし}"
[ "${#G[@]}" -ge 2 ] || { log "空き GPU が 2 枚未満"; exit 5; }
declare -A PID GPU_OF ALL_PID DONE_PID
QUEUE=("F25_s1 F25 1" "F50_s1 F50 1" "F25_s2 F25 2" "F25Na_s1 F25Na 1")   # 主が先、副 F25Na は最後
FREE=("${G[@]:0:3}")
while [ "${#QUEUE[@]}" -gt 0 ]; do
  # 空いた GPU を回収
  for t in "${!PID[@]}"; do
    if ! kill -0 "${PID[$t]}" 2>/dev/null; then FREE+=("${GPU_OF[$t]}"); DONE_PID[$t]=1; unset 'PID[$t]'; fi
  done
  while [ "${#FREE[@]}" -gt 0 ] && [ "${#QUEUE[@]}" -gt 0 ]; do
    g=${FREE[0]}; FREE=("${FREE[@]:1}")
    set -- ${QUEUE[0]}; QUEUE=("${QUEUE[@]:1}")
    run_arm "$1" "$2" "$3" "$g" "$(cf_of "$g")" & PID[$1]=$!; GPU_OF[$1]=$g; ALL_PID[$1]=$!
  done
  [ "${#QUEUE[@]}" -gt 0 ] && sleep 60
done
# 主 3 本の終わりを待って判定
for t in F25_s1 F50_s1 F25_s2; do
  [ -n "${ALL_PID[$t]:-}" ] && wait "${ALL_PID[$t]}"
done
for t in F25_s1 F50_s1 F25_s2; do [ -f "experiments/evidence/p067-eval/score_$t.json" ] || { log "$t の点付けが無い"; exit 6; }; done
log "judge (主)"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p067_judge.py --tags O,F25_s1,F25_s2,F50_s1 > "$L/${RT}_judge_main.log" 2>&1 || { log "judge FAILED"; exit 7; }
log "replay"
CASMI_MAX_WORKERS=6 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python scripts/p067_replay.py --stage replay --tags O,F25_s1,F25_s2,F50_s1 > "$L/${RT}_replay.log" 2>&1 \
  && scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p067_replay.py --stage score --tags O,F25_s1,F25_s2,F50_s1 > "$L/${RT}_replay_score.log" 2>&1 \
  || log "replay FAILED (補助、判定は続行)"
log "主の判定まで完了 → F25Na を待つ"
[ -n "${ALL_PID[F25Na_s1]:-}" ] && wait "${ALL_PID[F25Na_s1]}"
if [ -f experiments/evidence/p067-eval/score_F25Na_s1.json ]; then
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p067_judge.py --tags O,F25_s1,F25_s2,F50_s1,F25Na_s1 > "$L/${RT}_judge_all.log" 2>&1 || log "judge (Na 込み) FAILED"
fi
log "chain done"
