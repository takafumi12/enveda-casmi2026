#!/usr/bin/env bash
# 空いている GPU を 1 枚選んで番号を出す (2026-10-19)。GPU は PROP ごとに割り当てず、使うジョブが起動の時点で取る
# (GPU を使わない検証は何も取らない)。CPU は scripts/run_limited.sh が走行中のジョブと重ならない範囲を自動で選ぶ。
#   CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 <cmd>
#   scripts/gpu_pick.sh --list     # 各 GPU の使用メモリ・使用率・予約を表示するだけ
# 空き = 使用メモリ < 1 GB かつ compute process なし かつ 予約なし。GPU 0 は他の利用者が使うので選ばない。
# 選んだ GPU は 10 分間予約する (main の .git/gpu_claim/<番号>、worktree からも同じ場所・git 外。ジョブがメモリを確保するまでの間に
# 別のジョブが同じ GPU を選ぶのを防ぐ)。空きが無ければ exit 1 (黙って GPU 0 や CPU に落ちない)。
set -euo pipefail
cd "$(dirname "$0")/.."
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"; mkdir -p "$CLAIM"
HOLD_S=600; SKIP=${CASMI_GPU_SKIP:-0}
now=$(date +%s)
busy_uuid=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | sort -u)
exec 9>"$CLAIM/.lock"; flock 9
pick=""
while IFS=', ' read -r idx uuid mem util; do
  claimed=0
  if [ -f "$CLAIM/$idx" ] && [ $(( now - $(stat -c %Y "$CLAIM/$idx") )) -lt $HOLD_S ]; then claimed=1; fi
  if [ "${1:-}" = "--list" ]; then
    echo "GPU $idx: ${mem} MiB, ${util} %$([ $claimed -eq 1 ] && echo ', 予約中')$([[ ",$SKIP," == *",$idx,"* ]] && echo ' (選ばない)')"
    continue
  fi
  [[ ",$SKIP," == *",$idx,"* ]] && continue
  [ "$claimed" -eq 1 ] && continue
  [ "$mem" -lt 1024 ] || continue
  grep -qxF "$uuid" <<<"$busy_uuid" && continue
  pick=$idx; break
done < <(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
[ "${1:-}" = "--list" ] && exit 0
[ -n "$pick" ] || { echo "🔴 空いている GPU が無い (scripts/gpu_pick.sh --list で確認)" >&2; exit 1; }
touch "$CLAIM/$pick"
echo "$pick"
