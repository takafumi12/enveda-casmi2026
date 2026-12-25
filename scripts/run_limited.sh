#!/usr/bin/env bash
# 計算ジョブを CPU 上限つきで起動するラッパー (2026-10-02 導入: p002_spectral.py --workers 30 が
# 80 コアを飽和させ ssh が不安定化した事故の再発防止)。
#
#   scripts/run_limited.sh [--cores N] <command...>
#
# - taskset で使えるコアを N 本に固定する (既定 24 本、上限 32 本)。開始位置は既定で自動 (走行中の run_limited と重ならない 8 刻みの範囲)、CASMI_CPU_FIRST で固定もできる。
#   コア 0-7 は ssh・shell・他利用者用に常に空ける。子プロセス・worker も affinity を継承する
# - nice 15 で優先度を下げる
# - BLAS/OpenMP のスレッド数を 1 に固定し (worker × スレッドの爆発防止)、CASMI_MAX_WORKERS=N を渡す
#   (スクリプトは worker 数の既定値にこれを使う)
# - 1 プロセスあたりの仮想メモリを CASMI_MEM_GB (既定 48 GB、GPU ジョブは 0 = 無効) に制限する (prlimit --as)。worker も各自この上限を継承
#   (2026-10-02: spawn 子が NB 全体を再実行し 80 worker × 8 GB で RAM 368 GB に達した事故の再発防止)
# cgroup v1 環境のため systemd-run の CPUQuota は効かない → affinity で物理的に上限を掛ける。
set -euo pipefail
CORES=${CASMI_CORES:-24}
if [ "${1:-}" = "--cores" ]; then CORES=$2; shift 2; fi
MAX=32
[ "$#" -gt 0 ] || { echo "使い方: scripts/run_limited.sh [--cores N] <command...>" >&2; exit 2; }
# 2026-11-03: / が満杯で PROP-125 の smoke が途中で落ちた → 空きが CASMI_DISK_MIN_GB (既定 10) 未満なら起動しない (scripts/disk_guard.py)
_free=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
if [ "${_free:-0}" -lt "${CASMI_DISK_MIN_GB:-10}" ]; then
  echo "run_limited: / の空き ${_free}G < ${CASMI_DISK_MIN_GB:-10}G のため起動しない (scripts/disk_guard.py status で掃除の対象を確認)" >&2; exit 2
fi
# 2026-11-03: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) は空きが無いと空文字になり、GPU ジョブが黙って CPU で走った (PROP-128)
# → GPU ジョブ (CASMI_MEM_GB=0) で CUDA_VISIBLE_DEVICES が空なら起動しない。CPU で走らせたいときは CASMI_ALLOW_CPU=1
if [ "${CASMI_MEM_GB:-}" = "0" ] && [ -n "${CUDA_VISIBLE_DEVICES+x}" ] && [ -z "$CUDA_VISIBLE_DEVICES" ] && [ "${CASMI_ALLOW_CPU:-0}" != "1" ]; then
  echo "run_limited: GPU ジョブ (CASMI_MEM_GB=0) なのに CUDA_VISIBLE_DEVICES が空 (gpu_pick.sh が空きなしで失敗した見込み) のため起動しない" >&2; exit 2
fi
# 2026-10-20: 起動する .py/.sh が worktree のパスを含むなら起動しない (worktree は閉じると消える。scripts/wt_refs.py)。
# 検査は main の版を使う (古い branch の worktree からの起動でも効く)
_main="$(dirname "$(cd "$(dirname "$0")" && cd "$(git rev-parse --git-common-dir)" && pwd)")"   # git 2.25 には --path-format が無い
_files=(); for a in "$@"; do case "$a" in *.py|*.sh) [ -f "$a" ] && _files+=("$a") ;; esac; done
if [ ${#_files[@]} -gt 0 ] && [ -f "$_main/scripts/wt_refs.py" ]; then
  python3 "$_main/scripts/wt_refs.py" files "${_files[@]}" || exit 2
fi
if [ -n "${CASMI_CPU_FIRST:-}" ]; then
  FIRST=$CASMI_CPU_FIRST
else
  # 既定は自動配置: 走行中の run_limited 配下 (CASMI_LIMITED=1 の process) が使うコアを数え、
  # 8 刻みの開始位置のうち重なりが最小の範囲を選ぶ (2026-10-04: PROP-010 と PROP-011 が同じ 8-23 に重なった)
  # 2026-11-03: 同時に起動すると exec の前の process は CASMI_LIMITED を持たず、全部が同じ範囲を選んだ (p124 の chain が CPU 16% で詰まる)
  # → 選ぶところを flock で直列にし、選んだ範囲を pid (= exec 後のジョブの pid) つきで予約する。予約は pid が死ねば無効
  FIRST=$(CORES=$CORES RL_PID=$$ flock /tmp/casmi_run_limited.lock python3 - <<'EOF'
import os
n, k, me = os.cpu_count(), int(os.environ["CORES"]), os.environ["RL_PID"]
rdir = "/tmp/casmi_run_limited"
os.makedirs(rdir, exist_ok=True)
use = [0] * n
reserved = set()
for f in os.listdir(rdir):
    pid, _, rng = f.partition("_")
    if not os.path.exists(f"/proc/{pid}"):
        try: os.remove(os.path.join(rdir, f))
        except OSError: pass
        continue
    a, _, b = rng.partition("-")
    reserved.add(pid)
    for c in range(int(a), int(b) + 1):
        use[c] += 1
for pid in filter(str.isdigit, os.listdir("/proc")):
    if pid in reserved:
        continue
    try:
        if b"CASMI_LIMITED=1" not in open(f"/proc/{pid}/environ", "rb").read():
            continue
        for l in open(f"/proc/{pid}/status"):
            if l.startswith("Cpus_allowed_list:"):
                for part in l.split(":")[1].strip().split(","):
                    a, _, b = part.partition("-")
                    for c in range(int(a), int(b or a) + 1):
                        use[c] += 1
    except OSError:
        pass
starts = [s for s in range(8, n - k + 1, 8)] or [8]
first = min(starts, key=lambda s: (sum(use[s:s + k]), s))
open(os.path.join(rdir, f"{me}_{first}-{first + k - 1}"), "w").close()
print(first)
EOF
)
fi
if [ "$CORES" -gt "$MAX" ]; then
  echo "🔴 --cores $CORES は上限 $MAX を超える (ssh 安定のため)。$MAX 以下にせよ" >&2; exit 2
fi
LAST=$((FIRST + CORES - 1))
NPROC=$(nproc)
[ "$LAST" -lt "$NPROC" ] || { echo "🔴 コア範囲 $FIRST-$LAST が nproc=$NPROC を超える" >&2; exit 2; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
       POLARS_MAX_THREADS=$CORES RAYON_NUM_THREADS=$CORES CASMI_MAX_WORKERS=$CORES CASMI_LIMITED=1
MEM_GB=${CASMI_MEM_GB:-48}
[ "$MEM_GB" -le 128 ] || { echo "🔴 CASMI_MEM_GB=$MEM_GB は上限 128 を超える" >&2; exit 2; }
echo "[run_limited] cores=$FIRST-$LAST ($CORES) nice=15 threads/worker=1 mem/proc=${MEM_GB}GB : $*" >&2
if [ "$MEM_GB" -eq 0 ]; then
  # GPU ジョブ (CUDA は巨大な仮想アドレスを予約するので --as と両立しない) は CASMI_MEM_GB=0 で外す。
  # その場合は cpu_guard の空きメモリ gate だけが効く
  echo "[run_limited] ⚠️ メモリ上限なし (CASMI_MEM_GB=0、GPU ジョブ用)" >&2
  exec taskset -c "$FIRST-$LAST" nice -n 15 "$@"
fi
exec prlimit --as=$((MEM_GB * 1024 * 1024 * 1024)) -- taskset -c "$FIRST-$LAST" nice -n 15 "$@"
