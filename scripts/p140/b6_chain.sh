#!/usr/bin/env bash
# PROP-140 考察 (考察レビュー 2 巡目 B6 (b)、記述、CPU): base (NPX) と腕 F の両方から族 22 + views 7 の 29 列 (Q_up1 由来) を抜いた C を学び直し、
#   F− − B− が F − base より大きくなるかを読む (読み方は PROP-140 §7.6 に値の前に登録)。
#   (1) scripts/p140/s1.py --stage arm --alt b6base|b6F の 20 本 (NPX_r{1,2,3,4,6}_h{0,1}、各 8 seed、2 本ずつ並行、各 8 コア = 計 16、PROP-143 と並ぶため)
#   (2) --stage b6 → experiments/evidence/p140-s1/b6.json (m21 の数えを含む)、分子ごと data/processed/p140/s1/ev1_b6.parquet
#   python3 scripts/attention.py claim p140-b6 --owner PROP-140
#   CASMI_OWNER=PROP-140 nohup scripts/notify_run.sh p140-b6 data/processed/p140/logs/b6_chain.log -- bash scripts/p140/b6_chain.sh &
# 完了: log 末尾の「p140-b6 完了」。失敗は「🔴」の行と段の log の末尾。済んだ腕は pred.pkl の有無で飛ばす (再起動できる)
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
trap 'rc=$?; echo "🔴 b6_chain 失敗 (行 $LINENO、exit $rc): $BASH_COMMAND $(date +%T)"' ERR
P=$(realpath data)/processed
L=$P/p140/logs
mkdir -p $L
step() { local lg=$1; shift; local rc=0; "$@" > "$lg" 2>&1 || rc=$?
  if [ $rc -ne 0 ]; then echo "🔴 段の失敗 (exit $rc): $* → $lg の末尾:"; tail -n 25 "$lg"; fi; return $rc; }
waitp() { local rc=0; wait "$1" || rc=$?
  if [ $rc -ne 0 ]; then echo "🔴 背景の段の失敗 (pid $1、exit $rc) → $2 の末尾:"; tail -n 25 "$2"; fi; return $rc; }
arm() {   # arm <alt> <NAME>
  step $L/b6_arm_$1_$2.log env CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p140/s1.py --stage arm --alt $1 --arm $2
}
echo "=== $(date '+%F %T') p140-b6 start"
JOBS=()
for a in b6base b6F; do for r in r1 r2 r3 r4 r6; do for h in 0 1; do JOBS+=("$a NPX_${r}_h${h}"); done; done; done
i=0
while [ $i -lt ${#JOBS[@]} ]; do
  pids=(); lgs=()
  for k in 0 1; do
    [ $((i + k)) -lt ${#JOBS[@]} ] || break
    set -- ${JOBS[$((i + k))]}
    arm $1 $2 & pids+=($!); lgs+=($L/b6_arm_$1_$2.log); sleep 20
  done
  for k in "${!pids[@]}"; do waitp "${pids[$k]}" "${lgs[$k]}"; done
  i=$((i + 2))
  echo "=== $(date '+%F %T') 腕 $i/${#JOBS[@]}"
done
step $L/b6_judge.log env CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p140/s1.py --stage b6
tail -n 4 $L/b6_judge.log
echo "=== $(date '+%F %T') p140-b6 完了"
