#!/usr/bin/env bash
# PROP-081 chain: 走行中の p081_gl_dump.py 3 本 (main_0-2・sens_0-2) の done.json を待ち → 学習の特徴 (p081_feat --set train)。
# dump が done.json を書かずに消えたら exit 1。上限 2 時間で抜けたら exit 1 (待ちの上限で先に進まない)。
#   nohup scripts/notify_run.sh p081-feat data/processed/p081/logs/chain.log -- bash scripts/p081_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
P=data/processed/p081
names="main_0 main_1 main_2 sens_0 sens_1 sens_2"
deadline=$(( $(date +%s) + 7200 ))
while :; do
  missing=0
  for n in $names; do [ -f "$P/pred/$n/done.json" ] || missing=1; done
  [ "$missing" -eq 0 ] && break
  if ! pgrep -f "p081_gl_dum[p]" >/dev/null; then
    sleep 5
    for n in $names; do [ -f "$P/pred/$n/done.json" ] || { echo "dump が done.json を書かずに終わった: $n"; tail -n 5 $P/logs/dump_*.log; exit 1; }; done
    break
  fi
  [ "$(date +%s)" -gt "$deadline" ] && { echo "待ちの上限 (2h)"; exit 1; }
  sleep 30
done
echo "dump 完了 $(date)"
grep -h -E '"name"|max_abs_rebuilt|"sec"' $P/pred/main_?/done.json $P/pred/sens_?/done.json
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p081_feat.py --set train || exit 1
[ -s $P/feat/train.parquet ] || { echo "train.parquet が無い"; exit 1; }
echo "feat 完了 $(date)"
