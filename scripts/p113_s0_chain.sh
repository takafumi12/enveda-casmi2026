#!/usr/bin/env bash
# PROP-113 段 0 の地図 (viii): 合成 XS の格子 (lam0・const の identity + 1,800 腕) を 8 spec で再生 (2 列 × 16 コア) → 集計 → 規則 (ix)。
# 走り直し: ranks.parquet のある spec は飛ばす。
# usage: CASMI_OWNER=PROP-113 nohup scripts/notify_run.sh p113-s0map data/processed/p113/logs/s0map.log -- bash scripts/p113_s0_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
M=$(realpath data)/processed/p113; L=$M/logs; mkdir -p $L
lane() {
  local rc=0
  for s in "$@"; do
    if [ -f $M/replay/$s/map/ranks.parquet ]; then echo "$s は済み"; continue; fi
    rm -rf $M/replay/$s/map
    echo "=== $(date '+%F %T') start $s"
    CASMI_MAX_WORKERS=16 CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p113_replay.py --spec $s --arms map --workers 16 > $L/map_$s.log 2>&1
    r=$?; grep -h "CHECK\|identity\|ALL DONE\|Error" $L/map_$s.log | grep -v Warn | cut -c1-300
    echo "=== $(date '+%F %T') $s rc $r"; [ $r -eq 0 ] || rc=$r
  done
  return $rc
}
lane mm2a_0 mm2a_1 mm2a_2 mb32 & a=$!
sleep 60
lane e180_400 rest_0 rest_1 rest_2 & b=$!
wait $a; ra=$?; wait $b; rb=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ] || { echo "CHAIN_FAILED replay ($ra $rb)"; exit 2; }
CASMI_MAX_WORKERS=16 CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p113_map.py --stage id > $L/agg_id.log 2>&1 || { echo "CHAIN_FAILED map id"; tail -5 $L/agg_id.log; exit 2; }
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p113_map.py --stage map > $L/agg_map.log 2>&1 || { echo "CHAIN_FAILED map map"; tail -5 $L/agg_map.log; exit 2; }
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p113_rule.py > $L/rule.log 2>&1 || { echo "CHAIN_FAILED rule"; tail -5 $L/rule.log; exit 2; }
tail -6 $L/rule.log
echo "p113-s0map DONE"
