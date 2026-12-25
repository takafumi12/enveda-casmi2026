#!/usr/bin/env bash
# PROP-113 段 0 の地図の走り直し (10-30、p113-s0map が mm2a_1 の identity で落ちた後)。
# 原因 = lam0・const の列を rerank_multi に渡すと tie_eps の丸め (n_act ≥ 2) が掛かり同点の割り方が変わる → p113_replay.XS.active で列を渡さない。
#  (a) 直したコードで identity の腕 (base・lam0・const) を全 8 spec で (tag id2、spec ごと 2 コア、並列)
#  (b) mm2a_1 の地図を走り直す (他の 7 spec の地図の腕は λ > 0 の合成 XS だけで直しの影響を受けないので再利用)
#  (c) 集計 (id・map) → 規則
# usage: CASMI_OWNER=PROP-113 nohup scripts/notify_run.sh p113-s0map2 data/processed/p113/logs/s0map2.log -- bash scripts/p113_s0_chain2.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
M=$(realpath data)/processed/p113; L=$M/logs; mkdir -p $L
idrun() {
  local s=$1
  if [ -f $M/replay/$s/id2/ranks.parquet ]; then echo "$s id2 は済み"; return 0; fi
  rm -rf $M/replay/$s/id2
  CASMI_MAX_WORKERS=2 CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p113_replay.py --spec $s --arms id --workers 2 --tag id2 > $L/id2_$s.log 2>&1
  local r=$?; grep -h "CHECK\|identity\|ALL DONE\|Error" $L/id2_$s.log | grep -v Warn | cut -c1-300; echo "=== $(date '+%F %T') id2 $s rc $r"; return $r
}
pids=()
for s in mm2a_0 mm2a_1 mm2a_2 mb32 e180_400 rest_0 rest_1 rest_2; do idrun $s & pids+=($!); sleep 5; done
(
  s=mm2a_1
  if [ -f $M/replay/$s/map/ranks.parquet ] && [ -f $M/replay/$s/map/.p113_fixed ]; then echo "$s map は済み"; exit 0; fi
  rm -rf $M/replay/$s/map
  echo "=== $(date '+%F %T') start map $s"
  CASMI_MAX_WORKERS=16 CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p113_replay.py --spec $s --arms map --workers 16 > $L/map_$s.log 2>&1
  r=$?; grep -h "CHECK\|identity\|ALL DONE\|Error" $L/map_$s.log | grep -v Warn | cut -c1-300
  echo "=== $(date '+%F %T') map $s rc $r"; [ $r -eq 0 ] && touch $M/replay/$s/map/.p113_fixed; exit $r
) & pm=$!
bad=0
for p in "${pids[@]}"; do wait $p || bad=$((bad+1)); done
wait $pm || bad=$((bad+100))
[ $bad -eq 0 ] || { echo "CHAIN_FAILED replay (bad $bad)"; exit 2; }
.venv/bin/python - <<'EOF' || { echo "CHAIN_FAILED id2 集計"; exit 2; }
import json, os
M = os.path.realpath('data') + '/processed/p113/replay'
out = {}
for s in ['mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'rest_0', 'rest_1', 'rest_2']:
    m = json.load(open(f'{M}/{s}/id2/meta.json'))
    out[s] = dict(n_mol=m['n_mol'], identity_post_str=m['identity'], check=m['check'])
ok = all(v['identity_post_str'] and all(c['n_diff_c19'] == 0 and c['n_diff_post'] == 0 and c['consistent'] for c in v['check'].values()) for v in out.values())
out['all_identity_ok'] = ok
os.makedirs('experiments/evidence/p113-g0pre', exist_ok=True)
json.dump(out, open('experiments/evidence/p113-g0pre/id2.json', 'w'), indent=1)
print('id2 all_identity_ok', ok)
assert ok
EOF
CASMI_MAX_WORKERS=16 CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p113_map.py --stage id > $L/agg_id.log 2>&1 || { echo "CHAIN_FAILED map id"; tail -5 $L/agg_id.log; exit 2; }
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p113_map.py --stage map > $L/agg_map.log 2>&1 || { echo "CHAIN_FAILED map map"; tail -5 $L/agg_map.log; exit 2; }
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p113_rule.py > $L/rule.log 2>&1 || { echo "CHAIN_FAILED rule"; tail -5 $L/rule.log; exit 2; }
tail -6 $L/rule.log
echo "p113-s0map2 DONE"
