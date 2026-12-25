#!/usr/bin/env bash
# PROP-147 段 4 の smoke を欄ごとに回す (tag p147-smoke)。欄 = experiments/evidence/p147-s4/g3p_final.json の entries で ship (d > −0.010) の欄 + p147ap。
# 2 列の queue (列 1: p147b2 → p147b3n → p147ap、列 2: p147b2o → p147b3c) で scripts/p147_smoke_chain.sh を回す (器のロックと空き GPU の数で
# 実際の並びは器が決める)。全欄が通ったら scripts/p147/smoke_final.py --cross (B2 守りなし ≠ B2+守り・各欄 ≠ δ_R)。完了 = log の最後が "p147-smoke DONE"
#   python3 scripts/attention.py claim p147-smoke --owner PROP-147
#   CASMI_OWNER=PROP-147 nohup scripts/notify_run.sh p147-smoke data/processed/p147/logs/smoke.log -- bash scripts/p147/s4_smoke_all.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
L=data/processed/p147/logs/smoke; mkdir -p $L
G=experiments/evidence/p147-s4/g3p_final.json
[ -s $G ] || { echo "$(date '+%F %T') CHAIN_FAILED: $G が無い"; exit 2; }
SHIP=$(.venv/bin/python -c "import json;e=json.load(open('$G'))['entries'];print(' '.join(k for k,v in e.items() if v['ship']))")
echo "$(date '+%F %T') 出す欄 (G3′ の線を通った): $SHIP + p147ap"
q() {   # 欄...
  local k rc=0
  for k in "$@"; do
    case " $SHIP p147ap " in *" $k "*) ;; *) echo "$(date '+%F %T') $k は G3′ の止める線で出さない (smoke しない)"; continue ;; esac
    if [ -s experiments/evidence/p147-smoke/$k/final.json ]; then echo "$(date '+%F %T') $k は済み"; continue; fi
    echo "$(date '+%F %T') smoke $k 開始"
    P147_K=$k bash scripts/p147_smoke_chain.sh > $L/$k.log 2>&1
    local r=$?
    tail -n 3 $L/$k.log | cut -c1-400
    if [ $r -ne 0 ] || ! [ -s experiments/evidence/p147-smoke/$k/final.json ]; then echo "$(date '+%F %T') smoke $k 失敗 (rc $r)"; rc=1; else echo "$(date '+%F %T') smoke $k 済み"; fi
  done
  return $rc
}
q p147b2 p147b3n p147ap > $L/q1.log 2>&1 & P1=$!
sleep 120
q p147b2o p147b3c > $L/q2.log 2>&1 & P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
cat $L/q1.log $L/q2.log
[ $R1 -eq 0 ] && [ $R2 -eq 0 ] || { echo "$(date '+%F %T') CHAIN_FAILED: 欄の smoke (列 1 rc $R1・列 2 rc $R2、log $L/<欄>.log)"; exit 1; }
case " $SHIP " in *" p147b2o "*) scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p147/smoke_final.py --cross || { echo "$(date '+%F %T') CHAIN_FAILED: cross"; exit 1; } ;; *) echo "p147b2o を出さないので cross は省く" ;; esac
echo "$(date '+%F %T') p147-smoke DONE"
