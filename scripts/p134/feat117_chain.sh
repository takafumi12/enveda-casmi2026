#!/usr/bin/env bash
# PROP-134 段 2 (c): A の窓・候補の特徴 (p117_feat --up1) を H・EV1・守り (mm2a_0〜2・mb32・e180_400・e180_rest1172) に、Q_up1 の z と up1 の除きで (CPU 30 コア ~2.2 h)。
# 前提: scripts/p134/qz_up1.py (p134/qz)・ev1_panel.py (p134/panels/ev1)・libwork.py (p134/libwork、P116_WORK)。identity は feat117_id.py で済み。
#   CASMI_OWNER=PROP-134 nohup scripts/notify_run.sh p134-feat117 data/processed/p134/logs/feat117.log -- bash scripts/p134/feat117_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
P=$(realpath data)/processed/p134
export P116_WORK=$P/libwork
[ -s $P/qz/ev1_up1.npz ] && [ -s $P/panels/ev1/meta.parquet ] && [ -e $P/libwork/spec_off.npy ] || { echo "CHAIN_FAILED: 前提が無い"; exit 1; }
echo "=== $(date '+%F %T') p134-feat117 start"
# 11-07 の 1 回目は h の候補 0 件 35/1990 の assert (1% の線) で落ちた: 35 は PubChem の窓が空の分子で、11-01 の旧の h と同じ 35。
# 線を「窓が空でないのに 0 件」に直し、E180 を 1,572 に (lane e180_rest1172) 足したので、identity と e180_rest1172 の smoke を前に回す
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p117_feat.py --lanes h,mm2a_0,mb32 --max 20 --tag id \
  --out $P/feat117_id > $P/logs/p117_id.log 2>&1 && scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p134/feat117_id.py \
  || { tail -n 8 $P/logs/p117_id.log | cut -c1-400; echo "CHAIN_FAILED: identity"; exit 1; }
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p117_feat.py --up1 --lanes e180_rest1172 --max 30 --tag smoke2 \
  --out $P/feat117 > $P/logs/p117_up1_smoke2.log 2>&1 \
  || { tail -n 8 $P/logs/p117_up1_smoke2.log | cut -c1-400; echo "CHAIN_FAILED: smoke e180_rest1172"; exit 1; }
grep -a "done {\|候補 0 件" $P/logs/p117_up1_smoke2.log | cut -c1-300
CASMI_MAX_WORKERS=30 scripts/run_limited.sh --cores 30 .venv_fwd/bin/python scripts/p117_feat.py --up1 \
  --lanes h,ev1,mm2a_0,mm2a_1,mm2a_2,mb32,e180_400,e180_rest1172 --out $P/feat117 > $P/logs/feat117_run.log 2>&1 \
  || { tail -n 8 $P/logs/feat117_run.log | cut -c1-400; echo "CHAIN_FAILED: p117_feat"; exit 1; }
grep -a "up1 の除き\|done {\|不成立\|候補 0 件" $P/logs/feat117_run.log | cut -c1-400
mkdir -p experiments/evidence/p134-feat
python3 - <<PY
import json; m=json.load(open('$P/feat117/meta.json'))
json.dump(m, open('experiments/evidence/p134-feat/feat117_meta.json','w'), indent=1, ensure_ascii=False)
print({k:(v['n'],v['rows'],len(v['skip_zero_z'])) for k,v in m['lanes'].items()})
PY
echo "=== $(date '+%F %T') p134-feat117 DONE"
