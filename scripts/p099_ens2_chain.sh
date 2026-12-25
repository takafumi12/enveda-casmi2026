#!/usr/bin/env bash
# PROP-099 案 B の後段 (p099-ens-rule を通ったときだけ): 平均の head の枠 (4 panel) → (i) の全段の再生 (w 0.3 固定、E180・MB116) →
# Dataset と NB を平均の head に差し替え → smoke (可視・故障注入・E180 400・jnp_c1 を cell 4 まで) → 照合。
#   nohup scripts/notify_run.sh p099-ens2 data/processed/p099/logs/ens2_chain.log -- scripts/p099_ens2_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p099/logs
MR=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
python3 -c "import json,sys;d=json.load(open('experiments/evidence/p099-ens/floor.json'));print('pass_ens', d['pass_ens'], d['e15'], d['two_floor']);sys.exit(0 if d['pass_ens'] else 3)" \
  || { echo "止め線が発火 → 出さずに閉じる (後段は回さない)"; exit 0; }
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
ENS=_s1,_s2,_s3,_s4,_s5
for p in e180_400 jnp_c1 mb116 e180_rest1172; do
  [ -s data/processed/p099/frame/${p}_ens.json ] && continue
  G=$(pick); echo "=== $(date '+%F %T') frame ens $p (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p099_frame.py --panel $p \
    --ens $ENS --out-tag _ens > $L/frame_ens_$p.log 2>&1 || { tail -n 20 $L/frame_ens_$p.log; exit 1; }
  tail -n 1 $L/frame_ens_$p.log | cut -c1-250
done
export P099_SUF=_ens
echo "=== $(date '+%F %T') replay (w 0.3 固定)"
.venv/bin/python scripts/p099_replay.py --stage select
CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p099_replay.py --stage cands > $L/ens_cands.log 2>&1 || { tail -n 20 $L/ens_cands.log; exit 1; }
G=$(pick)
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p099_replay.py --stage gpu > $L/ens_gpu.log 2>&1 || { tail -n 20 $L/ens_gpu.log; exit 1; }
for p in e180_400 e180_rest1172 mb116; do
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p099_replay.py --stage replay --panel $p \
    > $L/ens_replay_$p.log 2>&1 || { tail -n 20 $L/ens_replay_$p.log; exit 1; }
  tail -n 1 $L/ens_replay_$p.log | cut -c1-200
done
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p099_replay.py --stage score > $L/ens_score.log 2>&1 || { tail -n 20 $L/ens_score.log; exit 1; }
grep -E '"(delta|passed|pass_i)"' $L/ens_score.log | head -12
unset P099_SUF
echo "=== $(date '+%F %T') Dataset・NB を平均の head に"
scripts/run_limited.sh --cores 2 .venv_gpu/bin/python scripts/p099_make_nb.py --heads $ENS > $L/ens_mknb.log 2>&1 || { tail -n 20 $L/ens_mknb.log; exit 1; }
tail -n 1 $L/ens_mknb.log
NB=data/processed/kaggle_push/casmi26-p099-src/casmi26-p099.ipynb
DS=data/processed/kaggle_assets/casmi26-p099-msa
SM=data/processed/p099/smoke_ens; mkdir -p $SM
C4='V17_PATCH = "'
python3 - <<PY
import json
s=json.dumps(json.load(open('$NB'))); assert s.count("P099_W='0.3'")==1
open('$SM/nb_w0.ipynb','w').write(s.replace("P099_W='0.3'","P099_W='0'"))
PY
run() {  # name comp nb
  local name=$1 comp=$2 nb=$3
  [ -f $SM/$name/run.json ] && { echo "skip $name"; return 0; }
  G=$(pick); echo "=== $(date '+%F %T') smoke $name (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python $MR/scripts/p096_nbrun.py --nb $nb --comp $comp \
    --work $SM/$name --input casmi26-p099-msa=$DS --stop-after "$C4" > $L/smoke_ens_$name.log 2>&1 || true
  python3 -c "import json;d=json.load(open('$SM/$name/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:160], round(d.get('secs',0)))"
}
run visible data/raw $NB
run fault_w0 data/raw $SM/nb_w0.ipynb
run e180_400 $MR/data/processed/p033/panels/e180_400 $NB
run jnp_c1 $MR/data/processed/p093/diag/jnp_c1/comp $NB
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p099_smoke_ens.py > $L/smoke_ens_cmp.log 2>&1 || { tail -n 20 $L/smoke_ens_cmp.log; exit 1; }
grep -E '"(qz_pass|rate|pass_all)"' $L/smoke_ens_cmp.log
echo "=== $(date '+%F %T') DONE"
