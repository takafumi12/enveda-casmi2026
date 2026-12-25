#!/usr/bin/env bash
# PROP-097 段 0 + 段 1: E180 の proxy GL (GPU) → 再生 3 panel (CPU) → 採点 → smoke (GPU)
#   nohup scripts/notify_run.sh p097-s0 data/processed/p097/logs/chain.log -- bash scripts/p097_chain.sh &
# 成否は成果物で決める (ログの grep で成功を判定しない): n1_gl_raw.json・p097_meta.json の check・g0.json・smoke.json の pass_*
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
D=data/processed/p097; L=$D/logs; mkdir -p $L
fail() { echo "[p097 chain] FAILED: $1"; exit 1; }
echo "[p097 chain] start $(date)"
need_gl=""
for p in e180_400 e180_rest1172 mb116; do [ -s $D/n1gl/$p/n1_gl_raw.json ] || need_gl="$need_gl --panel $p"; done
if [ -n "$need_gl" ]; then
  G=$(scripts/gpu_pick.sh) || fail "空いている GPU が無い"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p097_gl.py $need_gl >> $L/gl.log 2>&1 || fail "proxy GL (logs: $L/gl.log)"
fi
for p in e180_400 e180_rest1172 mb116; do [ -s $D/n1gl/$p/n1_gl_raw.json ] || fail "n1_gl_raw.json が無い: $p"; done
for p in e180_400 e180_rest1172 mb116; do
  if [ ! -s $D/replay/$p/p097_variants.parquet ]; then
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p097_replay.py --panel $p >> $L/replay_$p.log 2>&1 || fail "再生 $p (logs: $L/replay_$p.log)"
  fi
  .venv/bin/python -c "import json,sys; c=json.load(open('$D/replay/$p/p097_meta.json'))['check']; sys.exit(0 if (c['identity_1'] and c['identity_2'] and c['identity_3'] and c['nonzero']['ok']) else 1)" || fail "identity / 非ゼロ: $p"
done
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p097_score.py >> $L/score.log 2>&1 || fail "採点 (logs: $L/score.log)"
[ -s experiments/evidence/p097-g0/g0.json ] || fail "g0.json が無い"
G=$(scripts/gpu_pick.sh) || fail "空いている GPU が無い (smoke)"
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p097_s1_smoke.py >> $L/s1.log 2>&1 || fail "smoke (logs: $L/s1.log)"
.venv/bin/python -c "import json,sys; r=json.load(open('experiments/evidence/p097-s1/smoke.json')); sys.exit(0 if (r['pass_commit'] is True and r['pass_fault'] is True and r['pass_time'] is True) else 1)" || fail "smoke の pass が False"
echo "[p097 chain] done $(date)"
