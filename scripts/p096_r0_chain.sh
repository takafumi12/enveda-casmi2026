#!/usr/bin/env bash
# PROP-096 段 0-c/0-d の chain: Q の 4 net の学習の終わりを成果物で待ち → Q の logits → c (ラベルなし) → R の 7 panel → 採点。
#   nohup scripts/notify_run.sh p096-r0 data/processed/p096/logs/r0_chain.log -- scripts/p096_r0_chain.sh &
# 失敗は set -e で止まり notify_run が FAILED を attention に書く。待ちは成果物 (last.pt 4 本) の存在で判定する (pgrep は使わない)。
set -euo pipefail
cd "$(dirname "$0")/.."
F=data/processed/p096/fpnet
L=data/processed/p096/logs
need=("$F/fp_single_all_q_s7_last.pt" "$F/fp_merged_all_q_s7_last.pt" "$F/fp_single_all_q_s17_last.pt" "$F/fp_merged_all_q_s17_last.pt")
for i in $(seq 1 144); do   # 最大 12 h
  ok=1; for f in "${need[@]}"; do [ -s "$f" ] || ok=0; done
  [ $ok -eq 1 ] && break
  sleep 300
done
for f in "${need[@]}"; do test -s "$f"; done
sleep 30   # last の書き込みの終わりを待つ
echo "=== $(date '+%F %T') 学習の終わりを確認。80k に達したか:"
.venv/bin/python -c "
import json,glob
for p in sorted(glob.glob('$F/fp_*_all_q_s*.json')):
    d=json.load(open(p)); h=d['hist'][-1]; print(p.split('/')[-1], 'last step', h['step'], 'val', round(h['val_hardneg_top1'],4), 'best', round(d['best_val_hardneg_top1'],4))
"
pick() { for k in $(seq 1 60); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
G=$(pick)
echo "=== $(date '+%F %T') Q の logits (GPU $G)"
for s in 7 17; do
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p096_qlogits.py --tag q_s$s \
    --single $F/fp_single_all_q_s${s}_last.pt --merged $F/fp_merged_all_q_s${s}_last.pt
done
echo "=== $(date '+%F %T') c (ラベルを見ない、E180 1,572)"
for p in e180_400 e180_rest1172; do
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p096_rmeter.py --panel $p --c 1.0 --c-only
done
C=$(scripts/run_limited.sh --cores 1 .venv/bin/python -c "
import json, numpy as np, os
r = {}
for p in ('e180_400', 'e180_rest1172'):
    r.update(json.load(open(f'data/processed/p096/r0/c_{p}.json'))['ratio'])
c = float(np.median(list(r.values())))
assert len(r) > 1500 and 0.2 < c < 5, (len(r), c)
os.makedirs('experiments/evidence/p096-r0', exist_ok=True)
json.dump(dict(c=c, n=len(r), q10=float(np.quantile(list(r.values()), 0.1)), q90=float(np.quantile(list(r.values()), 0.9))), open('experiments/evidence/p096-r0/c.json', 'w'), indent=1)
print(f'{c:.6f}')
" | tail -n 1)
echo "c = $C"
.venv/bin/python scripts/exp.py log --json "{\"id\": \"p096-c\", \"date\": \"$(date +%F)\", \"track\": \"retrieval\", \"prop\": \"PROP-096\", \"hypothesis\": \"段 0-d: AB + Q の混ぜ方の尺度 c を p096-prereg0 の規則で固定 (E180 1,572 の SD(z_AB)/SD(z_Q) の中央値、ラベルを見ない)\", \"config_delta\": \"なし (尺度の計算)\", \"harness\": \"analysis\", \"versions\": {\"split\": \"-\", \"candidate_db\": \"-\", \"preprocess\": \"-\", \"rdkit\": \"2025.3.6 (.venv_fwd)\"}, \"metric\": {\"c\": $C}, \"verdict\": \"adopted-info\", \"links\": {\"evidence\": \"experiments/evidence/p096-r0/c.json\", \"script\": \"scripts/p096_r0_chain.sh\"}, \"notes\": \"R の採点の前に chain が自動で記録\"}"
for p in e180_400 e180_rest1172 mb116 j_np j_e180 j_alt h; do
  echo "=== $(date '+%F %T') R $p"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_rmeter.py --panel $p --c "$C" \
    > $L/r0_$p.log 2>&1 || { tail -n 30 $L/r0_$p.log; exit 1; }
  grep -v '^  r0' $L/r0_$p.log | tail -n 3 | cut -c1-400
done
echo "=== $(date '+%F %T') 採点"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p096_rmeter_score.py
echo "=== $(date '+%F %T') DONE"
