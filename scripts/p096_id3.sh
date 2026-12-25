#!/usr/bin/env bash
# PROP-096 identity (3): Q の 4 net の last ckpt で、学習時と同じ val (固定の 2,048 spectrum・seed ごとの抽出) を測り直し、
# json の hist の最後の行 (step 80000) と比べる。bf16 の autocast なので |差| ≤ 0.002 (2,048 本で 4 本分) を一致とする。
#   CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) scripts/p096_id3.sh
set -euo pipefail
cd "$(dirname "$0")/.."
F=data/processed/p096/fpnet
out=experiments/evidence/p096-r0/id3.txt
: > "$out"
for s in 7 17; do for v in single merged; do
  r=$(CASMI_MEM_GB=0 CASMI_MAX_WORKERS=3 scripts/run_limited.sh --cores 3 .venv_gpu/bin/python scripts/p008_fpnet.py --half -1 --view $v --bits ahmed \
        --exclude-keys data/processed/p096/h_set.parquet --drop-j-keys --seed $s --tag _q_s$s --out-dir /tmp/p096_id3_unused \
        --eval-ckpt $F/fp_${v}_all_q_s${s}_last.pt 2>&1 | grep '^EVAL')
  ref=$(.venv/bin/python -c "import json; h=json.load(open('$F/fp_${v}_all_q_s${s}.json'))['hist'][-1]; print(h['step'], h['val_hardneg_top1'])")
  echo "$v s$s | $r | json の最後: $ref" | tee -a "$out"
done; done
.venv/bin/python - "$out" <<'EOF'
import re, sys
bad = 0
for l in open(sys.argv[1]):
    a = float(re.search(r'val_hardneg_top1 ([0-9.]+)', l).group(1)); st, b = l.split('json の最後: ')[1].split()
    ok = abs(a - float(b)) <= 0.002 and st == '80000'
    bad += not ok
    print(('OK ' if ok else 'NG ') + l.strip())
sys.exit(1 if bad else 0)
EOF
