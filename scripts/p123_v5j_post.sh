#!/usr/bin/env bash
# PROP-123 段 0c (v5_J−) の後段: lane ごとに prep (BASE 2 本・keys) → 再生 v5j (差し替えなし、J lane は NB の submission.csv との identity = H12)
# → 再生 v5jm (BASE = e1_J−) → GL/ICE/GL2 の足し (GPU、p119_add の器、1 round。残りの欠けは採点の miss に記録) → 足した点で再生し直し → 最後に採点 (H12・H13・K5)。
# 走り直し: 済んだ段 (出力のある tag) は飛ばす。
# usage: CASMI_OWNER=PROP-123 nohup scripts/notify_run.sh p123-v5jp data/processed/p123/logs/v5jp.log -- bash scripts/p123_v5j_post.sh mm2a_0 mm2a_1 mm2a_2 [j_c1np ...]
#   J-c1x の e1_J− の点の場所は env P123_E1JX (既定 data/processed/p123/e1jx/e1j.pkl) と P123_E1JX_ROWS (行の dir、必須)
set -uo pipefail
cd "$(dirname "$0")/.."
DA=$(realpath data); D=$DA/processed/p123/v5j; L=$D/logs; O=$D/p114/replay
mkdir -p $L
TAGS=()
rep() {  # spec tag
  if [ -f $O/$1/$2/rows.parquet ]; then echo "skip replay $1/$2"; return 0; fi
  rm -rf $O/$1/$2
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p123_v5j_replay.py --spec $1 --arms promote_rel_x1.0 --tag $2 \
    > $L/rep_$1_$2.log 2>&1 || { echo "CHAIN_FAILED replay $1/$2 (log $L/rep_$1_$2.log)"; tail -n 4 $L/rep_$1_$2.log | cut -c1-800; return 1; }
  grep -h "identity\|CHECK" $L/rep_$1_$2.log | cut -c1-400
}
lane() {  # ln
  local ln=$1 ex=() fin=a0 k G
  if [ $ln = j_c1x ]; then ex=(--e1j ${P123_E1JX:-$D/../e1jx/e1j.pkl} --rows ${P123_E1JX_ROWS:?J-c1x の e1_J− の行の dir}); fi
  echo "=== $(date '+%F %T') lane $ln"
  if [ -f $D/p114/keys/v5jm_$ln.pkl ]; then echo "skip prep $ln"; else
    CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p123_v5j_prep.py --lane $ln "${ex[@]}" > $L/prep_$ln.log 2>&1 \
      || { echo "CHAIN_FAILED prep $ln (log $L/prep_$ln.log)"; tail -n 4 $L/prep_$ln.log | cut -c1-800; return 1; }
  fi
  grep -h "e1q\|n_mol" $L/prep_$ln.log | cut -c1-900
  rep v5j_$ln t0 || return 1
  rep v5jm_$ln a0 || return 1
  for k in 1; do   # 1 round だけ (r2 は足す候補が数本で、p119_add の control が batch の組の揺れで線を越えた: mm2a_1 r2 の gl2 frac_off 0.073)
    local rd=$D/add/v5jm_$ln/r$k
    if [ -f $rd/converged ]; then echo "add $ln r$k: converged"; break; fi
    if [ ! -d $rd/kwadd ]; then
      G=""; for t in $(seq 1 120); do G=$(scripts/gpu_pick.sh 2>/dev/null) && break; G=""; sleep 60; done
      [ -n "$G" ] || { echo "CHAIN_FAILED add $ln r$k: GPU が 2 h 空かない"; return 1; }
      rm -rf $rd
      CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p123_v5j_add.py --lane $ln --round $k \
        --meta5 $O/v5j_$ln/t0/meta.json --metam $O/v5jm_$ln/a$((k-1))/meta.json > $L/add_${ln}_r$k.log 2>&1 \
        || { echo "CHAIN_FAILED add $ln r$k (log $L/add_${ln}_r$k.log、exit 4 = identity control)"; tail -n 4 $L/add_${ln}_r$k.log | cut -c1-800; return 1; }
      grep -h "\[p119 add\]\|\[p123 v5j add\]" $L/add_${ln}_r$k.log | cut -c1-600
      [ -f $rd/converged ] && break
    fi
    rep v5jm_$ln a$k || return 1
    fin=a$k
  done
  TAGS+=("$ln=t0:$fin")
}
for ln in "$@"; do lane $ln || exit 1; done
scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p123_v5j_score.py --tags "${TAGS[@]}" > $L/score.log 2>&1 \
  || { echo "CHAIN_FAILED score (log $L/score.log)"; tail -n 5 $L/score.log | cut -c1-800; exit 1; }
grep -h "p123 v5j score" $L/score.log | cut -c1-1500
echo "p123 v5j post ALL DONE $(date '+%F %T') ${TAGS[*]}"
