#!/usr/bin/env bash
# PROP-145 の smoke: 共通の器 scripts/smoke_lib.sh で、提出物そのもの (scripts/p145/make_nb.py の NB casmi26-p145-src × PROP-143 の木 casmi26-p143-c、
# 上流は δ_R と同じ v5 の 4 本 + casmi26-p121-a + casmi26-p125-c + R_s の役の木 casmi26-p136-rs、scripts/p145/nbrun.py) を回す。
#   区画: visible → fault (casmi26-p143-c の故障注入、δ の load で止まる。cell 21 に足した P145 の行より前で止まることの確かめ) → panel 2 lane (mm2a_0・mm2a_1)
#   答えの一致 (器の smk_match、既定の線 W′): 全区画の参照 = PROP-143 の smoke (data/processed/p143/smoke/<区画>、NB 803b9f03 = この NB の土台)。
#     A の表・engine 2・PubChem の list だけを比べる (C の list は off の 1 項で替わる)
#   usable: scripts/p145/usable.py (143 の線 + off の健全性 p145_health.json + 守りの θ = θ_off)
#   最後 (smk_final): scripts/p145/smoke_final.py (143 の smoke と C の raw の identity = +0.15·pop0、規則の nb_assert の記述、動く分子)
#   CASMI_OWNER=PROP-145 nohup scripts/notify_run.sh p145-smoke data/processed/p145/logs/smoke.log -- bash scripts/p145_smoke_chain.sh &
cd "$(dirname "$0")/.." || exit 1
SMK_PROP=145
SMK_PARALLEL_FREE=2
D143=$(realpath data)/processed/p143
SMK_D=$(realpath data)/processed/p145
SMK_SM=$SMK_D/smoke
SMK_L=$SMK_D/logs/smoke
SMK_EV=experiments/evidence/p145-smoke
KP=$(realpath data)/processed/kaggle_push
KA=$(realpath data)/processed/kaggle_assets
SMK_NB=$KP/casmi26-p145-src/casmi26-p145.ipynb
SMK_VISIBLE="visible"
SMK_LANES="mm2a_0 mm2a_1"
SMK_NBRUN_PY=scripts/p145/nbrun.py
SMK_UPLOAD_TREES="$KA/casmi26-p143-c/casmi26-p143-c $KA/casmi26-p136-rs/casmi26-p136-rs"
SMK_FAULT_MSG='casmi26-p143-c のファイルが MANIFEST と違う'
SMK_FAULT_STOP='# [PROP-128] δ の重み・注入の器・守りの Dataset'
SOFT33="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
SMK_LANE_ARGS=(--soft "$SOFT33")
SMK_MATCH_ARGS=(--no-default-pat --pat 'p121/A.parquet' --pat 'eng_lists*.json' --pat 'pc_lists*.json')
SMK_REF_D=$D143/smoke
source "$(dirname "$0")/smoke_lib.sh"
smk_comp() {
  case $1 in
    mm2a_*) echo "$(realpath data)/processed/p111/judge/comp/$1" ;;
    *) smk_comp_std "$1" ;;
  esac
}
smk_usable() {   # <work> <nb> [--why]
  local w=$1 nb=$2; shift 2
  python3 scripts/p145/usable.py "$w" --sha "$(smk_sha "$nb")" "$@"
}
smk_ref() {   # 全区画を PROP-143 の smoke と比べる
  [ -f "$SMK_REF_D/$1/run.json" ] && echo "$SMK_REF_D/$1"; return 0
}
smk_final() {
  "$SMK_RUN_LIMITED" --cores 2 "$SMK_PY_CPU" scripts/p145/smoke_final.py "$SM"
}
smk_main
