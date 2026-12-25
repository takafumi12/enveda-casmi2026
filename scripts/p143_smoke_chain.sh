#!/usr/bin/env bash
# PROP-143 段 2 の smoke: 共通の器 scripts/smoke_lib.sh で、提出物そのもの (scripts/p143/make_nb.py の NB casmi26-p143-src × scripts/p143/lb_dataset.py の
# 木 casmi26-p143-c、上流は δ_R と同じ v5 の 4 本 + casmi26-p121-a + casmi26-p125-c + R_s の役の木 casmi26-p136-rs、scripts/p143/nbrun.py) を回す。
#   区画: visible → fault (casmi26-p143-c の故障注入、δ の load で止まる) → panel 2 lane (mm2a_0・mm2a_1、hidden の分岐を通す。δ_R の smoke と同じ区画)
#   答えの一致 (器の smk_match、既定の線 W′): visible の参照 = δ_R の smoke (data/processed/p136/smoke_d/visible)。engine 1 の後の A の表・engine 2・PubChem の
#     list だけを比べる (δ の C の list は族の上書きで替わる。engine 1 の list p121/lists_c12.pkl は scripts/p136/lists_match.py で解いて比べる)
#   usable: scripts/p143/usable.py (p136 の Rs_d の線 + 腕の名前 NP_full_Rfz + 族の上書きの健全性 p143_health.json)
#   最後 (smk_final): scripts/p143/smoke_final.py (族の NB と手元の skew の器の一致 (assert)・時間の上乗せ・健全性)
#   CASMI_OWNER=PROP-143 nohup scripts/notify_run.sh p143-smoke data/processed/p143/logs/smoke.log -- bash scripts/p143_smoke_chain.sh &
cd "$(dirname "$0")/.." || exit 1
SMK_PROP=143
SMK_PARALLEL_FREE=2
D136=$(realpath data)/processed/p136
SMK_D=$(realpath data)/processed/p143
SMK_SM=$SMK_D/smoke
SMK_L=$SMK_D/logs/smoke
SMK_EV=experiments/evidence/p143-smoke
KP=$(realpath data)/processed/kaggle_push
KA=$(realpath data)/processed/kaggle_assets
SMK_NB=$KP/casmi26-p143-src/casmi26-p143.ipynb
SMK_VISIBLE="visible"
SMK_LANES="mm2a_0 mm2a_1"
SMK_NBRUN_PY=scripts/p143/nbrun.py
SMK_UPLOAD_TREES="$KA/casmi26-p143-c/casmi26-p143-c $KA/casmi26-p136-rs/casmi26-p136-rs"
SMK_FAULT_MSG='casmi26-p143-c のファイルが MANIFEST と違う'
SMK_FAULT_STOP='# [PROP-128] δ の重み・注入の器・守りの Dataset'
SOFT33="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
SMK_LANE_ARGS=(--soft "$SOFT33")
SMK_MATCH_ARGS=(--no-default-pat --pat 'p121/A.parquet' --pat 'eng_lists*.json' --pat 'pc_lists*.json')
SMK_REF_D=$D136/smoke_d
source "$(dirname "$0")/smoke_lib.sh"
smk_comp() {
  case $1 in
    mm2a_*) echo "$(realpath data)/processed/p111/judge/comp/$1" ;;
    *) smk_comp_std "$1" ;;
  esac
}
smk_usable() {   # <work> <nb> [--why]
  local w=$1 nb=$2; shift 2
  python3 scripts/p143/usable.py "$w" --sha "$(smk_sha "$nb")" "$@"
}
smk_ref() {   # visible だけ δ_R の smoke と比べる
  [ "$1" = visible ] && [ -f "$SMK_REF_D/visible/run.json" ] && echo "$SMK_REF_D/visible"; return 0
}
smk_after_visible() {   # engine 1 の入口の list (dict の key の順は問わない、float は W′)。付加イオンが同点の分子は BASE だけ通す (p136 と同じ)
  "$SMK_RUN_LIMITED" --cores 1 "$SMK_PY_CPU" scripts/p136/lists_match.py --ref-smoke "$SMK_REF_D" --new-smoke "$SM" \
    --tie-test "$SM/visible/kroot/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet" --tie-parts BASE \
    --out "$SMK_EV/lists_match_visible.json" visible
}
smk_final() {
  "$SMK_RUN_LIMITED" --cores 2 "$SMK_PY_CPU" scripts/p143/smoke_final.py "$SM"
}
smk_main
