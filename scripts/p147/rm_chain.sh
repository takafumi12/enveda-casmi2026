#!/usr/bin/env bash
# PROP-147 段 3: lane rm (R_m の模擬の群 11,101 問い、scripts/p147/rm_panel.py) の δ_R の 155 列の表。
# 先に smoke (6 問い、根 p147/rm/smoke、本走と同じ経路) を通し、通ったら本走 (根 p147/rm) へ。各段は出力があれば飛ぶ。
#   qz (GPU 1 枚・数分) → p117_feat --up1 --lanes rm (CPU 24 コア、本走は数時間) → A の頭 (v_hprime_rm) → SMILES (p120_smi) → GL/ICE の計画
#   → [本走は注入 p147-inj の DONE を待つ (ack しない)] → GL/ICE (GPU 3 本) → frag → 共通 23 列 (p120_feat) → 候補 (delta_tab --stage cands)
#   → R_m の注入 jobs (hinj_m --stage jobs) → set (GPU 3 本、本走 24 chunk) → 155 列の表 (tab_r_rm、O の注入なし = p147-s3/e1_ident.json)
#   → engine 1 の窓 (hinj_m --mode window、段 2 の ranker の列と守りの相手、GPU 3 本 24 chunk)
# 出力は data/processed/p147/rm/ の下だけ (各 script が assert)。H′ の兄弟の A の頭の差し替え (司令の決定) はこの chain の後 (CPU、次の runner)。
#   python3 scripts/attention.py claim p147-rm --owner PROP-147
#   CASMI_OWNER=PROP-147 nohup scripts/notify_run.sh p147-rm data/processed/p147/logs/rm.log -- bash scripts/p147/rm_chain.sh &
#   smoke だけ: P147_RM_ONLY=smoke P147_SHARE_GPU=3 CASMI_OWNER=PROP-147 nohup scripts/notify_run.sh p147-rm-smoke data/processed/p147/logs/rm_smoke.log -- bash scripts/p147/rm_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; P6=$D/p136
# p116_r0 の library の WORK は spec_* が 11-03 の片付けで消えた → p134/libwork (scripts/p134/libwork.py、hx_add の resel_chain・p134 feat117_chain と同じ)
export P116_WORK=$D/p134/libwork
# engine・GL/ICE の code (src/casmi/fwdmods.ASSET) の b420 の dir が消えた → 同じ sha の p071 の dir (p147-s3/fwd_asset_sha.json)
export CASMI_FWD_ASSET=$D/kaggle_assets/casmi26-p071-assets
grep -q '"bad": 0' experiments/evidence/p147-s3/fwd_asset_sha.json || { echo "CHAIN_FAILED: CASMI_FWD_ASSET の sha の照合が無い"; exit 1; }
[ -e $P116_WORK/spec_off.npy ] || { echo "CHAIN_FAILED: $P116_WORK/spec_off.npy が無い"; exit 1; }
# 11-14 ユーザー決定「相乗りで！」: smoke の根だけ、P147_SHARE_GPU (GPU 0 以外) を相乗りで使う (注入 p147-inj は CPU 律速で GPU の使用率 0%・1.6 GB)。本走は gpu_pick のまま
pick() { if [ -n "${P147_SHARE_GPU:-}" ] && [ "${P147_RM_ROOT:-}" = "p147/rm/smoke" ]; then [ "$P147_SHARE_GPU" != 0 ] || return 1; echo "$P147_SHARE_GPU"; return 0; fi
  for k in $(seq 1 720); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }

one_root() {   # $1 = 根 (PR からの相対)、$2 = evidence の dir、$3 = 注入の chunk 数、$4 = 1 なら p147-inj を待つ
  local ROOT_=$1 EVD=$2 NCH=$3 WAITINJ=$4
  export P147_RM_ROOT=$ROOT_ P147_RM_EV=$EVD
  local R=$D/$ROOT_ L=$D/$ROOT_/logs CL=$D/$ROOT_/logs/claim
  mkdir -p $L $EVD; rm -rf $CL; mkdir -p $CL/gl $CL/hj
  echo "=== $(date '+%F %T') 根 $ROOT_ start"
  [ -s $R/panel/test.parquet ] || { echo "CHAIN_FAILED: $R/panel が無い"; return 1; }
  # ---- qz (GPU 1 枚)
  if [ ! -s $R/qz/rm_up1.npz ]; then
    local G; G=$(pick) || { echo "CHAIN_FAILED: GPU qz"; return 1; }
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p134/qz_up1.py --sets rm --out $R/qz --ev $EVD > $L/qz.log 2>&1 \
      || { tail -n 5 $L/qz.log | cut -c1-600; echo "CHAIN_FAILED: qz"; return 1; }
  fi
  tail -n 2 $L/qz.log | cut -c1-400
  # ---- A の窓 (CPU)
  if [ ! -s $R/feat117/rm.parquet ]; then
    CASMI_MAX_WORKERS=24 scripts/run_limited.sh --cores 24 .venv_fwd/bin/python scripts/p117_feat.py --up1 --lanes rm --out $R/feat117 > $L/feat117.log 2>&1 \
      || { tail -n 8 $L/feat117.log | cut -c1-600; echo "CHAIN_FAILED: p117_feat"; return 1; }
  fi
  grep -a "不成立\|候補 0 件\|done" $L/feat117.log | tail -n 5 | cut -c1-600
  # ---- A の頭
  if [ ! -s $R/a_out/rm.parquet ]; then
    P134T_EV=$EVD CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/v_hprime_rm.py > $L/hprime.log 2>&1 \
      || { tail -n 8 $L/hprime.log | cut -c1-600; echo "CHAIN_FAILED: v_hprime_rm"; return 1; }
  fi
  grep -a "identity\|rm \|by_kind" $L/hprime.log | tail -n 4 | cut -c1-1200
  source scripts/p147/rm_redirect.env
  [ -s $R/mkey.pkl ] || cp $D/p134/mkey.pkl $R/mkey.pkl
  if [ ! -s $R/smi/rm.parquet ]; then
    CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_smi.py --lanes rm > $L/smi.log 2>&1 \
      || { tail -n 5 $L/smi.log | cut -c1-600; echo "CHAIN_FAILED: smi"; return 1; }
  fi
  grep -a "\[p120 smi\]" $L/smi.log | tail -n 2 | cut -c1-400
  if [ ! -s $R/glice/rm/creuse/control.json ]; then
    scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p134/glice_reuse.py --stage plan --lanes rm > $L/glice_plan.log 2>&1 \
      || { tail -n 5 $L/glice_plan.log | cut -c1-600; echo "CHAIN_FAILED: glice plan"; return 1; }
  fi
  grep -a "\[p134 glice" $L/glice_plan.log | tail -n 2 | cut -c1-800
  if [ "$WAITINJ" = 1 ]; then
    echo "=== $(date '+%F %T') 注入 p147-inj の DONE を待つ (GPU を空けてから、ack しない)"
    bash scripts/wait_tag.sh p147-inj --deadline-min 2880 > /dev/null 2>&1 || true
    tail -1 $D/p147/logs/inj.log | grep -q "p147-inj DONE" || { echo "CHAIN_FAILED: p147-inj が DONE でない"; return 1; }
  fi
  run3() {   # $1 = 名前、$2 = job の関数、残り = job の一覧
    local nm=$1 fn=$2; shift 2; local J=("$@")
    worker() { local i=0; for j in "${J[@]}"; do i=$((i + 1)); mkdir $CL/$nm/$i 2>/dev/null || continue; $fn $j || return 1; done; }
    mkdir -p $CL/$nm
    echo "=== $(date '+%F %T') $nm GPU start (${#J[@]} jobs)"
    worker > $L/${nm}_wA.log 2>&1 & local pa=$!; sleep 60
    worker > $L/${nm}_wB.log 2>&1 & local pb=$!; sleep 60
    worker > $L/${nm}_wC.log 2>&1 & local pc=$!
    wait $pa; local ra=$?; wait $pb; local rb=$?; wait $pc; local rc=$?
    cat $L/${nm}_wA.log $L/${nm}_wB.log $L/${nm}_wC.log | grep -v "^skip" | tail -n 30
    [ $ra -eq 0 ] && [ $rb -eq 0 ] && [ $rc -eq 0 ] || { echo "CHAIN_FAILED: $nm worker A $ra / B $rb / C $rc"; return 1; }
    echo "=== $(date '+%F %T') $nm GPU done"
  }
  gljob() {
    local k=$1 tag=gl_rm_c$1; local done_=$R/glice/rm/c$(printf %02d $1)/control.json
    [ -s $done_ ] && { echo "skip $tag"; return 0; }
    local G; G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
    echo "=== $(date '+%F %T') $tag GPU $G"
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p134/glice_reuse.py --stage run --lane rm --chunk $k > $L/glice_$tag.log 2>&1 \
      || { tail -n 5 $L/glice_$tag.log | cut -c1-400; echo "CHAIN_FAILED: $tag"; return 1; }
    [ -s $done_ ] || { tail -n 5 $L/glice_$tag.log; echo "CHAIN_FAILED: $tag の control.json が無い"; return 1; }
  }
  local n; n=$(.venv_fwd/bin/python scripts/p134/glice_reuse.py --stage nch --lane rm) || { echo "CHAIN_FAILED: nch rm"; return 1; }
  echo "GL/ICE の chunk 数 $n"
  if [ "$n" -gt 0 ]; then run3 gl gljob $(seq 0 $((n - 1))) || return 1; fi
  if [ ! -s $R/frag/rm.json ]; then
    CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p120_frag.py --lanes rm > $L/frag.log 2>&1 \
      || { tail -n 5 $L/frag.log | cut -c1-400; echo "CHAIN_FAILED: frag"; return 1; }
  fi
  grep -a "\[p120 frag\]" $L/frag.log | tail -n 1 | cut -c1-300
  if [ ! -s $R/feat120/rm.parquet ]; then
    CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_feat.py --lanes rm > $L/feat120.log 2>&1 \
      || { tail -n 5 $L/feat120.log | cut -c1-400; echo "CHAIN_FAILED: feat120"; return 1; }
  fi
  tail -n 1 $L/feat120.log | cut -c1-400
  if [ ! -s $R/cands/rm.parquet ]; then
    scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p134/delta_tab.py --stage cands --lanes rm > $L/cands.log 2>&1 \
      || { tail -n 5 $L/cands.log | cut -c1-600; echo "CHAIN_FAILED: cands"; return 1; }
  fi
  grep -a "\[p134 tab\]" $L/cands.log | cut -c1-600
  if [ ! -s $R/hfeat_m/jobs/rm.pkl ]; then
    scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p136/hinj_m.py --stage jobs --set rm > $L/hj_jobs.log 2>&1 \
      || { tail -n 5 $L/hj_jobs.log | cut -c1-600; echo "CHAIN_FAILED: hinj_m jobs"; return 1; }
  fi
  grep -a "jobs DONE" $L/hj_jobs.log | cut -c1-600
  hjob() {   # $1 = chunk、$2 = set | window (inj_chain.sh と同じ: set は PYTHONHASHSEED=0、窓は random、.venv_fwd)
    local k=$1 m=$2 tag out hs
    if [ $m = set ]; then tag=injm_rm_c${k}of$NCH; out=$R/hfeat_m/rm_up1_inj/c${k}of$NCH.pkl; hs=0
    else tag=e1wm_rm_c${k}of$NCH; out=$R/hfeat_m/rm_up1_e1w/c${k}of$NCH.pkl; hs=random; fi
    [ -s $out ] && { echo "skip $tag"; return 0; }
    local G; G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
    echo "=== $(date '+%F %T') $tag GPU $G"
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 PYTHONHASHSEED=$hs P136_NUMBA_CACHE=$P6/numba_cache_hinj_m_venv_fwd scripts/run_limited.sh --cores 6 .venv_fwd/bin/python \
        scripts/p136/hinj_m.py --stage run --set rm --chunk $k/$NCH --mode $m > $L/$tag.log 2>&1 \
      || { tail -n 5 $L/$tag.log | cut -c1-600; echo "CHAIN_FAILED: $tag"; return 1; }
    [ -s $out ] || { tail -n 5 $L/$tag.log; echo "CHAIN_FAILED: $tag の pkl が無い"; return 1; }
    grep -a "\[p136 hinj_m\] DONE" $L/$tag.log | tail -n 1 | cut -c1-300
  }
  local SJ=() WJ=()
  for k in $(seq 0 $((NCH - 1))); do SJ+=("$k set"); WJ+=("$k window"); done
  run3 hjs hjob "${SJ[@]}" || return 1
  if [ ! -s $R/feat_r/rm.parquet ]; then
    P134T_EV=$EVD scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/tab_r_rm.py > $L/tab_r_rm.log 2>&1 \
      || { tail -n 5 $L/tab_r_rm.log | cut -c1-1200; echo "CHAIN_FAILED: tab_r_rm"; return 1; }
  fi
  grep -a "\[p147 tab_r_rm\]" $L/tab_r_rm.log | cut -c1-1500
  run3 hjw hjob "${WJ[@]}" || return 1
  echo "=== $(date '+%F %T') 根 $ROOT_ DONE (表 $R/feat_r/rm.parquet、窓 $R/hfeat_m/rm_up1_e1w)"
}

echo "=== $(date '+%F %T') p147-rm start"
[ -s experiments/evidence/p147-s3/e1_ident.json ] && grep -q '"pass_": true' experiments/evidence/p147-s3/e1_ident.json \
  || { echo "CHAIN_FAILED: e1 の identity (p147-s3/e1_ident.json) が pass でない → O の注入を含める chain に替える"; exit 1; }
( one_root p147/rm/smoke experiments/evidence/p147-s3/smoke 1 0 ) || { echo "CHAIN_FAILED: smoke"; exit 1; }
echo "=== $(date '+%F %T') smoke ok → 本走"
# smoke だけを別の tag (p147-rm-smoke) で回し、smoke の通過で runner が起きるようにする (本走の tag p147-rm は smoke の段を全部飛ばす)
[ "${P147_RM_ONLY:-}" = smoke ] && { echo "=== $(date '+%F %T') p147-rm-smoke DONE"; exit 0; }
( one_root p147/rm experiments/evidence/p147-s3 24 1 ) || { echo "CHAIN_FAILED: 本走"; exit 1; }
echo "=== $(date '+%F %T') p147-rm DONE"
