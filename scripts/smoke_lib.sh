# 提出前の smoke の共通の器 — 施策の chain (scripts/p<NNN>_smoke_chain.sh、NNN ≥ 133) が source して smk_main を呼ぶ (2026-11-06)。
#
# 背景: smoke (提出物そのものを手元で回す確かめ、1 回 ~6 h) の chain と補助を施策ごとに丸ごと写していたので、直した設定が次の施策に半分しか写らず
# (PROP-129 2 回目は 11.2 h 走って末尾の __pycache__ の検査で停止、PROP-128 r2 も 7.5 h で同じ)、identity は 1e-15 の桁の揺れで止まり (PROP-130)、
# 2 本の smoke が空き GPU を取り合った (129 と 130)。器は次を必ず行い、施策の chain には「区画の一覧・comp の場所・固有の検査」だけを残す。
#
# 器がやること (順に):
#   0. PYTHONDONTWRITEBYTECODE=1 を export、smoke のロック (main の experiments/state/smoke.lock、flock) を取る。他の smoke
#      (器を使う chain と、器より前の p121〜p132 の chain) が走行中なら待つ (待っている旨を 10 分ごとに log へ出す)。
#      空き GPU が SMK_PARALLEL_FREE (既定 4) 枚以上なら待たずに並行で進む
#   1. 前段 (安い検査、GPU を取る前): NB と Dataset の sha (evidence の make_nb.json・dataset.json)・NB と nbrun の file・全区画の comp の dir・
#      upload する木の __pycache__ 0 件 (smoke の前に単体の検査が木から import して作った物も、PROP-128 r2 の型)
#   2. GPU を取る (gpu_pick を 60 秒ごと、最大 8 h)。a は持ち続け、b は空いたら足す (区画が全部取られたら諦める)
#   3. visible の区画 (SMK_VISIBLE) → usable でなければ止まる
#   4. visible の直後の安い検査 (fail-fast): upload する木の __pycache__ 0 件 → fault (故障の注入で止まる、SMK_FAULT_MSG) →
#      visible の答えの一致 (smk_ref が参照を返す区画だけ、scripts/smoke_answer_match.py の既定の線 W′) → 施策の smk_after_visible
#   5. panel の区画 (SMK_LANES) を 2 worker の queue で → 落ちた区画を GPU a で 1 回だけ再走
#   6. 最後の確認: __pycache__ 0 件・全区画の usable・fault の発火・全区画の答えの一致 → 施策の smk_final (identity 等)
#
# 施策の chain に残すこと (source の前に変数、source の後に関数):
#   必須の変数: SMK_PROP (例 133)・SMK_NB (panel の区画の NB)・SMK_NBRUN_PY (scripts/p<NNN>_nbrun.py)・SMK_UPLOAD_TREES (upload する木、
#     空なら none と書く)・SMK_FAULT_MSG と SMK_FAULT_STOP (fault を回さないなら SMK_FAULT=none と書く)
#   任意の変数: SMK_VISIBLE (既定 "visible"、NB を変えるなら "visible_d=<nb> visible_g=<nb>")・SMK_LANES (既定 6 区画)・SMK_FAULT_NB・
#     SMK_EV (既定 experiments/evidence/p<NNN>-smoke)・SMK_USABLE_PY (scripts/p<NNN>_usable.py、smk_usable を書かないなら必須)・
#     SMK_REF_SMOKE (参照の smoke の dir、区画名の dir を参照にする)・配列 SMK_LANE_ARGS・SMK_VISIBLE_ARGS・SMK_MATCH_ARGS・SMK_FAULT_ARGS
#   関数 (後から定義すると上書きになる): smk_comp <区画> (既定は smk_comp_std の標準の表)・smk_usable <work> <nb> [--why]・
#     smk_health <work> (usable に足す健全性の検査、任意)・smk_env <区画> (足す env の KEY=VAL を echo、任意)・smk_ref <区画> (参照の run の dir を
#     echo、無ければ空)・smk_post_lane <G> <区画> (区画の後の器、任意)・smk_after_visible (任意)・smk_final (任意、identity 等)
#
# 例 (scripts/p133_smoke_chain.sh):
#   #!/usr/bin/env bash
#   SMK_PROP=133
#   SMK_NB=$(realpath data)/processed/kaggle_push/casmi26-p133-src/casmi26-p133.ipynb
#   SMK_NBRUN_PY=scripts/p133_nbrun.py; SMK_USABLE_PY=scripts/p133_usable.py
#   SMK_UPLOAD_TREES=$(realpath data)/processed/kaggle_assets/casmi26-p133-c
#   SMK_FAULT_MSG='casmi26-p133-c のファイルが MANIFEST と違う'; SMK_FAULT_STOP='# [PROP-133] ...'
#   SMK_LANE_ARGS=(--soft "# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])")
#   source "$(dirname "$0")/smoke_lib.sh"
#   smk_final() { scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p133_identity.py; }
#   smk_main
#   起動: CASMI_OWNER=PROP-133 nohup scripts/notify_run.sh p133-smoke data/processed/p133/logs/smoke.log -- bash scripts/p133_smoke_chain.sh &
#
# 器を変えるとき: 閉じた施策の chain も同じ器を source するので、変数・関数の名前と意味を変えない (足すだけ)。器の版 (sha) は log の先頭と
# <smoke>/.smk_meta.json に残す。器の単体の確かめ: bash scripts/smoke_lib_selftest.sh <空の dir> (偽の nbrun で 3 経路、GPU を使わない)
set -uo pipefail
SMK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SMK_ROOT" || exit 1
export PYTHONDONTWRITEBYTECODE=1   # 器が必ず設定する (upload する木に __pycache__ を書かない。子の python にも継がれる)
SMK_MAIN_ROOT="$(cd "$(git rev-parse --git-common-dir)/.." && pwd)"   # worktree からも main の実体 (ロック・GPU の予約は main に 1 つ)
: "${SMK_PROP:?SMK_PROP (施策の番号) を source の前に設定する}"
: "${SMK_D:=$(realpath data)/processed/p$SMK_PROP}"
: "${SMK_SM:=$SMK_D/smoke}"
: "${SMK_L:=$SMK_D/logs}"
: "${SMK_EV:=experiments/evidence/p$SMK_PROP-smoke}"
: "${SMK_VISIBLE:=visible}"
: "${SMK_LANES:=jnp_c1 e180_400 rest_0 rest_1 rest_2 mb32}"   # 重い順 (queue は前から取る)
: "${SMK_PY_NB:=.venv_fwd/bin/python}"   # NB を回す python (提出 NB と同じ rdkit)
: "${SMK_PY_CPU:=.venv/bin/python}"      # 答えの一致などの CPU の検査
: "${SMK_CORES:=10}"
: "${SMK_RUN_LIMITED:=scripts/run_limited.sh}"
: "${SMK_GPU_PICK:=scripts/gpu_pick.sh}"
: "${SMK_CLAIM:=$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim}"   # gpu_pick.sh と同じ予約の場所
: "${SMK_LOCK:=$SMK_MAIN_ROOT/experiments/state/smoke.lock}"
: "${SMK_PARALLEL_FREE:=4}"   # 空き GPU がこの枚数以上ならロックを待たずに並行で進む (0 で無効)
: "${SMK_LOCK_MAX_H:=16}"
: "${SMK_POLL_S:=60}"
: "${SMK_PICK_TRIES:=480}"    # × SMK_POLL_S 秒 = 8 h
: "${SMK_B_DELAY:=30}"       # worker b が GPU を探し始めるまでの秒 (a と同時に gpu_pick しない)
: "${SMK_FAULT:=}"
: "${SMK_PRUNE:=kroot/kaggle/working/work/spec_it.npy kroot/kaggle/working/work/spec_mz.npy}"   # usable の run から消す大きな中間 (~1 GB/run)
declare -p SMK_LANE_ARGS >/dev/null 2>&1 || SMK_LANE_ARGS=()
declare -p SMK_VISIBLE_ARGS >/dev/null 2>&1 || SMK_VISIBLE_ARGS=()
declare -p SMK_MATCH_ARGS >/dev/null 2>&1 || SMK_MATCH_ARGS=()
SM=$SMK_SM; L=$SMK_L
mkdir -p "$SM" "$L"
declare -A SMK_SHA=()
SMK_T0=$(date +%s)

smk_log() { echo "=== $(date '+%F %T') [smk +$(( ($(date +%s) - SMK_T0) / 60 )) 分] $*"; }
smk_fail() { echo "$(date '+%F %T') CHAIN_FAILED: $*"; exit "${SMK_RC:-1}"; }
smk_touch() { [ -n "${1:-}" ] && touch "$SMK_CLAIM/$1" 2>/dev/null || true; }

# ---- 区画の表 ------------------------------------------------------------------------------------------------
smk_comp_std() {   # 標準の comp (PROP-125〜131 で同じ)。施策の smk_comp が知らない区画をここへ回す
  local n=${1%_off}; n=${n%_cap}
  case $n in
    e180_400) echo "$(realpath data)/processed/p033/panels/e180_400" ;;
    rest_*) echo "$(realpath data)/processed/p105/s1/comp/$n" ;;
    jnp_c1) echo "$(realpath data)/processed/p093/diag/jnp_c1/comp" ;;
    mb32) echo "$(realpath data)/processed/p111/judge/comp/mb32" ;;
    visible*|fault) echo "$(realpath data)/raw" ;;
    *) return 1 ;;
  esac
}
smk_comp() { smk_comp_std "$1"; }
smk_is_hidden() { case $1 in visible*|fault|*_off) return 1 ;; *) return 0 ;; esac; }   # panel の区画は hidden の分岐も通す
smk_vis_names() { local x; for x in $SMK_VISIBLE; do echo "${x%%=*}"; done; }
smk_nb_of() {   # 区画の NB (visible は "名前=nb" で別の NB を指せる)
  local x
  for x in $SMK_VISIBLE; do [ "${x%%=*}" = "$1" ] && { [ "$x" = "${x#*=}" ] && echo "$SMK_NB" || echo "${x#*=}"; return 0; }; done
  [ "$1" = fault ] && { echo "${SMK_FAULT_NB:-$SMK_NB}"; return 0; }
  echo "$SMK_NB"
}
smk_sha() { [ -n "${SMK_SHA[$1]:-}" ] && echo "${SMK_SHA[$1]}" || sha256sum "$1" | cut -d' ' -f1; }
smk_env() { :; }
smk_ref() { [ -n "${SMK_REF_SMOKE:-}" ] && [ -f "$SMK_REF_SMOKE/$1/run.json" ] && echo "$SMK_REF_SMOKE/$1"; return 0; }
smk_usable() {   # <work> <nb> [--why]
  local w=$1 nb=$2; shift 2
  [ -n "${SMK_USABLE_PY:-}" ] || { echo "smk_usable: SMK_USABLE_PY か smk_usable の定義が要る"; return 1; }
  python3 "$SMK_USABLE_PY" "$w" --sha "$(smk_sha "$nb")" "$@" || return $?
  if declare -F smk_health >/dev/null; then
    if [ "${1:-}" = --why ]; then smk_health "$w"; else smk_health "$w" >/dev/null 2>&1; fi
  fi
}

# ---- ロック (smoke は 1 本ずつ) -------------------------------------------------------------------------------
smk_free_gpus() {   # gpu_pick の --list で 空き (< 1 GB・予約なし・選ばない GPU 以外) の枚数
  "$SMK_GPU_PICK" --list 2>/dev/null | awk '/^GPU/ && !/予約中/ && !/選ばない/ {m=$3+0; if (m < 1024) n++} END {print n+0}'
}
smk_legacy_running() {   # 器より前の chain (p121〜p132 の smoke chain、ロックを取らない) が走行中なら、その名前を出して 0
  # 11-06: 器を使う chain が pNNN_smoke_chain.sh (NNN < 133) の名だと、自分と起動元の shell (notify_run 等、引数に名を含む) を
  # 器より前の chain とみなして待ち続けた (PROP-129 の D で 2 回)。file が smoke_lib.sh を source していれば器の chain として外し、
  # 自分の祖先の pid も外す
  local hit="" pid tok f n anc=" " q=$$
  while [ -n "$q" ] && [ "$q" != 0 ] && [ "$q" != 1 ]; do anc="$anc$q "; q=$(awk '{print $4}' "/proc/$q/stat" 2>/dev/null); done
  for pid in $(pgrep -f '[p][0-9]+[a-z]*_smoke_chain\.sh' 2>/dev/null); do
    case "$anc" in *" $pid "*) continue ;; esac
    for tok in $(tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | grep -E 'p[0-9]+[a-z]*_smoke_chain\.sh$'); do
      n=$(grep -oE 'p[0-9]+' <<<"${tok##*/}" | head -1 | tr -d p); [ -n "$n" ] && [ "$((10#$n))" -lt 133 ] || continue
      case $tok in /*) f=$tok ;; *) f="$(readlink "/proc/$pid/cwd" 2>/dev/null)/$tok" ;; esac
      [ -f "$f" ] && grep -qE '^[[:space:]]*(source|\.)[[:space:]]+[^#]*smoke_lib\.sh' "$f" && continue
      hit="$hit ${tok##*/}"
    done
  done
  hit=$(tr ' ' '\n' <<<"$hit" | sed '/^$/d' | sort -u | tr '\n' ' ')
  [ -n "$hit" ] && { echo "$hit"; return 0; }
  return 1
}
smk_lock() {
  exec 9>"$SMK_LOCK"
  local k=0 max=$(( SMK_LOCK_MAX_H * 3600 / SMK_POLL_S )) leg free
  while :; do
    if flock -n 9; then
      leg=$(smk_legacy_running) || { smk_owner_write; smk_log "smoke のロックを取った ($SMK_LOCK)"; return 0; }
      flock -u 9
      why="器より前の smoke chain が走行中: $leg"
    else
      why="他の smoke が走行中: $(cat "$SMK_LOCK.owner" 2>/dev/null || echo '(owner 不明)')"
    fi
    free=$(smk_free_gpus)
    if [ "$SMK_PARALLEL_FREE" -gt 0 ] && [ "${free:-0}" -ge "$SMK_PARALLEL_FREE" ]; then
      smk_log "ロックを待たずに並行で進む (空き GPU $free 枚 ≥ $SMK_PARALLEL_FREE。$why)"; return 0
    fi
    [ $(( k % 10 )) = 0 ] && smk_log "smoke のロックを待っている ($why、空き GPU ${free:-?} 枚、待ち $(( k * SMK_POLL_S / 60 )) 分)"
    k=$(( k + 1 )); [ $k -le $max ] || SMK_RC=1 smk_fail "smoke のロックが ${SMK_LOCK_MAX_H} h 空かない ($why)"
    sleep "$SMK_POLL_S"
  done
}
smk_owner_write() { echo "PROP-$SMK_PROP pid $$ 開始 $(date '+%F %T') log $SMK_L" > "$SMK_LOCK.owner"; }

# ---- 前段 (GPU を取る前の安い検査) -----------------------------------------------------------------------------
smk_pycache() {   # upload する木の __pycache__ の数 (0 のはず)
  [ "${SMK_UPLOAD_TREES:-}" = none ] && { echo 0; return 0; }
  local n=0 t c
  for t in $SMK_UPLOAD_TREES; do c=$(/usr/bin/find "$t" -name __pycache__ 2>/dev/null | wc -l); n=$(( n + c )); done
  echo $n
}
smk_check_pycache() {   # <いつ>
  local left; left=$(smk_pycache)
  echo "upload する木の __pycache__ ($1): $left (0 のはず)"
  [ "$left" = 0 ] || { /usr/bin/find $SMK_UPLOAD_TREES -name __pycache__ 2>/dev/null | head -5
    smk_fail "upload する木に __pycache__ がある ($1)。単体の検査が木から import した物なら消して木 = MANIFEST を確かめてから再起動 (単体の検査に sys.dont_write_bytecode = True を)"; }
}
smk_preflight() {
  : "${SMK_NB:?SMK_NB (panel の区画の NB) を設定する}"
  : "${SMK_NBRUN_PY:?SMK_NBRUN_PY (scripts/p<NNN>_nbrun.py) を設定する}"
  [ -n "${SMK_UPLOAD_TREES:-}" ] || smk_fail "SMK_UPLOAD_TREES が空 (upload する木が無いなら none と書く)"
  if [ "$SMK_FAULT" != none ]; then
    [ -n "${SMK_FAULT_MSG:-}" ] || smk_fail "SMK_FAULT_MSG (fault で止まる文言) が空 (fault を回さないなら SMK_FAULT=none と書く)"
    [ -n "${SMK_FAULT_STOP:-}" ] || declare -p SMK_FAULT_ARGS >/dev/null 2>&1 || smk_fail "SMK_FAULT_STOP (fault を止めるセルの見出し) が空"
  fi
  [ -f "$SMK_NBRUN_PY" ] || smk_fail "nbrun が無い: $SMK_NBRUN_PY"
  local n nb t c all
  all="$(smk_vis_names) $SMK_LANES $([ "$SMK_FAULT" = none ] || echo fault)"
  for n in $all; do
    nb=$(smk_nb_of "$n"); [ -f "$nb" ] || smk_fail "区画 $n の NB が無い: $nb"
    SMK_SHA[$nb]=$(sha256sum "$nb" | cut -d' ' -f1)
    c=$(smk_comp "$n") && [ -d "$c" ] || smk_fail "区画 $n の comp が無い: ${c:-(smk_comp が知らない区画)}"
  done
  [ "${SMK_UPLOAD_TREES}" = none ] || for t in $SMK_UPLOAD_TREES; do [ -d "$t" ] || smk_fail "upload する木が無い: $t"; done
  # NB と Dataset の sha (make_nb.json は kernels {k: {out, out_sha}} か {out, out_sha}、dataset.json は {tree, manifest_sha})
  local nbs; nbs=$(for n in $all; do smk_nb_of "$n"; done | sort -u | tr '\n' ' ')
  SMK_RC=2 python3 -c "
import json, hashlib, os, sys
ev, nbs = sys.argv[1], sys.argv[2].split()
p = os.path.join(ev, 'make_nb.json')
assert os.path.isfile(p), ('make_nb.json が無い', p)
d = json.load(open(p))
ks = d['kernels'] if 'kernels' in d else {'_': d}
outs = {}
for k, v in ks.items():
    got = hashlib.sha256(open(v['out'], 'rb').read()).hexdigest()
    assert got == v['out_sha'], ('NB が make_nb の出力と違う', k, v['out'])
    outs[os.path.realpath(v['out'])] = k
miss = [nb for nb in nbs if os.path.realpath(nb) not in outs]
assert not miss, ('smoke で回す NB が make_nb.json に無い', miss)
q = os.path.join(ev, 'dataset.json')
if os.path.isfile(q):
    for x in (lambda j: j if isinstance(j, list) else [j])(json.load(open(q))):
        assert hashlib.sha256(open(os.path.join(x['tree'], 'MANIFEST.json'), 'rb').read()).hexdigest() == x['manifest_sha'], ('Dataset の木が dataset.json と違う', x['tree'])
print('[smk] NB の sha', {k: v['out_sha'][:12] for k, v in ks.items()}, '| dataset.json', os.path.isfile(q))
" "$SMK_EV" "$nbs" || SMK_RC=2 smk_fail "NB か Dataset の sha ($SMK_EV/make_nb.json・dataset.json)"
  # 開始の前に見つかった __pycache__ は前の実行・単体の検査の残り。消して 0 件を確かめてから進む (11-06 司令の判断)。
  # 木の他のファイルは visible の区画で NB 自身が MANIFEST と照らす。visible の後・全区画の後に出たら NB が作った物なので止める
  local pre; pre=$(smk_pycache)
  if [ "$pre" != 0 ]; then
    echo "[smk] 開始の前に upload する木の __pycache__ が $pre 件 → 消す:"
    /usr/bin/find $SMK_UPLOAD_TREES -name __pycache__ -prune -print 2>/dev/null | head -10
    /usr/bin/find $SMK_UPLOAD_TREES -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
  fi
  smk_check_pycache "開始の前"
}

# ---- GPU と 1 区画の実行 -------------------------------------------------------------------------------------------
smk_pick() { local k g; for k in $(seq 1 "$SMK_PICK_TRIES"); do g=$("$SMK_GPU_PICK" 2>/dev/null) && { echo "$g"; return 0; }; sleep "$SMK_POLL_S"; done; return 1; }
smk_nbrun() {   # G 区画 [nbrun の引数...]
  local G=$1 name=$2; shift 2
  local nb w=$SM/$name hid= cp
  nb=$(smk_nb_of "$name")
  if [ "$name" = fault ]; then [ -f "$w/run.json" ] && { echo "skip fault (済み)"; return 0; }
  elif smk_usable "$w" "$nb" >/dev/null 2>&1; then echo "skip $name (usable、同じ NB の sha)"; return 0; fi
  rm -rf "$w"
  smk_is_hidden "$name" && hid=1
  cp=$(smk_comp "$name") || { echo "$name: comp が無い"; return 1; }
  smk_touch "$G"
  echo "=== $(date '+%F %T') $name (GPU $G, NB $(basename "$nb") ${SMK_SHA[$nb]:0:12}, hidden ${hid:-0})"
  env KAGGLE_IS_COMPETITION_RERUN=$hid CUDA_VISIBLE_DEVICES="$G" CASMI_MEM_GB=0 $(smk_env "$name") \
    "$SMK_RUN_LIMITED" --cores "$SMK_CORES" "$SMK_PY_NB" "$SMK_NBRUN_PY" "$@" --nb "$nb" --comp "$cp" --work "$w" > "$L/smoke_$name.log" 2>&1 || true
  smk_touch "$G"
  python3 -c "import json;d=json.load(open('$w/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)), [x['i'] for x in d.get('soft_fail',[])])" 2>/dev/null \
    || echo "$name: run.json が読めない (log $L/smoke_$name.log の末尾: $(tail -n 2 "$L/smoke_$name.log" 2>/dev/null | tr '\n' ' ' | cut -c1-300))"
  [ "$name" = fault ] && return 0
  smk_usable "$w" "$nb" --why
  if smk_usable "$w" "$nb" >/dev/null 2>&1; then local f; for f in $SMK_PRUNE; do rm -f "$w/$f"; done; fi
}
smk_lane() {   # G 区画 (visible は SMK_VISIBLE_ARGS、panel は SMK_LANE_ARGS)
  local G=$1 n=$2
  case " $(smk_vis_names | tr '\n' ' ') " in
    *" $n "*) smk_nbrun "$G" "$n" "${SMK_VISIBLE_ARGS[@]}" ;;
    *) smk_nbrun "$G" "$n" "${SMK_LANE_ARGS[@]}" ;;
  esac
  if declare -F smk_post_lane >/dev/null; then smk_post_lane "$G" "$n"; fi
}
smk_worker() {   # G queue 区画...
  local G=$1 Q=$2 n; shift 2
  for n in "$@"; do mkdir "$Q/$n" 2>/dev/null || continue; smk_lane "$G" "$n"; done
}
smk_queue() {   # tag 区画...: GPU a の worker と、b が空いたら b の worker で取り合う
  local tag=$1; shift
  local Q=$SM/.queue_$tag; rm -rf "$Q"; mkdir -p "$Q"
  smk_worker "$GA" "$Q" "$@" > "$L/smoke_${tag}_a.log" 2>&1 & local P1=$!
  local P2=
  if [ "$#" -ge 2 ]; then
    ( sleep "$SMK_B_DELAY"
      for k in $(seq 1 "$SMK_PICK_TRIES"); do
        [ "$(ls "$Q" | wc -l)" -ge "$#" ] && { echo "worker b: GPU が空く前に区画が全部取られた"; exit 0; }
        g=$("$SMK_GPU_PICK" 2>/dev/null) && [ "$g" != "$GA" ] && { echo "GPU b=$g"; smk_worker "$g" "$Q" "$@"; exit 0; }
        sleep "$SMK_POLL_S"
      done ) > "$L/smoke_${tag}_b.log" 2>&1 & P2=$!
  fi
  wait $P1; [ -n "$P2" ] && wait $P2
  cat "$L/smoke_${tag}_a.log"; [ -f "$L/smoke_${tag}_b.log" ] && cat "$L/smoke_${tag}_b.log"
}

# ---- 検査 ----------------------------------------------------------------------------------------------------
smk_fault_check() {
  [ "$SMK_FAULT" = none ] && { echo "fault: SMK_FAULT=none (回さない)"; return 0; }
  python3 -c "import json,sys;e=json.load(open('$SM/fault/run.json')).get('error') or '';sys.exit(0 if sys.argv[1] in e else 1)" "$SMK_FAULT_MSG" 2>/dev/null
}
smk_match() {   # tag 区画...: 参照のある区画だけ答えの file を比べる (既定の線 W′)
  local tag=$1; shift
  local n r args=()
  for n in "$@"; do r=$(smk_ref "$n"); [ -n "$r" ] && args+=(--pair "$n" "$r" "$SM/$n"); done
  [ ${#args[@]} -gt 0 ] || { echo "答えの一致 ($tag): 参照のある区画が無い (smk_ref・SMK_REF_SMOKE)、回さない"; return 0; }
  mkdir -p "$SMK_EV"
  "$SMK_RUN_LIMITED" --cores 2 "$SMK_PY_CPU" scripts/smoke_answer_match.py "${args[@]}" "${SMK_MATCH_ARGS[@]}" --out "$SMK_EV/answer_match_$tag.json"
}
smk_after_visible_builtin() {
  smk_log "visible の直後の検査 (__pycache__・fault・答えの一致・施策の検査)"
  smk_check_pycache "visible の後"
  if [ "$SMK_FAULT" != none ]; then
    local fa=(--fault --stop-after "$SMK_FAULT_STOP")
    declare -p SMK_FAULT_ARGS >/dev/null 2>&1 && fa=("${SMK_FAULT_ARGS[@]}")
    smk_nbrun "$GA" fault "${fa[@]}"
    smk_fault_check || smk_fail "fault が発火しない (期待の文言 '$SMK_FAULT_MSG'、$SM/fault/run.json)"
    echo "fault: 発火 ($SMK_FAULT_MSG)"
    smk_check_pycache "fault の後"
  fi
  smk_touch "$GA"
  smk_match visible $(smk_vis_names) || smk_fail "visible の答えの一致が通らない ($SMK_EV/answer_match_visible.json)"
  if declare -F smk_after_visible >/dev/null; then smk_after_visible || smk_fail "施策の visible の後の検査 (smk_after_visible) が通らない"; fi
  smk_touch "$GA"
}

smk_main() {
  smk_log "p$SMK_PROP-smoke 開始 (器 scripts/smoke_lib.sh $(sha256sum "${BASH_SOURCE[0]}" | cut -c1-12)、PYTHONDONTWRITEBYTECODE=$PYTHONDONTWRITEBYTECODE)"
  smk_lock
  smk_preflight
  python3 -c "import json,sys;json.dump(dict(lib_sha=sys.argv[1],prop=sys.argv[2],visible=sys.argv[3].split(),lanes=sys.argv[4].split(),nb=sys.argv[5]),open(sys.argv[6],'w'),ensure_ascii=False)" \
    "$(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)" "$SMK_PROP" "$(smk_vis_names | tr '\n' ' ')" "$SMK_LANES" "$SMK_NB" "$SM/.smk_meta.json"
  GA=$(smk_pick) || smk_fail "GPU a が空かない"
  smk_touch "$GA"; echo "GPU a=$GA"
  # ---- 段 1: visible
  smk_log "段 1: visible ($(smk_vis_names | tr '\n' ' '))"
  smk_queue vis $(smk_vis_names)
  local n bad=0
  for n in $(smk_vis_names); do smk_usable "$SM/$n" "$(smk_nb_of "$n")" >/dev/null 2>&1 || { smk_usable "$SM/$n" "$(smk_nb_of "$n")" --why; bad=1; }; done
  [ $bad = 0 ] || { grep -h 'Error\|HEALTH' "$L"/smoke_visible*.log 2>/dev/null | cut -c1-600 | tail -20; smk_fail "visible が usable でない"; }
  smk_after_visible_builtin
  # ---- 段 2: panel の区画
  if [ -n "$SMK_LANES" ]; then
    smk_log "段 2: panel の区画 ($SMK_LANES)"
    smk_queue lanes $SMK_LANES
    for n in $SMK_LANES; do
      smk_usable "$SM/$n" "$(smk_nb_of "$n")" >/dev/null 2>&1 && continue
      smk_log "$n が usable でない → GPU a で 1 回だけ再走"; smk_lane "$GA" "$n"
    done
  fi
  # ---- 段 3: 最後の確認
  smk_log "段 3: 最後の確認"
  smk_check_pycache "全区画の後"
  bad=0
  for n in $(smk_vis_names) $SMK_LANES; do smk_usable "$SM/$n" "$(smk_nb_of "$n")" >/dev/null 2>&1 || { smk_usable "$SM/$n" "$(smk_nb_of "$n")" --why; bad=1; }; done
  [ $bad = 0 ] || smk_fail "usable でない区画がある"
  smk_fault_check || smk_fail "fault の記録が発火を示さない"
  smk_match all $(smk_vis_names) $SMK_LANES || smk_fail "答えの一致が通らない ($SMK_EV/answer_match_all.json)"
  if declare -F smk_final >/dev/null; then smk_log "施策の最後の検査 (smk_final)"; smk_final || smk_fail "施策の最後の検査 (smk_final) が通らない"; fi
  smk_log "p$SMK_PROP smoke DONE (smoke $SM、evidence $SMK_EV)"
}
