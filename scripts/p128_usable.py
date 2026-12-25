"""PROP-128 の smoke の run が「使える」か: scripts/p127_usable.py の写しで code cell の序数だけ p128 の NB に合わせた
(p128 の NB は load 14・e1 15 が CLAW FIX の前、C128 39 が stereo 除去 40 の前、健全性 43 が PROP-125 の健全性 42 の後 → 段の健全性 44。
scripts/p128_make_nb.py の make_nb.json の code_cells)。加えて p128_health.json の bad が空で e1 の記録があること。以下 p127 の説明:
PROP-127 の smoke の run が「使える」か: scripts/p125_usable.py の写しで code cell の序数だけ p127 の NB に合わせた
(PROP-125 の 37・38・39・40 → 39・40・41 + 守りの健全性 42・段の健全性 43。挿した cell は load 21 と C127 の 2 つが stereo 除去より前、scripts/p127_make_nb.py)。
既知の型・PIN121・FUSE_OK・exit code は p125 と同じ (上流と PROP-125 の cell は変えていない)。以下 p125 の説明:
PROP-125 smoke・final の run が「使える」か (rules_add6 R13 の直し + rules_add7 C2・r4、p125_smoke_chain.sh・p125_final_chain.sh から呼ぶ)。
使える = run.json が読める かつ [r4] run.json の nb_sha256 == 期待する NB の sha (--sha) かつ cells {37 (stereo 除去), 38 (A・α_d の健全性),
  39 (C の健全性)} が走った かつ submission.csv がある かつ
  cell 40 ([casmi] 段の健全性) が走った、または panel の run (comp が data/raw でない) で cell 40 が既知の panel の型の assert だけで落ちた。
  既知の型 = p121 smoke の panel 8 run が全部 cell 36 (p125 の 40) で落ちた文言 ('ICE の採点済み分子が入力に足りない'、
  '融合後の並べ替え (N) が GLACIER の採点分子数を超える = ICE が効いている')。panel は ICE の入力が全 400 分子で採点が適用分子だけなので発火する
  (hidden の test では PROP-121 の LB の run が通っている)。visible・それ以外の文言・他の cell の落ちは使えない
  [rules_add7 C2] 文言は採点分子が 107/400 でも 0 でも同じ文で出るので、panel の分岐では casmi_health.json の ice_n_scored・gl_n_scored を
  p121 smoke の同じ lane の値に pin する (PIN121)。2 つ目の文言 (融合後の並べ替え) は p121 で出た lane (jnp_c1) だけで許す。
  lane = work の名前 (末尾 _off・_cap を除く、final の e180_b・e180_d は e180_400)。PIN121 に無い panel の lane は使えない
  [rules_add9 R7] lane_of は末尾 (_off・_cap) を除いてから alias を当てる (旧は alias が先で e180_b_off が e180_400 にならなかった)
  [rules_add9 R5] pin だけが合わない run は exit 2 (理由は 'PIN:' で始まる)。その run は 1 回だけ再走し、まだ違えば司令へ (その場で pin を変えない)
usage: python3 scripts/p125_usable.py <work> --sha <期待する NB の sha256> [--why]   (exit 0 = 使える、1 = 使えない、2 = pin だけが違う [R5])
"""
import ast, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.realpath(os.path.join(ROOT, 'data/raw'))
NEED = {40, 41, 42, 43}   # [PROP-128] stereo 除去・A と α_d の健全性・PROP-125 の C の健全性・δ と守りの健全性 (p128_make_nb の code_cells)
K40_ICE = re.compile(r'^ICE の採点済み分子が入力に足りない$')
K40_FUSE = re.compile(r'^融合後の並べ替え \(\d+\) が GLACIER の採点分子数を超える = ICE が効いている$')
# [rules_add7 C2] p121 smoke (data/processed/p121/smoke/<lane>/kroot/kaggle/working/casmi_health.json) の (ice_n_scored, gl_n_scored)
PIN121 = {'e180_400': (107, 96), 'jnp_c1': (216, 210), 'mb32': (16, 16), 'rest_0': (101, 95), 'rest_1': (123, 110), 'rest_2': (118, 107)}
FUSE_OK = {'jnp_c1'}   # p121 smoke で 2 つ目の文言が出た lane
LANE_ALIAS = {'e180_b': 'e180_400', 'e180_d': 'e180_400'}


def lane_of(w):
    n = os.path.basename(os.path.normpath(w))
    for suf in ('_off', '_cap'):   # [rules_add9 R7] 末尾を除いてから alias
        if n.endswith(suf):
            n = n[:-len(suf)]
    return LANE_ALIAS.get(n, n)


def check(w, sha):
    assert sha and re.fullmatch(r'[0-9a-f]{64}', sha), ('--sha は 64 桁の sha256', sha)
    try:
        r = json.load(open(os.path.join(w, 'run.json')))
    except Exception as e:
        return False, f'run.json が読めない {e!r}'[:200]
    if r.get('nb_sha256') != sha:   # [rules_add7 r4]
        return False, f"NB の sha が期待と違う ({(r.get('nb_sha256') or '')[:12]} != {sha[:12]})"
    cells = {c['i'] for c in r.get('cells', [])}
    if not NEED <= cells:
        return False, f'cells {sorted(NEED - cells)} が走っていない'
    wk = os.path.join(w, 'kroot/kaggle/working')
    if not os.path.exists(os.path.join(wk, 'submission.csv')):
        return False, 'submission.csv が無い'
    try:
        h8 = json.load(open(os.path.join(wk, 'p128_health.json')))
    except Exception as e:
        return False, f'p128_health.json が読めない {e!r}'[:200]
    if h8.get('bad') or 'e1' not in h8 or 'g0' not in h8:
        return False, f"p128 の健全性の記録が無いか bad がある {h8.get('bad')}"
    if 44 in cells:   # [PROP-128] 段の健全性 (p125 の 40)
        return True, 'cell 40 まで走った'
    panel = os.path.realpath(r.get('comp') or '') != RAW
    tb = r.get('traceback') or ''
    last = re.findall(r'nbcell(\d+)', tb)
    err = r.get('error') or ''
    m = re.match(r"^AssertionError\((\[.*\])\)$", err, re.S)
    try:
        msgs = ast.literal_eval(m.group(1)) if m else None
    except Exception:
        msgs = None
    if not panel:
        return False, 'visible で cell 40 が落ちた'
    ln = lane_of(w)
    pats = [K40_ICE] + ([K40_FUSE] if ln in FUSE_OK else [])
    if not last or last[-1] != '44' or not msgs or not all(any(p.match(str(x)) for p in pats) for x in msgs):
        return False, f'cell 40 の落ちが既知の panel の型でない (lane {ln}, {last[-1:]}, {err[:200]})'
    if ln not in PIN121:   # [rules_add7 C2]
        return False, f'panel の lane {ln} に p121 の pin が無い'
    try:
        ch = json.load(open(os.path.join(wk, 'casmi_health.json')))
        got = (ch.get('ice_n_scored'), ch.get('gl_n_scored'))
    except Exception as e:
        return False, f'casmi_health.json が読めない {e!r}'[:200]
    if got != PIN121[ln]:
        return False, f'PIN: cell 40 は既知の文言だが ICE・GL の採点分子 {got} が p121 の同じ lane {PIN121[ln]} と違う [rules_add9 R5: 1 回だけ再走、まだ違えば司令へ]'
    return True, f'panel の cell 40 の既知の型 {msgs}、採点分子 {got} = p121 の {ln}'


if __name__ == '__main__':
    a = sys.argv[1:]
    assert '--sha' in a, 'usage: p125_usable.py <work> --sha <sha256> [--why]'
    sha = a[a.index('--sha') + 1]
    w = a[0]
    ok, why = check(w, sha)
    if '--why' in a:
        print(('usable' if ok else 'NOT usable'), os.path.basename(w.rstrip('/')), why)
    sys.exit(0 if ok else (2 if why.startswith('PIN:') else 1))
