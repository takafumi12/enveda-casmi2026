"""PROP-129 の smoke の run が「使える」か: scripts/p128_usable.py の写しで code cell の序数を p129 の NB に合わせた
(scripts/p129_make_nb.py の make_nb.json の code_cells: load129 が load128 の直後、C129 が C128 の後、stereo 除去 42・A と α_d の健全性 43・
PROP-125 の C の健全性 44・PROP-128 の健全性 45・PROP-129 の健全性 46・段の健全性 47)。加えて p129_health.json の bad が空で g0 の記録があること。
既知の型・PIN121・FUSE_OK は p128 と同じ (上流の cell は変えていない)。
usage: python3 scripts/p129_usable.py <work> --sha <期待する NB の sha256> [--why]
"""
import ast, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.realpath(os.path.join(ROOT, 'data/raw'))
NEED = {42, 43, 44, 45, 46}   # [PROP-128] stereo 除去・A と α_d の健全性・PROP-125 の C の健全性・δ と守りの健全性 (p128_make_nb の code_cells)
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
    try:
        h9 = json.load(open(os.path.join(wk, 'p129_health.json')))
    except Exception as e:
        return False, f'p129_health.json が読めない {e!r}'[:200]
    if h9.get('bad') or 'g0' not in h9:
        return False, f"p129 の健全性の記録が無いか bad がある {h9.get('bad')}"
    if 47 in cells:   # [PROP-128] 段の健全性 (p125 の 40)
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
    if not last or last[-1] != '47' or not msgs or not all(any(p.match(str(x)) for p in pats) for x in msgs):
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
