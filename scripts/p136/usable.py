"""PROP-136 の smoke の run が「使える」か (scripts/p136_smoke_chain.sh の器 smk_usable が呼ぶ)。線は smoke の前に決めた (11-11、実行の 11 人目)。

NB は α_d (casmi26-p121、NB 95a99361) の cell 15・17 (と P・Rs は 1・18・38・48) を置き換えた物で、code cell の数と序数は α_d と同じ (37 本)。
使える = 次を全部満たす:
  (1) run.json が読める かつ nb_sha256 == 期待する NB の sha (--sha)
  (2) code cell {33 (rank2 の健全性), 34 (stereo 除去), 35 (A と α_d の健全性)} が走った かつ working/submission.csv がある
      (p121_smoke_chain.sh の usable と同じ核)
  (3) P・Rs (--arm P|Rs) は code cell 11 (nb の cell 18、[PROP-136] engine 1 の健全性) が走り、working/p136_e1.json の bad が空 かつ
      n_run > 0 かつ bank_type が ModelBank。run.log に '[p136] I2 <arm> <役>' の行が MANIFEST の役の数だけある (I2 の入口の照合が全部の役で回った)
  (4) code cell 36 (段の健全性) が走った (ok)。または **panel の run (comp が data/raw でない) で** cell 36 が既知の panel の型の assert だけで落ちた。
      既知の型 = 'ICE の採点済み分子が入力に足りない' と '融合後の並べ替え (N) が GLACIER の採点分子数を超える = ICE が効いている'
      (p121・p111 の smoke の panel の run が全部これで落ちた。panel は ICE の入力が全分子で採点が適用分子だけなので発火する)。
      visible は ok でなければ使えない。cell 36 の他の文言 (例 '[p136] engine1 の FP bank が … でない') は使えない
  **PIN121 (ICE・GL の採点分子の数を p121 の lane に pin) は使わない**: engine 1 が替わると list が替わり、GL・ICE の届く分子の数が動く (P・Rs)。
  O は答えの一致 (scripts/smoke_answer_match.py、参照 = p121 の smoke) で p121 との同一を見るので pin は要らない (I1)
  **Rs_d** (S3-6、26 人目): δ_R+守りの NB (casmi26-p136d、土台 p130g の 45 本)。(2) は code cell {40 (stereo 除去), 41 (A と α_d), 42 (PROP-125 の C),
      43 (δ と守り)}、(4) の段の健全性は cell 44 (scripts/p128_usable.py の序数)。(3) は Rs と同じ (I2 の役は casmi26-p136-rs)、加えて p128_health.json の bad が空
usage: python3 scripts/p136/usable.py <work> --sha <sha256> --arm O|P|Rs|Rs_d [--why]   (exit 0 = 使える、1 = 使えない)
"""
import ast, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.realpath(os.path.join(ROOT, 'data/raw'))
NEED = {33, 34, 35}
LAST = 36
K_ICE = re.compile(r'^ICE の採点済み分子が入力に足りない$')
K_FUSE = re.compile(r'^融合後の並べ替え \(\d+\) が GLACIER の採点分子数を超える = ICE が効いている$')
N_ROLE = {'P': 10, 'Rs': None}   # Rs の役の数は MANIFEST から (parity_fixture が無い)


def check(w, sha, arm):
    assert sha and re.fullmatch(r'[0-9a-f]{64}', sha), ('--sha は 64 桁の sha256', sha)
    assert arm in ('O', 'P', 'Rs', 'Rs_d'), arm
    need, last_c = ({40, 41, 42, 43}, 44) if arm == 'Rs_d' else (NEED, LAST)
    if arm == 'Rs_d':
        arm = 'Rs'
        try:
            h128 = json.load(open(os.path.join(w, 'kroot/kaggle/working/p128_health.json')))
        except Exception as e:
            return False, f'p128_health.json が読めない {e!r}'[:200]
        if h128.get('bad') != [] or h128.get('arm') != 'NP_full_R':
            return False, f"δ と守りの健全性: bad {h128.get('bad')} arm {h128.get('arm')}"
    try:
        r = json.load(open(os.path.join(w, 'run.json')))
    except Exception as e:
        return False, f'run.json が読めない {e!r}'[:200]
    if r.get('nb_sha256') != sha:
        return False, f"NB の sha が期待と違う ({(r.get('nb_sha256') or '')[:12]} != {sha[:12]})"
    cells = {c['i'] for c in r.get('cells', [])}
    if not need <= cells:
        return False, f'cells {sorted(need - cells)} が走っていない ({(r.get("error") or "")[:200]})'
    wk = os.path.join(w, 'kroot/kaggle/working')
    if not os.path.exists(os.path.join(wk, 'submission.csv')):
        return False, 'submission.csv が無い'
    note = ''
    if arm != 'O':
        if 11 not in cells:
            return False, 'code cell 11 (engine 1 の健全性) が走っていない'
        try:
            e1 = json.load(open(os.path.join(wk, 'p136_e1.json')))
        except Exception as e:
            return False, f'p136_e1.json が読めない {e!r}'[:200]
        if e1.get('bad') or not e1.get('n_run') or 'ModelBank' not in str(e1.get('bank_type')):
            return False, f"engine 1 の健全性: bad {e1.get('bad')} n_run {e1.get('n_run')} bank_type {e1.get('bank_type')}"
        try:
            log = open(os.path.join(w, 'run.log'), errors='replace').read()
        except Exception as e:
            return False, f'run.log が読めない {e!r}'[:200]
        roles = set(re.findall(rf'^\[p136\] I2 {arm} (\S+) ', log, re.M))
        try:
            man = json.load(open(os.path.join(os.path.realpath(os.path.join(wk, '..', 'input', {'P': 'casmi26-p136-p', 'Rs': 'casmi26-p136-rs'}[arm])), 'MANIFEST.json')))
            need_roles = set(man['role'])
        except Exception as e:
            return False, f'役の MANIFEST が読めない {e!r}'[:200]
        if roles != need_roles:
            return False, f'I2 の入口の行が役と合わない (log {sorted(roles)}、MANIFEST {sorted(need_roles)})'
        note = f' | e1 n_run {e1.get("n_run")} el≠0 {e1.get("n_el_nonzero")} | I2 {len(roles)} 役'
    if last_c in cells and r.get('ok'):
        return True, 'cell 36 まで走った' + note
    panel = os.path.realpath(r.get('comp') or '') != RAW
    if not panel:
        return False, f"visible で cell 36 まで ok でない ({(r.get('error') or '')[:200]})"
    tb = r.get('traceback') or ''
    last = re.findall(r'nbcell(\d+)', tb)
    err = r.get('error') or ''
    m = re.match(r"^AssertionError\((\[.*\])\)$", err, re.S)
    try:
        msgs = ast.literal_eval(m.group(1)) if m else None
    except Exception:
        msgs = None
    if not last or last[-1] != str(last_c):
        return False, f'panel の落ちが cell 36 でない ({last[-1:]}, {err[:200]})'
    if not msgs or not all(K_ICE.match(str(x)) or K_FUSE.match(str(x)) for x in msgs):
        return False, f'cell 36 の落ちが既知の panel の型でない ({err[:300]})'
    return True, f'panel の cell 36 の既知の型 {msgs}' + note


if __name__ == '__main__':
    a = sys.argv[1:]
    assert '--sha' in a and '--arm' in a, 'usage: usable.py <work> --sha <sha256> --arm O|P|Rs [--why]'
    ok, why = check(a[0], a[a.index('--sha') + 1], a[a.index('--arm') + 1])
    if '--why' in a:
        print(('usable' if ok else 'NOT usable'), os.path.basename(a[0].rstrip('/')), why)
    sys.exit(0 if ok else 1)
