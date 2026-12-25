"""PROP-147 段 4 の smoke の run が「使える」か (scripts/p147_smoke_chain.sh の smk_usable、欄は env P147_K)。scripts/p136/usable.py の Rs_d の線
(腕の名前を欄の腕に) に次を足す:
  (1) 守りの θ・kernel・submission の list = 欄の規則 (p128_health.json の theta_on・kernel・sub、θ は make_nb.json)
  (2) B の 4 本: stk の健全性 p147_health.json (窓の行 > 0・値 (0, 1]・窓の外は欠け・窓のある分子ごとに順位 1)。ap: p145_health.json (pop で替わった行 > 0・
      確率 = sigmoid(raw)・w 0.15)
  (3) soft で通したセルが無い (rule p147-rule-lb4 の quota.assert_previous_submission (3): 答えを書き換えるセル 51・52 は soft の後ろに来ない)。
      panel の区画で run が落ちてよいのは最後の段の健全性 (code の序数 44 = cell 56、submission.csv を書き換えない) だけ (Rs_d の線のまま)
  (4) cell 50 の submission.csv が move されている (submission_pre147.csv が在る)
使い方: P147_K=<欄> usable.py <work> --sha <sha256> [--why]   (exit 0 = 使える、1 = 使えない)
"""
import json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
K = os.environ.get('P147_K', '')
MK = json.load(open(os.path.join(ROOT, 'experiments/evidence/p147-smoke/make_nb.json')))['kernels'][K]
_P = os.path.join(HERE, '..', 'p136', 'usable.py')
src = open(_P).read()
a0 = "h128.get('arm') != 'NP_full_R'"
assert src.count(a0) == 1 and src.count("if __name__ == '__main__':") == 1
U = types.ModuleType('p136_usable_p147'); U.__file__ = _P
exec(compile(src.replace(a0, f"h128.get('arm') != {MK['arm']!r}").replace("if __name__ == '__main__':", "if False:"), 'usable_p147', 'exec'), U.__dict__)


def check(w, sha):
    wk = os.path.join(w, 'kroot/kaggle/working')
    try:
        r = json.load(open(os.path.join(w, 'run.json')))
        h8 = json.load(open(os.path.join(wk, 'p128_health.json')))
        hx = json.load(open(os.path.join(wk, 'p145_health.json' if K == 'p147ap' else 'p147_health.json')))
    except Exception as e:
        return False, f'run.json・p128・p147/p145 の health が読めない {e!r}'[:200]
    if h8.get('theta_on') != MK['theta'] or h8.get('kernel') != MK['kernel'] or h8.get('sub') != ('on' if MK['guard'] else 'off'):
        return False, f"θ・kernel・sub が欄と違う ({h8.get('theta_on')}, {h8.get('kernel')}, {h8.get('sub')}) != ({MK['theta']}, {MK['kernel']}, guard {MK['guard']})"
    if K == 'p147ap':
        if not hx.get('changed_rows') or hx.get('sigmoid_err') is None or hx['sigmoid_err'] >= 1e-6 or hx.get('w') != 0.15:
            return False, f'pop の腕の健全性: {hx}'
        note = f" | p145 pop 替わった行 {hx['changed_rows']}/{hx['rows']} na {hx['na']:.3f} pop の無い分子 {hx['mols_nopop']}/{hx['mols']}"
    else:
        if (not hx.get('win_rows') or not hx.get('mols_win') or not (hx.get('stk_min') or 0) > 0 or (hx.get('stk_max') or 9) > 1 or not hx.get('stk_nan_out')
                or hx.get('mols_top1') != hx.get('mols_win') or hx.get('arm') != MK['arm']):
            return False, f'stk の健全性: {hx}'
        note = f" | p147 stk 窓の行 {hx['win_rows']}/{hx['rows']} ({hx['win_frac']:.3f}) 窓のある分子 {hx['mols_win']}/{hx['mols']}"
    if r.get('soft_fail'):
        return False, f"soft で通したセルがある {[x.get('i') for x in r['soft_fail']]} (答えを書き換えるセルの後ろの soft だけでなく全部を禁じる)"
    if not os.path.exists(os.path.join(wk, 'submission_pre147.csv')):
        return False, 'cell 50 の submission.csv が move されていない (submission_pre147.csv が無い)'
    ok, why = U.check(w, sha, 'Rs_d')
    return ok, why + note + f" | θ {h8.get('theta_on')} sub {h8.get('sub')} 発火 {(h8.get('fire') or {}).get('n')}"


if __name__ == '__main__':
    a = sys.argv[1:]
    assert '--sha' in a, '使い方: usable.py <work> --sha <sha256> [--why]'
    ok, why = check(a[0], a[a.index('--sha') + 1])
    if '--why' in a:
        print(('usable' if ok else 'NOT usable'), os.path.basename(a[0].rstrip('/')), why)
    sys.exit(0 if ok else 1)
