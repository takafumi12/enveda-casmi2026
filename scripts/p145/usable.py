"""PROP-145 の smoke の run が「使える」か (scripts/p145_smoke_chain.sh の smk_usable)。PROP-143 の scripts/p143/usable.py の写し
(scripts/p136/usable.py の Rs_d の線 + 腕の名前 NP_full_Rfz + 族の上書きの健全性 p143_health.json) に、off の腕の健全性 (p145_health.json:
pop で替わった行 > 0・確率 = sigmoid(raw)) と守りの θ = θ_off (p128_health.json の theta_on、experiments/evidence/p145-smoke/nb_theta.json) を足す。
使い方: usable.py <work> --sha <sha256> [--why]   (exit 0 = 使える、1 = 使えない)
"""
import json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
_P = os.path.join(HERE, '..', 'p136', 'usable.py')
src = open(_P).read()
a0 = "h128.get('arm') != 'NP_full_R'"
assert src.count(a0) == 1 and src.count("if __name__ == '__main__':") == 1
U = types.ModuleType('p136_usable_p145'); U.__file__ = _P
exec(compile(src.replace(a0, "h128.get('arm') != 'NP_full_Rfz'").replace("if __name__ == '__main__':", "if False:"), 'usable_p145', 'exec'), U.__dict__)
TH = float(json.load(open(os.path.join(ROOT, 'experiments/evidence/p145-smoke/nb_theta.json')))['choice']['theta'])


def check(w, sha):
    wk = os.path.join(w, 'kroot/kaggle/working')
    try:
        h = json.load(open(os.path.join(wk, 'p143_health.json')))
        h5 = json.load(open(os.path.join(wk, 'p145_health.json')))
        h8 = json.load(open(os.path.join(wk, 'p128_health.json')))
    except Exception as e:
        return False, f'p143・p145・p128 の health が読めない {e!r}'[:200]
    st = h.get('st') or {}
    if not st.get('mols') or st.get('self_bad_rows') != 0 or st.get('q_nonzero_mols') != st.get('mols') or not st.get('changed_rows'):
        return False, f'族の上書きの健全性: {st}'
    if not h5.get('changed_rows') or (h5.get('sigmoid_err') is None) or h5['sigmoid_err'] >= 1e-6 or h5.get('w') != 0.15:
        return False, f'off の腕の健全性: {h5}'
    if h8.get('theta_on') != TH:
        return False, f"守りの θ が θ_off でない ({h8.get('theta_on')} != {TH})"
    ok, why = U.check(w, sha, 'Rs_d')
    return ok, why + (f" | p143 族 mols {st['mols']} | p145 pop 替わった行 {h5['changed_rows']}/{h5['rows']} na {h5['na']:.3f} "
                      f"pop の無い分子 {h5['mols_nopop']}/{h5['mols']} θ {h8.get('theta_on')}")


if __name__ == '__main__':
    a = sys.argv[1:]
    assert '--sha' in a, '使い方: usable.py <work> --sha <sha256> [--why]'
    ok, why = check(a[0], a[a.index('--sha') + 1])
    if '--why' in a:
        print(('usable' if ok else 'NOT usable'), os.path.basename(a[0].rstrip('/')), why)
    sys.exit(0 if ok else 1)
