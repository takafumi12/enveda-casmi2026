"""PROP-143 段 2 の smoke の run が「使える」か (scripts/p143_smoke_chain.sh の smk_usable)。scripts/p136/usable.py の Rs_d と同じ線に、
δ の腕の名前を NP_full_Rfz に替え、族の上書きの健全性 (p143_health.json: 上書きした分子 > 0・self-test の外れ 0・Q の族が全部 0 の分子 0・替わった行 > 0) を足す。
使い方: usable.py <work> --sha <sha256> [--why]   (exit 0 = 使える、1 = 使えない)
"""
import json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__))
_P = os.path.join(HERE, '..', 'p136', 'usable.py')
src = open(_P).read()
a0 = "h128.get('arm') != 'NP_full_R'"
assert src.count(a0) == 1 and src.count("if __name__ == '__main__':") == 1
U = types.ModuleType('p136_usable_p143'); U.__file__ = _P
exec(compile(src.replace(a0, "h128.get('arm') != 'NP_full_Rfz'").replace("if __name__ == '__main__':", "if False:"), 'usable_p143', 'exec'), U.__dict__)


def check(w, sha):
    try:
        h = json.load(open(os.path.join(w, 'kroot/kaggle/working/p143_health.json')))
    except Exception as e:
        return False, f'p143_health.json が読めない {e!r}'[:200]
    st = h.get('st') or {}
    if not st.get('mols') or st.get('self_bad_rows') != 0 or st.get('q_nonzero_mols') != st.get('mols') or not st.get('changed_rows'):
        return False, f'族の上書きの健全性: {st}'
    ok, why = U.check(w, sha, 'Rs_d')
    return ok, why + f" | p143 族 mols {st['mols']} self_max {st.get('self_max')} changed {st.get('changed_rows')}/{st.get('rows')}"


if __name__ == '__main__':
    a = sys.argv[1:]
    assert '--sha' in a, '使い方: usable.py <work> --sha <sha256> [--why]'
    ok, why = check(a[0], a[a.index('--sha') + 1])
    if '--why' in a:
        print(('usable' if ok else 'NOT usable'), os.path.basename(a[0].rstrip('/')), why)
    sys.exit(0 if ok else 1)
