"""PROP-149 の smoke の run が「使える」か (scripts/p149_smoke_chain.sh の smk_usable)。δ_R の線 (scripts/p136/usable.py の Rs_d、そのまま呼ぶ) に、
P1 のセル (F1 版: セル 56 = code の序数 44、段の健全性 PROP-026 の前) の健全性を足す:
  (1) code の序数 44 (P1) が走り run が ok、p149_health.json が読める、submission_delta.csv と p149/p1_in.parquet・p1_written.json がある
  (2) p149_health.json: 分子の数 = sample の数、印 + 知名度の list + 空 = C の表の分子、stereo 0、list の最長 ≤ 25、pop が全部欠けでない
  (3) 段の健全性 (セル 57 = code の序数 45) の soft の落ち: panel の区画 (comp が data/raw でない) では 1 件だけ・code 45 だけ (scripts/p149/nbrun.py が許す)、
      visible では 0 件 (δ_R の健全性は visible で全部通る)
  (4) soft で通したセルの後ろに答えを書き換えるセルが無い (版 1 の配線切れの型、§6.3): soft の落ちの序数 > P1 の序数、soft の落ちより後ろの code セルの
      source に submission.csv を書き換える書き方 (make_nb の WRITE_RE) が無い、最後の submission.csv の sha = P1 が書いた直後の sha (p149/p1_written.json)
使い方: usable.py <work> --sha <sha256> [--why]   (exit 0 = 使える、1 = 使えない)
"""
import hashlib, json, os, re, sys, types

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.realpath(os.path.join(ROOT, 'data/raw'))
_P = os.path.join(HERE, '..', 'p136', 'usable.py')
src = open(_P).read()
assert src.count("if __name__ == '__main__':") == 1
U = types.ModuleType('p136_usable_p149'); U.__file__ = _P
exec(compile(src.replace("if __name__ == '__main__':", "if False:"), 'usable_p149', 'exec'), U.__dict__)


P1_ORD, H_ORD = 44, 45   # code の序数 (P1・段の健全性)
WRITE_RE = r"to_csv\(\s*['\"]submission\.csv|open\(\s*['\"]submission\.csv['\"]\s*,\s*['\"][wa]|\b(copy|copyfile|copy2|move|replace|rename)\([^)]*submission\.csv"


def check(w, sha):
    wk = os.path.join(w, 'kroot/kaggle/working')
    try:
        r = json.load(open(os.path.join(w, 'run.json')))
        h = json.load(open(os.path.join(wk, 'p149_health.json')))
    except Exception as e:
        return False, f'run.json か p149_health.json が読めない {e!r}'[:200]
    cells = {c['i'] for c in r.get('cells', [])}
    if P1_ORD not in cells or H_ORD not in cells or not r.get('ok'):
        return False, f"P1 (code {P1_ORD}) か段の健全性 (code {H_ORD}) が走っていないか ok でない ({(r.get('error') or '')[:200]})"
    for f in ('submission_delta.csv', 'p149/p1_in.parquet', 'p149/p1_written.json', 'submission.csv'):
        if not os.path.exists(os.path.join(wk, f)):
            return False, f'{f} が無い'
    wy = h.get('why') or {}
    if (h.get('n_mol') != h.get('samp_n') or h.get('stereo') != 0 or (h.get('len_dist') or {}).get('max', 99) > 25 or not h.get('n_mol_A')
            or h.get('pop_na_rows') is None or h['pop_na_rows'] >= 1.0 or wy.get('flag', 0) + wy.get('popA', 0) + wy.get('noA', 0) + wy.get('empty_after_destereo', 0) != h.get('n_mol')):
        return False, f'P1 の健全性: {h}'[:400]
    sf = [x['i'] for x in r.get('soft_fail', [])]
    panel = os.path.realpath(r.get('comp') or '') != RAW
    want = [H_ORD] if panel else []
    if [x for x in sf if x == H_ORD] != want:
        return False, f'code {H_ORD} の soft の落ちが期待と違う (panel {panel}、soft {sf})'
    # (4) soft の後ろに答えを書き換えるセルが無い
    nb = json.load(open(r['nb']))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    if not code[P1_ORD].startswith('# [PROP-149] P1') or not code[H_ORD].startswith('# [PROP-026 追加] 段の健全性'):
        return False, 'NB の code の序数 44・45 が P1・段の健全性でない'
    for s0 in sf:
        if s0 <= P1_ORD:
            return False, f'soft の落ち (code {s0}) が P1 (code {P1_ORD}) より前 = P1 に届かない経路'
        wr = [k for k in range(s0 + 1, len(code)) if re.search(WRITE_RE, code[k])]
        if len(code) - 1 > s0 and wr:
            return False, f'soft の落ち (code {s0}) の後ろに submission.csv を書き換えるセル {wr}'
    pw = json.load(open(os.path.join(wk, 'p149/p1_written.json')))
    if hashlib.sha256(open(os.path.join(wk, 'submission.csv'), 'rb').read()).hexdigest() != pw.get('sha256'):
        return False, '最後の submission.csv が P1 の書いた file と違う (P1 の後ろで書き換わった)'
    ok, why = U.check(w, sha, 'Rs_d')
    return ok, why + f" | p149 印 {wy.get('flag')} 知名度 {wy.get('popA')} A 無し {wy.get('noA')} / {h.get('n_mol')} soft {sf}"


if __name__ == '__main__':
    a = sys.argv[1:]
    assert '--sha' in a, '使い方: usable.py <work> --sha <sha256> [--why]'
    ok, why = check(a[0], a[a.index('--sha') + 1])
    if '--why' in a:
        print(('usable' if ok else 'NOT usable'), os.path.basename(a[0].rstrip('/')), why)
    sys.exit(0 if ok else 1)
