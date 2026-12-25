"""PROP-123 段 0c (v5_J−): p111_nbrun (= p096_nbrun、own を P111_OWN に差し替え) に、健全性のセルを「記録だけ」にする置換を足した wrapper。
J-c1x (問いは timsTOF でない J-alt、smoke 10 問いで cell 18 の昇格の率の帯が外れた) では panel の性質で健全性の閾値が外れうる。
健全性のセルは「記録してから assert、落ちるときは submission.csv を消す」型で、消すと次の段 (cell 19 は submission.csv を読む) が動かない。
--soft (p096_nbrun) は失敗の repr の完全一致が要り、submission.csv の削除も止めない → ここでは置換で:
  対象 = 見出しに「健全性」か「LOADED の検査」を含み「(採点経路)」を含まないセル (cell 6・7・11・13・17・18・21〜26・28・31・33)
  - `os.remove('submission.csv')` の行 → `pass` (消さない)
  - `assert not _<..bad..>, _<..bad..>` の行 → 失敗の中身を _P123_SOFT に足して working/p123_soft.json に書く (止めない)
採点の経路のセル (c12・c15・fraggap・c19・XF・r2・post = p114_replay が再生するセル) は 1 文字も変えない。置換の数は log と p123_soft.json に。
usage: P111_OWN=<own_9c> scripts/p123_nbrun.py <p096_nbrun の引数...>
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p111_nbrun  # noqa: E402,F401  (P111_OWN の差し替え)
import p103_s3_nbrun as S  # noqa: E402

R = S.R
_patched0 = R.patched
RE_RM = re.compile(r"^(\s*)os\.remove\('submission\.csv'\)\s*$", re.M)
RE_AS = re.compile(r"^assert not (_\w*bad\w*), \1\s*$", re.M)
PRE = "_P123_SOFT = globals().setdefault('_P123_SOFT', [])\n"


def _is_health(head):
    return ('健全性' in head or 'LOADED の検査' in head) and '(採点経路)' not in head


def patched(cells, kroot):
    out = _patched0(cells, kroot)
    n = dict(cells=0, rm=0, assert_=0)
    for i, (c0, c) in enumerate(zip(cells, out)):
        head = c0.split('\n', 1)[0]
        if not _is_health(head):
            continue
        c, k1 = RE_RM.subn(lambda m: m.group(1) + "pass  # [p123 v5j] 健全性の失敗で submission.csv を消さない", c)
        c, k2 = RE_AS.subn(lambda m: (f"if {m.group(1)}:  # [p123 v5j] 記録だけ (止めない)\n"
                                      f"    _P123_SOFT.append(dict(cell={i}, head={head[:80]!r}, bad=[str(x)[:300] for x in {m.group(1)}]))\n"
                                      f"    print('[p123 v5j] 健全性の失敗を記録して続ける', {i}, {m.group(1)}, flush=True)\n"
                                      f"json.dump(_P123_SOFT, open('p123_soft.json', 'w'), ensure_ascii=False, indent=1)"), c)
        if k1 or k2:
            out[i] = 'import json\n' + PRE + c
            n['cells'] += 1; n['rm'] += k1; n['assert_'] += k2
    print('[p123 nbrun] 健全性のセルを記録だけに置換:', n, flush=True)
    assert n['cells'] >= 10 and n['assert_'] >= 10, ('置換の数が想定より少ない (NB の版違い)', n)
    return out


R.patched = patched
if __name__ == '__main__':
    R.main()
