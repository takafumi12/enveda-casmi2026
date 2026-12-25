"""PROP-136 I1: smoke の区画ごとの engine 1 の入口の list (working/p121/lists_c12.pkl = dict(BASE, PC, ENG)) を参照の smoke と中身で比べる。

smoke_answer_match.py は pkl を byte でしか比べない。lists_c12.pkl の PC は pc_runner の pc_lists.json (別プロセスの完了順で key が並ぶ、
answer_match も「json_key_order_only」で揺れと読む) を読んだ dict なので、中身が同じでも key の挿入順で byte が変わる
(11-11 の smoke-o の visible: 解いた物は == で一致、PC の key の順だけが違った)。ここでは W′ の json の規則に合わせて
  - dict は key の集合と値を比べ、key の順は問わない (順だけ違えば key_order_only に数える)
  - list・tuple は順を問う (tuple と list は同じ扱い)
  - float は |差| < abs か両方の |値| < near0 を揺れ (既定 W′ の 4e-15・1e-9)。numpy の配列は shape・dtype を揃え同じ規則
  - 他は == (str・int・bool・None)
で比べる。区画ごとに BASE・PC・ENG の分子の数、値の違う分子の数と例を出す。

付加イオンの同点 (27 人目、11-12。smoke_d の visible の不一致を調べた後に足した。理由は下):
  engine 1 は merge_spectra の後に `ad = max(set(adducts), key=adducts.count)` で問いの付加イオンを 1 つ選ぶ
  (scripts/p136/ahmed/casmi/engine.py:349・v1fe_code_casmi/engine.py:356)。最頻が 2 種以上で同点の分子は set の順 = PYTHONHASHSEED で
  選ぶ付加イオンが替わり、ranker の特徴と点が替わる (21 人目の injid: EV1 の 15 問い中 6、c1112-ADTIE)。NB は 1 process で固定できない。
  smoke_d の visible で BASE の不一致は 12 分子中 1 (m_068354、付加イオン 3 種が 2 本ずつの同点)。候補の pool (mol.jsonl の時間以外)・
  A の表・ENG・PC は一致し、同点の他の 2 分子は一致した (2 種の同点で同じ選びになる確率 1/2)。
  → `--tie-test <test.parquet> --tie-parts BASE` を渡すと、その part で**同点の分子の不一致だけ**を adtie_jitter に数えて通す。
  同点でない分子の不一致・分子の集合の違い・他の part の不一致はこれまでどおり mismatch。同点の分子が test に 0 なら落ちる (配線切れと区別)。
usage: python scripts/p136/lists_match.py --ref-smoke <dir> --new-smoke <dir> --out <json> [--tie-test <test.parquet> --tie-parts BASE] 区画...
       (参照の無い区画は skipped に数え、比べた区画が 0 なら落ちる)
"""
import argparse
import json
import math
import os
import pickle
import sys

import numpy as np

REL = 'kroot/kaggle/working/p121/lists_c12.pkl'


class Cmp:
    def __init__(self, abs_tol, near0):
        self.abs, self.near0 = abs_tol, near0
        self.jitter = 0          # 揺れで一致した float の数
        self.max_abs = 0.0
        self.key_order = 0       # key の順だけ違った dict の数

    def f(self, a, b):
        if a == b or (math.isnan(a) and math.isnan(b)):
            return True
        d = abs(a - b)
        if d < self.abs or (abs(a) < self.near0 and abs(b) < self.near0):
            self.jitter += 1
            self.max_abs = max(self.max_abs, d)
            return True
        return False

    def eq(self, a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            if set(a) != set(b):
                return False
            if list(a) != list(b):
                self.key_order += 1
            return all(self.eq(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(self.eq(x, y) for x, y in zip(a, b))
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            a, b = np.asarray(a), np.asarray(b)
            if a.shape != b.shape or a.dtype != b.dtype:
                return False
            if a.dtype.kind == 'f':
                return all(self.f(float(x), float(y)) for x, y in zip(a.ravel(), b.ravel()))
            return bool(np.array_equal(a, b))
        if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
            return self.f(float(a), float(b))
        if type(a) is not type(b) and not (isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer))):
            return False
        return a == b


def tie_mols(test_parquet):
    import pandas as pd
    T = pd.read_parquet(test_parquet, columns=['molecule_id', 'adduct'])
    out = set()
    for m, g in T.groupby('molecule_id', sort=False):
        c = g.adduct.astype(str).value_counts()
        if len(c) >= 2 and c.iloc[0] == c.iloc[1]:
            out.add(m)
    assert out, f'付加イオンが同点の分子が 0 ({test_parquet}、読み込みの失敗と区別できない)'
    return out


def one(ref_pk, new_pk, abs_tol, near0, ties=frozenset(), tie_parts=()):
    A, B = pickle.load(open(ref_pk, 'rb')), pickle.load(open(new_pk, 'rb'))
    assert isinstance(A, dict) and isinstance(B, dict), 'lists_c12.pkl が dict でない'
    out = dict(keys_ref=sorted(A), keys_new=sorted(B), parts={})
    ok = set(A) == set(B)
    c = Cmp(abs_tol, near0)
    for part in sorted(set(A) & set(B)):
        a, b = A[part], B[part]
        assert isinstance(a, dict) and isinstance(b, dict), f'{part} が dict でない'
        assert len(a) > 0, f'参照の {part} が 0 分子 (配線切れと区別できない)'
        only_r, only_n = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        diff_all = [m for m in sorted(set(a) & set(b)) if not c.eq(a[m], b[m])]
        tie_ok = [m for m in diff_all if part in tie_parts and m in ties]
        diff = [m for m in diff_all if m not in tie_ok]
        if list(a) != list(b):
            c.key_order += 1
        out['parts'][part] = dict(n_ref=len(a), n_new=len(b), only_ref=only_r[:10], only_new=only_n[:10],
                                  n_only_ref=len(only_r), n_only_new=len(only_n), n_diff=len(diff), diff_ex=diff[:10],
                                  key_order_same=list(a) == list(b), n_adtie_jitter=len(tie_ok), adtie_jitter=tie_ok[:10],
                                  n_tie_mols_in_part=len(ties & set(a)) if part in tie_parts else None)
        ok = ok and not only_r and not only_n and not diff
    n_tie = sum(v.get('n_adtie_jitter', 0) for v in out['parts'].values())
    kind = 'mismatch' if not ok else ('strict' if c.jitter == 0 and c.key_order == 0 and n_tie == 0 and open(ref_pk, 'rb').read() == open(new_pk, 'rb').read()
                                      else 'jitter')
    out.update(kind=kind, n_float_jitter=c.jitter, max_abs=c.max_abs, n_dict_key_order_only=c.key_order)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref-smoke', required=True)
    ap.add_argument('--new-smoke', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--abs', type=float, default=4e-15)
    ap.add_argument('--near0', type=float, default=1e-9)
    ap.add_argument('--tie-test', default=None, help='付加イオンの同点を数える test.parquet (docstring)')
    ap.add_argument('--tie-parts', default='', help='同点の分子の不一致を通す part (カンマ区切り、例 BASE)')
    ap.add_argument('names', nargs='+')
    a = ap.parse_args()
    tie_parts = tuple(x for x in a.tie_parts.split(',') if x)
    assert bool(a.tie_test) == bool(tie_parts), '--tie-test と --tie-parts は組で渡す'
    ties = tie_mols(a.tie_test) if a.tie_test else frozenset()
    res, skipped = {}, []
    for n in a.names:
        r, w = os.path.join(a.ref_smoke, n, REL), os.path.join(a.new_smoke, n, REL)
        if not os.path.isfile(r):
            skipped.append(n)
            continue
        if not os.path.isfile(w):
            res[n] = dict(kind='mismatch', why='新の側に lists_c12.pkl が無い')
            continue
        res[n] = one(r, w, a.abs, a.near0, ties, tie_parts)
    assert res, f'比べた区画が 0 (参照の無い区画 {skipped})'
    bad = [n for n, v in res.items() if v['kind'] == 'mismatch']
    verdict = 'mismatch' if bad else ('strict' if all(v['kind'] == 'strict' for v in res.values()) else 'jitter')
    doc = dict(tie=dict(test=a.tie_test, parts=list(tie_parts), n_tie_mols_test=len(ties)), rule='lists_c12.pkl を解いて比べる: dict は key の順を問わず、list は順を問い、float は W′ の揺れ (|差| < abs か両方 |値| < near0)',
               params=dict(abs=a.abs, near0=a.near0, rel=REL), ref_smoke=a.ref_smoke, new_smoke=a.new_smoke,
               skipped=skipped, verdict=verdict, pass_=not bad, pairs=res)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(doc, open(a.out, 'w'), indent=1, ensure_ascii=False, default=str)
    for n, v in res.items():
        print(f'[lists_match] {n}: {v["kind"]}', {p: (x['n_ref'], x['n_diff'], x.get('n_adtie_jitter')) for p, x in v.get('parts', {}).items()},
              f'key の順だけ違う dict {v.get("n_dict_key_order_only")}', f'float の揺れ {v.get("n_float_jitter")}')
    print(f'[lists_match] 判定 {verdict} (不一致 {bad}、参照なし {skipped})')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
