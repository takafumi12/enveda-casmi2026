"""smoke の答えの file を参照 (前の smoke・改修の前の run) と比べる共通の部品 (2026-11-06、scripts/smoke_lib.sh の smk_match が呼ぶ)。

file ごとの判定は 3 つ:
  strict  : byte が同じ (how=bytes)、または読み込んだ値が許容なしで同じ (how=values。parquet・csv・json・npz の書き方だけの差)
  jitter  : 「揺れで一致」。差が既定の線 W′ の揺れだけ (下)。strict とは分けて数と最大の差を記録する
  mismatch: それ以外の差・片方に無い・読めない
既定の線 W′ (PROP-125 W3a の rules_add10 W3a_amend_control と PROP-121 W3_amend_control の型、PROP-130 §6.6 の司令の読みを既定にした):
  (1) 表 (parquet・csv) は行数・列名・列の順・dtype が同じで、行の順のまま比べる。float でない列は完全一致 (欠け同士は一致)
  (2) float の列は完全一致か、|差| < --abs (既定 4e-15) の差だけを揺れとみなす (lib の 0 付近の雑音、PROP-130 rest_0 は最大 1.9e-15)
      旧と新の両方の |値| < --near0 (既定 1e-9) の差も揺れ (0 付近の値から計算した列、PROP-129 rest_0 の lib_r は 5.6e-15、11-06 司令)
      --ulp N を付けると dtype の ULP で N 以下の差も揺れに足す (既定 0 = 足さない。別の CPU と比べるときに、値を見る前に決めて付ける)
  (3) 順位の列 (名前が <X>_rank の int の列で、同じ表に float の列 <X> がある) は、差のある行の全部で旧と新の両方の |<X>| < --near0
      (既定 1e-9) なら揺れ (0 付近の同点の入れ替わり)。1 行でも外れれば不一致
  (4) json は読み込んだ値を比べる。list の順は問い、dict の key の順は問わない (key の集合と値が同じなら揺れ、順だけ違う数を記録。
      PROP-129 の 131 改修で key の入る順だけ変わった、11-06 司令)。float は (2) と同じ揺れを許す。順位の規則は無い
  (5) npz は配列ごとに shape・dtype を揃え、float は (2) と同じ揺れを許す。他の拡張子 (pkl・txt 等) は byte だけ
  --ignore-cols REGEX: 表の列のうち名前が合う物は比べない (腕の重みで必ず変わる点の列を外す、PROP-130 の W の型)。外した列は記録する
比べる file: 参照の working の下で --pat (fnmatch、* は / も含む) に合い --exclude に合わない物。既定は PROP-131 の I1 の答えの file
  (scripts/p131_i1_cond.py の ANS と NOT_ANS)。施策の file (例 p133/*) は --pat を足す (--no-default-pat なら --pat だけ)。新の側にだけある答えの file も不一致に数える
  (--allow-missing GLOB で名指しして外せる)
判定: 全 pair の全 file が strict か jitter なら通過 (exit 0)。--require strict なら jitter も不通過 (exit 1)。読み込みの失敗・比べる file 0 件は exit 2
出力 (--out): 判定・file ごとの kind・揺れの列と行数と最大の差 (分子 id は書かない)。
usage:
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/smoke_answer_match.py --pair <名前> <参照の run か working> <新の run か working> \
      [--pair ...] [--pat GLOB ...] [--exclude GLOB ...] [--ignore-cols REGEX] [--abs 4e-15] [--near0 1e-9] [--ulp 0] [--require jitter|strict] [--out J]
  --selftest: 合成の表で strict・jitter・不一致の 3 つが出ることを確かめる
"""
import argparse, fnmatch, json, os, re, sys

ANS_DEFAULT = ['submission*.csv', 'eng_lists*.json', 'pc_lists*.json', 'p125/*', 'p128/*', 'p085_inj.pkl', 'p086_*.json', 'p096_qz.npz']
EXCLUDE_DEFAULT = ['p125/gl_add/*.meta.json', 'p125/ice_add/*.meta.json']
RULE = ('W′: 表は行数・列・dtype・行の順が同じで、float でない列は完全一致。float は |差| < abs か両方の |値| < near0 (と、付ければ ≤ ulp ULP) を揺れ、'
        '<X>_rank は差のある行の全部で両方の |<X>| < near0 なら揺れ。json は list の順を問い dict の key の順は問わず、float は揺れを許す。他は byte')


def working(p):
    """run の dir (kroot/kaggle/working を持つ) か working そのものを受ける"""
    w = os.path.join(p, 'kroot/kaggle/working')
    return w if os.path.isdir(w) else p


def list_files(root, pats, excl):
    out = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            rel = os.path.relpath(os.path.join(dp, f), root)
            if any(fnmatch.fnmatch(rel, x) for x in excl):
                continue
            if any(fnmatch.fnmatch(rel, x) for x in pats):
                out.append(rel)
    return sorted(out)


class Tol:
    def __init__(self, abs_tol, near0, ulp):
        self.abs, self.near0, self.ulp = abs_tol, near0, ulp

    def float_ok(self, a, b):
        """a・b は同じ形の float の配列。戻り値 (完全一致でない行の mask, 揺れで許せない行の mask, 最大の差)"""
        import numpy as np
        a64, b64 = a.astype(np.float64), b.astype(np.float64)
        same = (a64 == b64) | (np.isnan(a64) & np.isnan(b64))
        ne = ~same
        d = np.abs(a64 - b64)
        ok = (d < self.abs) | ((np.abs(a64) < self.near0) & (np.abs(b64) < self.near0))
        if self.ulp > 0:
            sp = np.spacing(np.maximum(np.abs(a), np.abs(b)).astype(a.dtype)).astype(np.float64)
            ok |= d <= self.ulp * sp
        bad = ne & ~(ok & np.isfinite(d))
        return ne, bad, (float(d[ne].max()) if ne.any() else 0.0)


def obj_ne(a, b):
    import numpy as np

    def one(x, y):
        if x is None and y is None:
            return False
        if isinstance(x, float) and isinstance(y, float) and x != x and y != y:
            return False
        try:
            return not bool(x == y)
        except Exception:
            return True
    return np.array([one(x, y) for x, y in zip(a, b)], dtype=bool)


def cmp_frame(A, B, tol, ignore):
    """表の比較。戻り値 (kind, detail)"""
    import numpy as np
    det = {}
    if list(A.columns) != list(B.columns):
        return 'mismatch', dict(why='列が違う', only_ref=[c for c in A.columns if c not in B.columns][:20],
                                only_new=[c for c in B.columns if c not in A.columns][:20])
    if len(A) != len(B):
        return 'mismatch', dict(why='行数が違う', rows_ref=len(A), rows_new=len(B))
    cols = [c for c in A.columns if not (ignore and re.search(ignore, str(c)))]
    if ignore:
        det['ignored_cols'] = [c for c in A.columns if c not in cols]
    dt = {c: (str(A[c].dtype), str(B[c].dtype)) for c in cols if str(A[c].dtype) != str(B[c].dtype)}
    if dt:
        return 'mismatch', dict(det, why='dtype が違う', dtype=dict(list(dt.items())[:20]))
    isf = {c: A[c].dtype.kind in 'fc' for c in cols}
    jit, bad = {}, {}
    for c in cols:
        a, b = A[c].values, B[c].values
        if isf[c]:
            ne, nb, mx = tol.float_ok(a, b)
            if nb.any():
                bad[c] = dict(rows=int(nb.sum()), max_abs=mx, why='float の差が揺れの線を超える')
            elif ne.any():
                jit[c] = dict(rows=int(ne.sum()), max_abs=mx, why=f'|差| < {tol.abs:g} か両方の |値| < {tol.near0:g}' + (f' か ≤ {tol.ulp} ULP' if tol.ulp else ''))
            continue
        ne = obj_ne(a, b)
        if not ne.any():
            continue
        base = c[:-5] if str(c).endswith('_rank') else None
        if base is not None and base in A.columns and A[base].dtype.kind == 'f' and A[c].dtype.kind in 'iu':
            va, vb = A[base].values.astype(np.float64)[ne], B[base].values.astype(np.float64)[ne]
            near = (np.abs(va) < tol.near0) & (np.abs(vb) < tol.near0)
            if near.all():
                jit[c] = dict(rows=int(ne.sum()), max_abs=int(np.abs(a[ne].astype(np.int64) - b[ne].astype(np.int64)).max()),
                              why=f'両方の |{base}| < {tol.near0:g} の行の入れ替わり')
                continue
            bad[c] = dict(rows=int(ne.sum()), rows_not_near0=int((~near).sum()), why=f'順位の差が |{base}| ≥ {tol.near0:g} の行にある')
            continue
        bad[c] = dict(rows=int(ne.sum()), why='float でない列の差')
    if bad:
        return 'mismatch', dict(det, why='列の差', bad=bad, jitter=jit)
    if jit:
        return 'jitter', dict(det, jitter=jit)
    return 'strict', dict(det, how='values')


def cmp_json(a, b, tol, path='$', acc=None):
    """list の順は問い、dict の key の順は問わない。戻り値 (同じか, acc = 揺れの数・最大の差・key の順だけ違う dict の数, 最初の差の path)"""
    acc = acc if acc is not None else dict(n=0, mx=0.0, key_order=0)
    if isinstance(a, bool) or isinstance(b, bool) or not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        if type(a) is not type(b):
            return False, acc, path
        if isinstance(a, dict):
            if set(a) != set(b):
                return False, acc, path + '{keys}'
            if list(a) != list(b):
                acc['key_order'] += 1
            for k in a:
                ok, acc, p = cmp_json(a[k], b[k], tol, f'{path}.{k}', acc)
                if not ok:
                    return False, acc, p
            return True, acc, None
        if isinstance(a, list):
            if len(a) != len(b):
                return False, acc, path + '[len]'
            for i, (x, y) in enumerate(zip(a, b)):
                ok, acc, p = cmp_json(x, y, tol, f'{path}[{i}]', acc)
                if not ok:
                    return False, acc, p
            return True, acc, None
        return a == b, acc, (None if a == b else path)
    if isinstance(a, int) and isinstance(b, int):
        return a == b, acc, (None if a == b else path)
    fa, fb = float(a), float(b)
    if fa == fb or (fa != fa and fb != fb):
        return True, acc, None
    d = abs(fa - fb)
    import numpy as np
    if d < tol.abs or (abs(fa) < tol.near0 and abs(fb) < tol.near0) or (tol.ulp and d <= tol.ulp * float(np.spacing(max(abs(fa), abs(fb))))):
        acc['n'] += 1; acc['mx'] = max(acc['mx'], d)
        return True, acc, None
    return False, acc, path


def cmp_file(po, pn, tol, ignore):
    if open(po, 'rb').read() == open(pn, 'rb').read():
        return 'strict', dict(how='bytes')
    ext = os.path.splitext(po)[1].lower()
    try:
        if ext == '.parquet':
            import pandas as pd
            return cmp_frame(pd.read_parquet(po), pd.read_parquet(pn), tol, ignore)
        if ext == '.csv':
            import pandas as pd
            return cmp_frame(pd.read_csv(po, keep_default_na=False), pd.read_csv(pn, keep_default_na=False), tol, ignore)
        if ext == '.json':
            ok, acc, p = cmp_json(json.load(open(po)), json.load(open(pn)), tol)
            if not ok:
                return 'mismatch', dict(why='json の値が違う', first_diff=p[:200])
            if acc['n'] or acc['key_order']:
                return 'jitter', dict(json_float_jitter=acc['n'], max_abs=acc['mx'], json_key_order_only=acc['key_order'])
            return 'strict', dict(how='values')
        if ext == '.npz':
            import numpy as np
            A, B = np.load(po, allow_pickle=False), np.load(pn, allow_pickle=False)
            if sorted(A.files) != sorted(B.files):
                return 'mismatch', dict(why='npz の配列名が違う')
            jit = {}
            for k in A.files:
                a, b = A[k], B[k]
                if a.shape != b.shape or a.dtype != b.dtype:
                    return 'mismatch', dict(why='npz の shape か dtype が違う', key=k)
                if a.dtype.kind == 'f':
                    ne, nb, mx = tol.float_ok(a.ravel(), b.ravel())
                    if nb.any():
                        return 'mismatch', dict(why='npz の float の差が揺れの線を超える', key=k, max_abs=mx)
                    if ne.any():
                        jit[k] = dict(n=int(ne.sum()), max_abs=mx)
                elif not np.array_equal(a, b):
                    return 'mismatch', dict(why='npz の配列が違う', key=k)
            return ('jitter', dict(jitter=jit)) if jit else ('strict', dict(how='values'))
    except Exception as e:
        return 'mismatch', dict(why=f'読めない {e!r}'[:300])
    return 'mismatch', dict(why='byte が違う (この拡張子は解読しない)')


def compare(label, ref, new, a, tol):
    wr, wn = working(ref), working(new)
    for p in (wr, wn):
        if not os.path.isdir(p):
            return dict(label=label, error=f'dir が無い {p}')
    fr, fn = list_files(wr, a.pat, a.exclude), list_files(wn, a.pat, a.exclude)
    res = dict(label=label, ref=wr, new=wn, files={})
    for f in sorted(set(fr) | set(fn)):
        if f not in fr or f not in fn:
            if any(fnmatch.fnmatch(f, x) for x in a.allow_missing):
                res['files'][f] = dict(kind='skipped', why='片方に無い (--allow-missing)')
                continue
            res['files'][f] = dict(kind='mismatch', why='参照に無い' if f not in fr else '新に無い')
            continue
        k, d = cmp_file(os.path.join(wr, f), os.path.join(wn, f), tol, a.ignore_cols)
        res['files'][f] = dict(kind=k, **d)
    kinds = [v['kind'] for v in res['files'].values()]
    res['n'] = {k: kinds.count(k) for k in ('strict', 'jitter', 'mismatch', 'skipped')}
    res['verdict'] = ('empty' if not [k for k in kinds if k != 'skipped'] else
                      'mismatch' if 'mismatch' in kinds else 'jitter' if 'jitter' in kinds else 'strict')
    return res


def selftest():
    import numpy as np
    import pandas as pd
    tol = Tol(4e-15, 1e-9, 0)
    A = pd.DataFrame(dict(molecule_id=['m1', 'm1', 'm2'], lib=np.array([3e-15, 1e-16, 0.5], np.float32), lib_rank=np.array([1, 2, 1], np.int32),
                          s=[0.1, 0.2, 0.3], smiles=['C', 'CC', 'CCC']))
    k, _ = cmp_frame(A, A.copy(), tol, None); assert k == 'strict', k
    B = A.copy(); B.loc[0, 'lib'] = np.float32(1.5e-15); B.loc[0, 'lib_rank'] = 2; B.loc[1, 'lib_rank'] = 1
    k, d = cmp_frame(A, B, tol, None); assert k == 'jitter', (k, d)
    C = A.copy(); C.loc[2, 'lib_rank'] = 2
    k, d = cmp_frame(A, C, tol, None); assert k == 'mismatch' and 'lib_rank' in d['bad'], (k, d)
    D = A.copy(); D.loc[2, 'lib'] = np.float32(0.5000001)
    k, d = cmp_frame(A, D, tol, None); assert k == 'mismatch', (k, d)
    k, d = cmp_frame(A, D, Tol(4e-15, 1e-9, 4), None); assert k == 'jitter', (k, d)   # float32 の 1 ULP は --ulp で許す
    E = A.copy(); E['s'] = E['s'] + 1
    k, d = cmp_frame(A, E, tol, r'^s$'); assert k == 'strict' and d['ignored_cols'] == ['s'], (k, d)
    F = A.copy(); F.loc[0, 'smiles'] = 'N'
    k, d = cmp_frame(A, F, tol, None); assert k == 'mismatch', (k, d)
    ok, acc, _ = cmp_json({'on': {'m1': ['C', 'CC']}, 'x': 1.0}, {'on': {'m1': ['C', 'CC']}, 'x': 1.0 + 2e-16}, tol); assert ok and acc['n'] == 1
    ok, _, p = cmp_json({'on': {'m1': ['C', 'CC']}}, {'on': {'m1': ['CC', 'C']}}, tol); assert not ok and p.startswith('$.on.m1'), p
    G = A.copy(); G['lib_r'] = np.array([2.13e-14, 1e-16, 0.9], np.float32); H = G.copy(); H.loc[0, 'lib_r'] = np.float32(2.69e-14)
    k, d = cmp_frame(G, H, tol, None); assert k == 'jitter', (k, d)   # 両方 0 付近の差 (PROP-129 rest_0 の lib_r)
    H.loc[2, 'lib_r'] = np.float32(0.9000001); k, d = cmp_frame(G, H, tol, None); assert k == 'mismatch', (k, d)
    ok, acc, _ = cmp_json({'a': 1, 'b': [1, 2]}, {'b': [1, 2], 'a': 1}, tol); assert ok and acc['key_order'] == 1   # key の順だけ
    ok, _, _ = cmp_json({'a': 1}, {'a': 1, 'b': 2}, tol); assert not ok   # key の集合が違う
    print('[smoke_answer_match] selftest ok (strict・jitter・不一致の 3 つ、--ulp・--ignore-cols・json の順・0 付近・key の順)')
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', nargs=3, action='append', default=[], metavar=('NAME', 'REF', 'NEW'))
    ap.add_argument('--pat', action='append', default=None)
    ap.add_argument('--exclude', action='append', default=None)
    ap.add_argument('--no-default-pat', action='store_true', help='既定の答えの file (ANS_DEFAULT) を使わず --pat だけを比べる')
    ap.add_argument('--allow-missing', action='append', default=[])
    ap.add_argument('--ignore-cols', default=None)
    ap.add_argument('--abs', type=float, default=4e-15)
    ap.add_argument('--near0', type=float, default=1e-9)
    ap.add_argument('--ulp', type=int, default=0)
    ap.add_argument('--require', choices=['jitter', 'strict'], default='jitter')
    ap.add_argument('--out', default=None)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    assert a.pair, '--pair <名前> <参照> <新> が要る'
    a.pat = ([] if a.no_default_pat else ANS_DEFAULT) + (a.pat or [])
    assert a.pat, '比べる file の型が 0 個 (--no-default-pat なら --pat を付ける)'
    a.exclude = EXCLUDE_DEFAULT + (a.exclude or [])
    tol = Tol(a.abs, a.near0, a.ulp)
    pairs = [compare(n, r, w, a, tol) for n, r, w in a.pair]
    err = [p for p in pairs if 'error' in p or p['verdict'] == 'empty']
    allv = [p.get('verdict', 'error') for p in pairs]
    verdict = ('error' if err else 'mismatch' if 'mismatch' in allv else 'jitter' if 'jitter' in allv else 'strict')
    passed = verdict == 'strict' or (verdict == 'jitter' and a.require == 'jitter')
    out = dict(rule=RULE, params=dict(abs=a.abs, near0=a.near0, ulp=a.ulp, ignore_cols=a.ignore_cols, require=a.require,
                                      pat=a.pat, exclude=a.exclude, allow_missing=a.allow_missing),
               verdict=verdict, pass_=passed, pairs={p['label']: p for p in pairs})
    for p in pairs:
        if 'error' in p:
            print(f"[answer_match] {p['label']}: 🔴 {p['error']}")
            continue
        bad = [f for f, v in p['files'].items() if v['kind'] == 'mismatch']
        jit = [f for f, v in p['files'].items() if v['kind'] == 'jitter']
        print(f"[answer_match] {p['label']}: {p['verdict']} (strict {p['n']['strict']}・揺れで一致 {p['n']['jitter']}・不一致 {p['n']['mismatch']})"
              + (f" 揺れ {jit[:5]}" if jit else '') + (f" 🔴 不一致 {[(f, p['files'][f].get('why')) for f in bad[:5]]}" if bad else ''))
    print(f'[answer_match] 判定 {verdict} → {"通過" if passed else "不通過"} (require {a.require})')
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False, default=str)
    return 2 if verdict == 'error' else (0 if passed else 1)


if __name__ == '__main__':
    sys.exit(main())
