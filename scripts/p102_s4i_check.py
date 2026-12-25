"""PROP-102 段 4 の I6 の切り分け (`submission-p102-s4-i6-rule`): 写しの identity (H1・H2・H3) と分位点 (.venv_fwd、capture の unpickle に numba が要る)。

H1 (必須): 写しの腕 sub の cell 10 の BASE = smoke の capture (psmoke_s4/<panel>) — 全分子で keys 60 本一致・点の差 ≤ 1e-6
H2: 写しの腕 revQDF の BASE = lists/own3d_nodv/<panel>.json — 厳密 = 全分子で keys 一致。厳密でなければ、違う分子の全部で
    位置ごとの点の差 ≤ 1e-4 なら数値の差 (通過、記述)、それ以外は配線のずれ
H3: 腕 revQD の fragnet 14 列 = rows_fn/full/eval/own/<panel> の同じ候補の列 (|差| ≤ 1e-4 の候補が 99.9% 以上)
    (記述) 腕 revQDF の fragnet 14 列・D7 = rows_fn/jh_own3d_fix/eval/<panel> (列の水準の H2)
分位点 (記述): 腕 sub と revQDF の z (Q の single の logits)・engine の fz・D7・fragnet 14 列の 5・50・95%。
    目印 = |q50 の差| > 0.25 × (測る版の q95 − q5)、または (q95 − q5) の比が [0.5, 2] の外
出力: experiments/evidence/p102-s4-i6/check.json
usage: CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p102_s4i_check.py
"""
import glob, json, os, pickle, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
P102 = os.path.join(MAIN, 'processed/p102')
RUN = os.path.join(P102, 's4i/run')
SMK = os.path.join(P102, 'psmoke_s4')
EV = os.path.join(ROOT, 'experiments/evidence/p102-s4-i6')
PANELS = ('mb116', 'e180_400')
V4 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
sys.path[:0] = [V4, os.path.join(V4, 'fe_v4')]


def base_of(work):
    R = json.load(open(os.path.join(work, 'run.json')))
    assert R['ok'], f'{work}: 落ちた {R.get("error", "")[:200]}'
    c = [c for c in R['cells'] if c.get('capture')]
    assert len(c) == 1, work
    return pickle.load(open(c[0]['capture'], 'rb'))['names']['BASE']


def feats_of(arm, panel):
    return pickle.load(open(os.path.join(RUN, arm, panel, 'kroot/kaggle/working/p102_s4i_feats.pkl'), 'rb'))


def h1(panel):
    A, B = base_of(os.path.join(RUN, 'sub', panel)), base_of(os.path.join(SMK, panel))
    assert set(A) == set(B)
    mis = [m for m in A if list(A[m][1]) != list(B[m][1]) or list(A[m][0]) != list(B[m][0])]
    sd = max((float(np.max(np.abs(np.asarray(A[m][3]) - np.asarray(B[m][3])))) for m in A if len(A[m][3]) and len(A[m][3]) == len(B[m][3])), default=0.0)
    return dict(n=len(A), keys_mismatch=len(mis), score_maxdiff=sd, ok=bool(not mis and sd <= 1e-6), ex=mis[:5])


def h2(panel):
    A = base_of(os.path.join(RUN, 'revQDF', panel))
    L = json.load(open(os.path.join(P102, 'lists', 'own3d_nodv', f'{panel}.json')))
    assert set(map(str, A)) == set(L)
    mis, num, sd = [], [], 0.0
    for m in A:
        l = L[str(m)]
        a_s, l_s = np.asarray(A[m][3], np.float64), np.asarray(l['scs'], np.float64)
        if len(a_s) == len(l_s) and len(a_s):
            d = float(np.max(np.abs(a_s - l_s))); sd = max(sd, d)
        else:
            d = np.inf
        if list(A[m][1]) != list(l['keys']):
            mis.append(str(m))
            if d <= 1e-4:
                num.append(str(m))
    strict = not mis
    return dict(n=len(A), keys_mismatch=len(mis), numeric_only=len(num), score_maxdiff=sd, strict=strict,
                ok=bool(strict or len(num) == len(mis)), ex=mis[:5])


def _rows(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, '*.pkl'))):
        x = pickle.load(open(f, 'rb'))
        cols = x['meta']['cols']
        for k, r in x['rec'].items():
            out[str(k[0] if isinstance(k, tuple) else k)] = (r, cols)
    assert out, d
    return out


def col_cmp(arm, panel, d, want):
    """写しの腕の列 (want = 'fragnet' か 'fragnet+D7') と手元の行の同じ候補の列"""
    Fs = feats_of(arm, panel)['mol']
    R = _rows(d)
    n = close = nmol = miss_mol = 0
    pid_mis = 0
    md = 0.0
    per_col = {}
    for m, x in Fs.items():
        if m not in R:
            miss_mol += 1
            continue
        r, cols = R[m]
        cs = [c for c in x['cols'] if c.startswith('fragnet__') or want == 'fragnet+D7']
        ia = [x['cols'].index(c) for c in cs]
        ib = [cols.index(c) for c in cs]
        pa, pb = np.asarray(x['pid']), np.asarray(r['pid'])
        if len(pa) == len(pb) and (pa == pb).all() and list(x['key']) == list(r['key']):
            a, b = x['F'][:, ia], r['M'][:, ib]
        else:
            pid_mis += 1
            kb = {(int(p), k): i for i, (p, k) in enumerate(zip(pb, r['key']))}
            pr = [(i, kb[(int(p), k)]) for i, (p, k) in enumerate(zip(pa, x['key'])) if (int(p), k) in kb]
            if not pr:
                continue
            a, b = x['F'][[i for i, _ in pr]][:, ia], r['M'][[j for _, j in pr]][:, ib]
        df = np.abs(a.astype(np.float64) - b.astype(np.float64))
        n += len(df); close += int((df.max(1) <= 1e-4).sum()); md = max(md, float(df.max())); nmol += 1
        for j, c in enumerate(cs):
            per_col.setdefault(c, []).append(float(df[:, j].max()))
    return dict(n_mol=nmol, missing_mol=miss_mol, cand_set_differs_mol=pid_mis, n_cand=n, close=close,
                frac_close=round(close / max(n, 1), 6), maxdiff=md, per_col_maxdiff={c: max(v) for c, v in per_col.items()})


def qs(v):
    v = np.asarray(v, np.float64); v = v[np.isfinite(v)]
    return [float(x) for x in np.quantile(v, [0.05, 0.5, 0.95])] if len(v) else [None] * 3


def quantiles():
    out = {}
    for panel in PANELS + ('all',):
        ps = PANELS if panel == 'all' else (panel,)
        o = {}
        for arm in ('sub', 'revQDF'):
            vals = {}
            for p in ps:
                F = feats_of(arm, p)
                for x in F['z'].values():
                    for s, z in x.items():
                        vals.setdefault('z_Q_logit', []).append(np.asarray(z, np.float32).ravel())
                for x in F['mol'].values():
                    vals.setdefault('engine_fz', []).append(x['fz'])
                    for j, c in enumerate(x['cols']):
                        vals.setdefault(c, []).append(x['F'][:, j])
            o[arm] = {c: qs(np.concatenate(v)) for c, v in vals.items()}
        flags = {}
        for c, (a5, a50, a95) in o['revQDF'].items():
            b5, b50, b95 = o['sub'].get(c, [None] * 3)
            if a5 is None or b5 is None:
                continue
            w_m, w_s = a95 - a5, b95 - b5
            f1 = abs(b50 - a50) > 0.25 * w_m if w_m > 0 else abs(b50 - a50) > 0
            r = (w_s / w_m) if w_m > 0 else (np.inf if w_s > 0 else 1.0)
            f2 = not (0.5 <= r <= 2.0)
            if f1 or f2:
                flags[c] = dict(meas=[a5, a50, a95], full=[b5, b50, b95], d50_over_width=round((b50 - a50) / w_m, 3) if w_m > 0 else None,
                                width_ratio=round(float(r), 3))
        o['flags'] = flags
        out[panel] = o
    return out


def main():
    out = dict(rule='submission-p102-s4-i6-rule', H1={}, H2={}, H3={}, H2_cols={})
    for p in PANELS:
        out['H1'][p] = h1(p)
        out['H2'][p] = h2(p)
        out['H3'][p] = col_cmp('revQD', p, os.path.join(P102, 'rows_fn/full/eval/own', p), 'fragnet')
        out['H3'][p]['ok'] = bool(out['H3'][p]['frac_close'] >= 0.999)
        out['H2_cols'][p] = col_cmp('revQDF', p, os.path.join(P102, 'rows_fn/jh_own3d_fix/eval', p), 'fragnet+D7')
        print('[p102 s4i check]', p, 'H1', out['H1'][p], '| H2', out['H2'][p], flush=True)
        print('[p102 s4i check]', p, 'H3', {k: v for k, v in out['H3'][p].items() if k != 'per_col_maxdiff'},
              '| H2_cols', {k: v for k, v in out['H2_cols'][p].items() if k != 'per_col_maxdiff'}, flush=True)
    out['quantiles'] = quantiles()
    for p, o in out['quantiles'].items():
        print('[p102 s4i check] 分位点の目印', p, json.dumps(o['flags'], ensure_ascii=False)[:1500], flush=True)
    out['ok'] = dict(H1=all(v['ok'] for v in out['H1'].values()), H2=all(v['ok'] for v in out['H2'].values()),
                     H2_strict=all(v['strict'] for v in out['H2'].values()), H3=all(v['ok'] for v in out['H3'].values()))
    print('[p102 s4i check] ok', out['ok'], flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'check.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
