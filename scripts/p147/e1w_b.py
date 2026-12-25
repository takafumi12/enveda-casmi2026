"""PROP-147 段 2 (§2.4): C の学習の行 (H・hx) の ranker の点を B の割りの OOF の ranker_m_b{k} で作り直す (.venv、CPU)。

  --stage wh   : 窓の点 e1_raw (scripts/p136/e1_up1_m.py の stage_wh の型)。窓 = H は p136/hfeat_m/h_up1_e1w (lane h・h_c1)、
                 hx は p147/hfeat_m/hx_up1_e1w。δ の行 = H は p134/feat/{h,h_c1}、hx は p147/feat_r/hx。割り k = 分子の正解の key の
                 b_split の割り (H は p096 の正解、hx は p133 の panel の正解。分子に key が 2 つ以上なら同じ割りを assert)。
                 割りの無い分子 (C の学習に使わない H の分子) は点なし (欠け)。→ data/processed/p147/e1w_b/{h,h_c1,hx}_w.parquet (列に bfold)
                 W1 = 同じ経路で H を ranker_m_f{k} (H の crc32 の割り、e1_up1_m.h_fold) に、EV1 を ranker_m に当てて保存の
                 p136/e1_up1_m/{h,h_c1,ev1}_w.parquet と全行 |差| <= 1e-9 (欠けの位置・順位も一致)
                 W5 = EV1 の窓に ranker_m_b0〜b4 と ranker_m を当て、正解の行の SMD (b_k − 全部、全部の SD で) と分子の中の Spearman の中央
                 → experiments/evidence/p147-s2/e1w_b.json
  --stage eall : B2a の e1_all (rule.json の addenda p147-rule-b2a)。注入の特徴 (hfeat_m/<set>_up1_inj の M) の ok の行に ranker を当てる。
                 学習の lane (h・h_c1・hx) は ranker_m_b{k}、予測の lane (ev1・守りの組 6 つ) は ranker_m。列 stka = 分子の中の z
                 → data/processed/p147/e1all/<lane>.parquet (δ_R の表と同じ行の順)、退化の線 → experiments/evidence/p147-s2/e1all.json
usage: PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/e1w_b.py --stage wh|eall
"""
import argparse, glob, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import e1_up1_m as M1  # noqa: E402  (scripts・scripts/p134・src を sys.path に足す)

PR = M1.PR
OUT = os.path.join(PR, 'p147/e1w_b')
OUTA = os.path.join(PR, 'p147/e1all')
EV = os.path.join(ROOT, 'experiments/evidence/p147-s2')
RKB = os.path.join(PR, 'p147/ranker_b/ranker_m_b{}.pkl')
SPLIT = os.path.join(PR, 'p147/fit_b/b_split.parquet')
HF136 = os.path.join(PR, 'p136/hfeat_m')
HF147 = os.path.join(PR, 'p147/hfeat_m')
FEAT_R136 = os.path.join(PR, 'p136/feat_r')
FEAT_HX = os.path.join(PR, 'p147/feat_r/hx.parquet')
GLANES = list(M1.GLANES)
T0 = time.time()


def log(*a):
    print(f'[p147 e1w_b {time.time()-T0:.0f}s]', *a, flush=True)


def sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def recs_at(hf, d, lane=None):
    hf0 = M1.HF
    M1.HF = hf
    try:
        return M1.recs(d, lane=lane)
    finally:
        M1.HF = hf0


def bfold():
    """分子 → B の割り (H と hx の学習の分子)"""
    b = pd.read_parquet(SPLIT)
    fk = dict(zip(b.key, b.fold.astype(int)))
    out = {}
    for p in (os.path.join(PR, 'p096/panels/h/truth.parquet'), os.path.join(PR, 'p133/hx/panel/truth.parquet')):
        t = pd.read_parquet(p, columns=['molecule_id', 'key'])
        t['molecule_id'] = t.molecule_id.astype(str)
        t['f'] = t.key.map(fk)
        g = t.dropna(subset=['f']).groupby('molecule_id').f.agg(['nunique', 'first'])
        assert (g['nunique'] == 1).all(), ('分子の正解の key が 2 つの割りに居る', int((g['nunique'] > 1).sum()))
        for m, f in g['first'].items():
            assert out.get(m, f) == f, m
            out[m] = int(f)
    return out


def rk_b():
    rks = {k: M1.ranker(RKB.format(k)) for k in range(5)}
    for k in range(5):
        j = json.load(open(RKB.format(k).replace('.pkl', '.json')))
        assert j['p147_b']['fold'] == k, (k, j.get('p147_b'))
    return rks


def hx_feat():
    T = pd.read_parquet(FEAT_HX, columns=['molecule_id', 'key', 'mkey', 'y'])
    T['molecule_id'] = T.molecule_id.astype(str)
    return T


def cmp(a, b):
    """保存の窓 a と作り直し b の全行の比べ"""
    assert len(a) == len(b) and (a.molecule_id.astype(str).values == b.molecule_id.astype(str).values).all() and (a.key.values == b.key.values).all()
    r = {}
    for c in ('e1_raw', 'e1_rank', 'e1_gap'):
        x, y = a[c].values.astype(float), b[c].values.astype(float)
        na = np.isnan(x) == np.isnan(y)
        d = np.abs(x - y)[~np.isnan(x) & ~np.isnan(y)]
        r[c] = dict(nan_same=bool(na.all()), maxabs=float(d.max()) if len(d) else 0.0)
    r['pass'] = bool(all(v['nan_same'] for v in r.values()) and r['e1_raw']['maxabs'] <= 1e-9 and r['e1_gap']['maxabs'] <= 1e-9
                     and r['e1_rank']['maxabs'] == 0)
    return r


def stage_wh():
    import e1_up1 as E
    import p111_score as SC
    pop = SC.pop_v1()
    os.makedirs(OUT, exist_ok=True); os.makedirs(EV, exist_ok=True)
    fold = bfold()
    rks = rk_b()
    res = dict(prop='PROP-147', id='p147-s2 e1w_b', rankers={k: dict(path=os.path.relpath(RKB.format(k), PR), sha=sha(RKB.format(k))) for k in range(5)},
               rule='H・hx の窓の行の e1_raw = 正解の key の B の割り k の ranker_m_b{k} (割り k の構造と塊・Tc >= 0.85 で当たる模擬の群を外して学んだ)',
               sets={}, W1={}, W5={})
    # ---- W1 (identity): 同じ経路で保存の窓を作り直す
    W1W = os.path.join(M1.OUT)
    hf = M1.h_fold()
    rkf = {k: M1.ranker(M1.OOF.format(k)) for k in range(5)}
    for l in ('h', 'h_c1'):
        T = E.feat(l, False)
        R, cols, _ = recs_at(HF136, 'h_up1_e1w', lane=l)
        O, _ = E.window_w(T, R, cols, lambda m, M: M1.predict(M, cols, rkf[hf[m]]), pop)
        res['W1'][l] = cmp(pd.read_parquet(os.path.join(W1W, f'{l}_w.parquet')), O)
        log('W1', l, res['W1'][l])
    rkm = M1.ranker(M1.RK_M)
    Tev = E.feat('ev1', False)
    Rev, cev, _ = recs_at(HF136, 'ev1_up1_e1w')
    Oev, _ = E.window_w(Tev, Rev, cev, lambda m, M: M1.predict(M, cev, rkm), pop)
    res['W1']['ev1'] = cmp(pd.read_parquet(os.path.join(W1W, 'ev1_w.parquet')), Oev)
    log('W1', 'ev1', res['W1']['ev1'])
    res['W1_pass'] = bool(all(v['pass'] for v in res['W1'].values()))
    assert res['W1_pass'], ('W1 が通らない (器の差を説明するまで進まない)', res['W1'])
    # ---- 本体: H・hx の窓を B の割りの ranker で
    jobs = [('h', E.feat('h', False), HF136, 'h_up1_e1w', 'h'), ('h_c1', E.feat('h_c1', False), HF136, 'h_up1_e1w', 'h_c1'),
            ('hx', hx_feat(), HF147, 'hx_up1_e1w', None)]
    for l, T, hfd, d, ln in jobs:
        out = os.path.join(OUT, f'{l}_w.parquet')
        assert not os.path.exists(out), f'{out} が既にある'
        R, cols, metas = recs_at(hfd, d, lane=ln)
        O, ws = E.window_w(T, R, cols, lambda m, M: M1.predict(M, cols, rks[fold[m]]) if m in fold else None, pop)
        O['bfold'] = O.molecule_id.map(fold).fillna(-1).astype(int).values
        has = O.groupby('molecule_id').e1_raw.apply(lambda s: s.notna().any())
        nf = O.drop_duplicates('molecule_id').set_index('molecule_id').bfold
        assert not has[nf.reindex(has.index) < 0].any(), (l, '割りの無い分子に点がある')
        res['sets'][l] = dict(rows=int(len(O)), mols=int(O.molecule_id.nunique()), mols_with_fold=int((nf >= 0).sum()),
                              mols_with_win=int(has.sum()), frac_rows_e1=float(O.e1_raw.notna().mean()), win=ws,
                              by_fold={int(k): int(v) for k, v in nf[nf >= 0].value_counts().sort_index().items()})
        O.to_parquet(out, index=False)
        res['sets'][l]['sha'] = sha(out)
        log('wh', l, res['sets'][l])
    # ---- W5: EV1 の窓に ranker_m_b0〜b4 と ranker_m
    LY = pickle.load(open(os.path.join(PR, 'p136/fit_xr/R/p133/lanes_ymk.pkl'), 'rb'))['ev1']
    assert len(LY) == len(Tev)
    y = np.asarray(LY, bool)
    a = Oev.e1_raw.values.astype(float)
    mid = Oev.molecule_id.astype(str).values
    for k in range(5):
        Ok, _ = E.window_w(Tev, Rev, cev, lambda m, M: M1.predict(M, cev, rks[k]), pop)
        b = Ok.e1_raw.values.astype(float)
        both = ~np.isnan(a) & ~np.isnan(b)
        yt = both & y
        smd = float((b[yt].mean() - a[yt].mean()) / a[yt].std())
        D = pd.DataFrame(dict(m=mid[both], a=a[both], b=b[both]))
        rho = D.groupby('m').apply(lambda g: g.a.rank().corr(g.b.rank()) if len(g) >= 3 else np.nan).dropna()
        t1 = lambda v: pd.DataFrame(dict(m=mid, k=Oev.key.values, s=v)).dropna().sort_values(['m', 's'], ascending=[True, False]).groupby('m').k.first()
        ta, tb = t1(a), t1(b)
        res['W5'][f'b{k}'] = dict(n_truth_rows=int(yt.sum()), truth_mean_full=round(float(a[yt].mean()), 4), truth_mean_bk=round(float(b[yt].mean()), 4),
                                  smd_truth=round(smd, 4), spearman_within_mol_median=round(float(rho.median()), 4), n_mol=int(len(rho)),
                                  present_agree=round(float((np.isnan(a) == np.isnan(b)).mean()), 4),
                                  top1_same=round(float((ta == tb.reindex(ta.index)).mean()), 4))
        log('W5', k, res['W5'][f'b{k}'])
    res['W5_line'] = '|SMD| >= 0.2 なら §6 の論点 (止めない)'
    res['W5_hit'] = bool(any(abs(v['smd_truth']) >= 0.2 for v in res['W5'].values()))
    json.dump(res, open(os.path.join(EV, 'e1w_b.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('DONE wh', 'W1', res['W1_pass'], 'W5 hit', res['W5_hit'])


# ---------------------------------------------------------------- e1_all (B2a)
def inj_recs(hf, d, lane=None):
    fs = sorted(glob.glob(os.path.join(hf, d, 'c*of*.pkl')))
    assert fs, (d, '注入の出力が無い')
    n = int(os.path.basename(fs[0]).split('of')[1].split('.')[0])
    assert len(fs) == n, (d, 'chunk が揃っていない')
    out, cols = {}, None
    for f in fs:
        z = pickle.load(open(f, 'rb'))
        m = z['meta']
        assert m['mode'] == 'set' and m['cnt']['analog_leak'] == 0, (f, m['mode'])
        cols = cols or m['cols']
        assert m['cols'] == cols
        for q, r in z['rec'].items():
            if lane is not None:
                ln, q = q.split(':', 1)
                if ln != lane:
                    continue
            out[q] = (np.asarray(r['ok'], bool), list(r['key']), r['M'])
    return out, cols


def e1all_lane(T, R, cols, rk_of):
    """T (δ の表の行、molecule_id・key・e1_ok) に e1_all と stka を付ける"""
    v = np.full(len(T), np.nan)
    keyne, miss = 0, 0
    for m, ii in T.groupby('molecule_id', sort=False).indices.items():
        rk = rk_of(m)
        if m not in R or rk is None:
            miss += int(m not in R); continue
        ok, ks, M = R[m]
        assert len(ok) == len(ii) and int(ok.sum()) == len(ks) == M.shape[0], (m, len(ok), len(ii), len(ks), M.shape)
        jj = ii[ok]
        keyne += int((T.key.values[jj] != np.asarray(ks)).sum())
        if len(jj):
            v[jj] = M1.predict(M, cols, rk)
    O = T[['molecule_id', 'key']].copy()
    O['e1_all'] = v
    g = O.groupby('molecule_id').e1_all
    mu, sd = g.transform('mean'), g.transform(lambda s: s.std(ddof=0))
    O['stka'] = np.where(np.isnan(v), np.nan, np.where(sd.values > 1e-12, (v - mu.values) / np.where(sd.values > 1e-12, sd.values, 1.0), 0.0))
    return O, dict(keyne=keyne, no_rec_mols=miss)


def degen(O, ok, mols=None):
    D = O.assign(ok=np.asarray(ok, bool))
    if mols is not None:
        D = D[D.molecule_id.isin(mols)]
    Dk = D[D.ok & D.e1_all.notna()]
    dup = Dk.duplicated(['molecule_id', 'e1_all'], keep=False)
    n = Dk.groupby('molecule_id').size()
    sd = Dk.groupby('molecule_id').e1_all.std(ddof=0)
    m2 = n[n >= 2].index
    return dict(rows=int(len(D)), ok_rows=int(D.ok.sum()), e1all_rows=int(D.e1_all.notna().sum()),
                structural_mismatch=int((D.ok.values != D.e1_all.notna().values).sum()),
                nonfinite=int((~np.isfinite(Dk.e1_all.values)).sum()),
                tie_share=round(float(dup.mean()), 4) if len(Dk) else None,
                sd0_share=round(float((sd.reindex(m2) < 1e-12).mean()), 4) if len(m2) else None, mols_ge2=int(len(m2)))


def stage_eall():
    os.makedirs(OUTA, exist_ok=True); os.makedirs(EV, exist_ok=True)
    fold = bfold(); rks = rk_b(); rkm = M1.ranker(M1.RK_M)
    res = dict(prop='PROP-147', id='p147-s2 e1all', rule='experiments/evidence/p147-rule/rule.json の addenda p147-rule-b2a', lanes={})
    TT = pd.read_parquet(os.path.join(PR, 'p147/fit_b/hx_rows.parquet'), columns=['molecule_id'])
    use_hx = set(TT.molecule_id.astype(str))
    TH = pd.read_parquet(os.path.join(PR, 'p136/fit_xr/R/p133/train.parquet'), columns=['molecule_id', 'kind'])
    use_h = set(TH.molecule_id[TH.kind == 'H'].astype(str))
    jobs = [('h', os.path.join(FEAT_R136, 'h.parquet'), HF136, 'h_up1_inj', 'h', 'b'),
            ('h_c1', os.path.join(FEAT_R136, 'h_c1.parquet'), HF136, 'h_up1_inj', 'h_c1', 'b'),
            ('hx', FEAT_HX, HF147, 'hx_up1_inj', None, 'b')] + \
           [(l, os.path.join(FEAT_R136, f'{l}.parquet'), HF136, f'{l}_up1_inj', None, 'm') for l in GLANES]
    train_parts = []
    for l, tp, hfd, d, ln, kind in jobs:
        out = os.path.join(OUTA, f'{l}.parquet')
        assert not os.path.exists(out), f'{out} が既にある'
        T = pd.read_parquet(tp, columns=['molecule_id', 'key', 'e1_ok'])
        T['molecule_id'] = T.molecule_id.astype(str)
        R, cols = inj_recs(hfd, d, lane=ln)
        assert all(c in cols for c in rkm[0]), (l, 'ranker の列が注入の特徴に無い')
        if kind == 'b':
            O, info = e1all_lane(T, R, cols, lambda m: rks[fold[m]] if m in fold else None)
            use = (use_h if l != 'hx' else use_hx)
            miss = [m for m in use if m in set(T.molecule_id) and m not in fold]
            assert not miss, (l, '学習の分子に割りが無い', len(miss))
            okm = T.e1_ok.values & T.molecule_id.isin(fold).values
            dg = degen(O, okm, mols=use)
            train_parts.append((O, okm, use))
        else:
            O, info = e1all_lane(T, R, cols, lambda m: rkm)
            dg = degen(O, T.e1_ok.values)
        assert dg['structural_mismatch'] == 0 or kind == 'b', (l, 'e1_all の欠けが e1_ok と違う', dg)
        if kind == 'b':
            assert dg['structural_mismatch'] == 0, (l, '学習の分子で e1_all の欠けが e1_ok と違う', dg)
        assert dg['nonfinite'] == 0, (l, dg)
        O.to_parquet(out, index=False)
        res['lanes'][l] = dict(ranker='ranker_m_b{k}' if kind == 'b' else 'ranker_m', **info, **dg, sha=sha(out))
        log('eall', l, res['lanes'][l])
    # 退化の線 (学習の行 = H と hx の使う分子、EV1)
    Dtr = pd.concat([O[O.molecule_id.isin(u)].assign(ok=ok[O.molecule_id.isin(u).values]) for O, ok, u in train_parts], ignore_index=True)
    res['degen_train'] = degen(Dtr, Dtr.ok.values)
    res['degen_ev1'] = {k: res['lanes']['ev1'][k] for k in ('tie_share', 'sd0_share', 'mols_ge2')}
    lines = dict(tie=0.30, sd0=0.05)
    bad = [f'{w}:{k}' for w, dg in (('train', res['degen_train']), ('ev1', res['degen_ev1']))
           for k, line in (('tie_share', lines['tie']), ('sd0_share', lines['sd0'])) if dg[k] is None or dg[k] > line]
    res['lines'] = lines
    res['defined'] = not bad
    res['over_line'] = bad
    # 記述: 窓の行の e1_all と e1_raw の分子の中の Spearman (EV1)
    W = pd.read_parquet(os.path.join(M1.OUT, 'ev1_w.parquet'))
    A = pd.read_parquet(os.path.join(OUTA, 'ev1.parquet'))
    assert len(W) == len(A) and (W.key.values == A.key.values).all()
    D = pd.DataFrame(dict(m=A.molecule_id.values, a=A.e1_all.values, r=W.e1_raw.values)).dropna()
    rho = D.groupby('m').apply(lambda g: g.a.rank().corr(g.r.rank()) if len(g) >= 3 else np.nan).dropna()
    res['side_spearman_e1all_e1raw_ev1'] = dict(median=round(float(rho.median()), 4), q10_90=[round(float(x), 4) for x in rho.quantile([.1, .9])], n_mol=int(len(rho)))
    json.dump(res, open(os.path.join(EV, 'e1all.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('DONE eall', 'defined', res['defined'], bad)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['wh', 'eall'])
    a = ap.parse_args()
    dict(wh=stage_wh, eall=stage_eall)[a.stage]()
