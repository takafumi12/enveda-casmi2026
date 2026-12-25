"""PROP-092 起案の数え上げ (p092-prep) ②: engine 1 の ranker_v4b が fe_D (DreaMS の fine-tune) に依存する 7 特徴をどれだけ使っているかを、
engine 1 単独の list で測る (起案の材料。全段の再生・LB の予測はしない)。

stage engine (GPU、.venv_fwd = 主 rdkit 2025.3.6): 本線 casmi26-p086-src の engine 1 のセル (cell 3 設定・6 SMOKE 切り替え・14 コード・15 engine と ranker・
  17 base list) を exec (主 rdkit の pip と spec cache の作成だけ飛ばす = PROP-083 の p083_e1gen と同じ)。cell 17 に記録の行だけ足し、
  分子ごとに候補の特徴 (ranker の 160 列 + A・B の model_views 6 列)・key・smiles・pid・本線の点を保存する。
  さらに FP の bank ごとの推論時間 (A・B・D) を測る (hidden の時間の見込み用)。
stage arms (CPU、.venv = rdkit 2026.3.3): 保存した特徴で腕ごとに ranker を当て直し、cell 17 と同じ並べ方 (key の重複除去 → 60 本 → 知名度 μ 0.15) で list を作る。
  腕 (fe_D に依存する 7 特徴 D7 の扱い):
    base = 本線そのまま (identity: 点・60 本が engine の記録と一致すること)
    nan  = D7 を NaN (LightGBM 任せ)
    zero = D7 を 0
    med  = D7 を特徴ごとの定数 (この probe の全候補の中央値。正解は見ない)
    ab   = fe_D を読まない engine 1 がそのまま出す値 (model_views は bank 2 本で fzABD_* = A・B の平均、rank_spread/worst = A・B の 2 本) +
           fzD_* 3 本を A・B の平均の同じ量で埋める
  主の腕の選び方 (結果を見る前にここで固定、2026-10-20): 正解を使わない「本線との近さ」= engine 1 の list の 1 位が base と同じ分子の割合 (全 probe 分子) が
  最大の腕。差が 1 pt 未満なら単純な方 (nan → zero → med → ab の順) を採る。MB116 の engine 1 単独の MRR は記述として並べるだけ。
出力: data/processed/p092/probe/<panel>/c<k>of<n>.pkl・probe_per_molecule.parquet (git 外)・experiments/evidence/p092-prep/probe.json
追加 (候補 c1021-I、2026-10-21、info): 腕 abq = ab の D7 の値を本線 (ABD) の D7 の分布へ特徴ごとに分位点で写す (写像は probe の 516 分子の
  全候補を混ぜた分布、正解を使わない)。`--arms base,ab,abq --tag c1021i` で回し、出力は experiments/evidence/info-c1021-i/probe.json と
  data/processed/p092/probe/probe_per_molecule_c1021i.parquet (p092-prep の出力は上書きしない)。線は ledger info-c1021-i-rule
usage:
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python <this> --stage engine --panel mb116
  scripts/run_limited.sh --cores 8 .venv/bin/python <this> --stage arms
"""
import argparse, glob, json, os, pickle, sys, time

MAIN = '/path/to/enveda'
HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(HERE)
NB = os.path.join(MAIN, 'data/processed/kaggle_push/casmi26-p086-src/casmi26-p086.ipynb')
OUT = os.path.join(MAIN, 'data/processed/p092/probe')
EV = os.path.join(WT, 'experiments/evidence/p092-prep')
ASSETS = {'casmi26-p071-assets': 'data/processed/kaggle_assets/casmi26-p071-assets',
          'casmi26-p026-pctier': 'data/processed/kaggle_assets/casmi26-p026-pctier'}
COMP_NAME = 'enveda-CASMI26-molecule-id-mass-spectra'
SPEC_SRC = os.path.join(MAIN, 'data/processed/p042/local/mb116/kroot/kaggle/working/work')
SPEC_FILES = ('spec_it.npy', 'spec_meta.parquet', 'spec_mz.npy', 'spec_off.npy')
PANELS = ('mb116', 'e180_400')
D7 = ['model_views__fzD_gap', 'model_views__fzD_rank', 'model_views__fzD_z',
      'model_views__rank_spread', 'model_views__rank_worst', 'model_views__fzABD_gap', 'model_views__fzABD_rank']
AB6 = ['model_views__fzA_gap', 'model_views__fzA_rank', 'model_views__fzA_z', 'model_views__fzB_gap', 'model_views__fzB_rank', 'model_views__fzB_z']
ARMS = ('base', 'nan', 'zero', 'med', 'ab')
ARMS_ALL = ARMS + ('abq',)

C3_PIP = "r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)"
C3_PIP_NEW = "r = subprocess.CompletedProcess([], 0, '[p092] 主 rdkit の pip install は飛ばす (.venv_fwd は元から 2025.03.6)', '')"
C14_BUILD = "build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')"
C14_BUILD_NEW = "assert all(os.path.exists(f'work/{_f}') for _f in P92_SPEC), '[p092] 共有 spec cache が無い'"
C17 = [
    ("mols = list(te.groupby('molecule_id', sort=False))",
     "mols = [x for x in te.groupby('molecule_id', sort=False) if x[0] in P92_ONLY]"),
    ("for gi, (mid, sub) in enumerate(mols):\n",
     "for gi, (mid, sub) in enumerate(mols):\n    _t92 = time.time()\n"),
    ("                score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))\n",
     "                score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))\n"
     "                _nm92 = list(FEATURES) + list(names); _pos92 = {n: i for i, n in enumerate(_nm92)}\n"
     "                _XF92 = np.concatenate([X, F], 1)\n"
     "                P92_REC[mid] = dict(M=np.ascontiguousarray(_XF92[:, [_pos92[f] for f in P92_COLS]], dtype=np.float32),\n"
     "                                    key=list(C.key), smiles=list(C.smiles), pid=np.asarray(C.pid, np.int64), formula=list(C.formula),\n"
     "                                    score=np.asarray(score, np.float64))\n"),
    ("    BASE[mid] = (smis, keys, lib_max, scs, forms)\n",
     "    BASE[mid] = (smis, keys, lib_max, scs, forms)\n    P92_T[mid] = time.time() - _t92\n"),
]


def sub(src, old, new, n=1):
    assert src.count(old) == n, (old[:70], src.count(old))
    return src.replace(old, new)


def cells():
    nb = json.load(open(NB))
    cs = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']
    def one(h):
        i = [k for k, c in enumerate(cs) if c.startswith(h)]
        assert len(i) == 1, (h, i)
        return cs[i[0]]
    return [one(h) for h in ('# CASMI26 v4n', '# SMOKE switch', '# v1 engine code', '# v1 engine exactly', '# all molecules -> base lists')]


def setup(kroot, panel):
    inp = os.path.join(kroot, 'kaggle', 'input'); wk = os.path.join(kroot, 'kaggle', 'working')
    os.makedirs(inp, exist_ok=True); os.makedirs(os.path.join(wk, 'work'), exist_ok=True)
    comp = os.path.join(MAIN, 'data/processed/p033/panels', panel)
    for name, rel in list(ASSETS.items()) + [(COMP_NAME, comp)]:
        dst = os.path.join(inp, name); src = rel if os.path.isabs(rel) else os.path.join(MAIN, rel)
        if os.path.islink(dst):
            assert os.readlink(dst) == src, (dst, os.readlink(dst), src)
        else:
            os.symlink(src, dst)
    for f in SPEC_FILES:
        dst = os.path.join(wk, 'work', f)
        if not os.path.islink(dst):
            os.symlink(os.path.join(SPEC_SRC, f), dst)
    return wk


def stage_engine(a):
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import pandas as pd
    k, n = map(int, a.chunk.split('/'))
    od = os.path.join(OUT, a.panel)
    os.makedirs(od, exist_ok=True)
    outp = os.path.join(od, f'c{k}of{n}.pkl')
    assert not os.path.exists(outp), f'{outp} が既にある'
    wk = setup(os.path.join(od, f'kroot_c{k}of{n}'), a.panel)
    te = pd.read_parquet(os.path.join(MAIN, 'data/processed/p033/panels', a.panel, 'test.parquet'), columns=['molecule_id'])
    mids = list(dict.fromkeys(te.molecule_id.astype(str)))
    only = mids[k::n] if not a.only else a.only.split(',')
    c3, c6, c14, c15, c17 = cells()
    c3 = sub(c3, C3_PIP, C3_PIP_NEW); c14 = sub(c14, C14_BUILD, C14_BUILD_NEW)
    for old, new in C17:
        c17 = sub(c17, old, new)
    kp = os.path.join(os.path.dirname(wk)) + '/'
    c3, c6, c14, c15, c17 = [c.replace('/kaggle/', kp) for c in (c3, c6, c14, c15, c17)]
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    os.chdir(wk)
    ns = {'__name__': '__main__', 'P92_SPEC': SPEC_FILES}
    t0 = time.time()
    for nm, s in (('c3', c3), ('c6', c6), ('c14', c14), ('c15', c15)):
        exec(compile(s, f'p092:{nm}', 'exec'), ns)
    assert ns['IS_RERUN'] is True and str(ns['dev']) == 'cuda', (ns['IS_RERUN'], ns['dev'])
    V, RK_FEATS = ns['V'], list(ns['RK_FEATS'])
    assert len(V.banks) == 3 and [m['file'] for m in ns['MAN']['fe_models']] == ['fe_A.pt', 'fe_B.pt', 'fe_D.pt']
    assert all(f in RK_FEATS for f in D7) and not any(f in RK_FEATS for f in AB6)
    cols = RK_FEATS + AB6
    # FP bank ごとの推論時間 (model_views が bank ごとに logits_el_each を 2 回呼ぶ)
    import torch
    BT = {0: 0.0, 1: 0.0, 2: 0.0}
    for i, b in enumerate(V.banks):
        f0 = b.logits_el_each
        def timed(items, _f=f0, _i=i):
            torch.cuda.synchronize(); _t = time.time()
            r = _f(items)
            torch.cuda.synchronize(); BT[_i] += time.time() - _t
            return r
        b.logits_el_each = timed
    ns.update(P92_ONLY=set(only), P92_REC={}, P92_T={}, P92_COLS=cols)
    t1 = time.time()
    exec(compile(c17, 'p092:c17', 'exec'), ns)
    B, REC, T = ns['BASE'], ns['P92_REC'], ns['P92_T']
    assert set(B) == set(only) and ns['n_err'] == 0, (len(B), len(only), ns['n_err'])
    assert len(REC) >= 0.95 * len(only), (len(REC), len(only))
    meta = dict(panel=a.panel, chunk=a.chunk, n_mol=len(only), n_rec=len(REC), setup_s=round(t1 - t0, 1), run_s=round(time.time() - t1, 1),
                bank_s={'A': round(BT[0], 1), 'B': round(BT[1], 1), 'D': round(BT[2], 1)}, gpu=torch.cuda.get_device_name(0),
                cols=cols, mol_s=dict(T))
    base = {m: dict(smis=list(B[m][0]), keys=list(B[m][1]), lib_max=float(B[m][2]), scs=list(B[m][3])) for m in only}
    pickle.dump(dict(rec=REC, base=base, meta=meta), open(outp, 'wb'))
    print(f"[p092 engine] DONE {json.dumps({k: v for k, v in meta.items() if k not in ('cols', 'mol_s')})}", flush=True)


# ---------------------------------------------------------------- arms (CPU)
def qmap_build(allM, cols, ab_all):
    """[c1021-I] 特徴ごとの分位点の写像: ab の混ぜた分布の分位 → 本線 (ABD) の混ぜた分布の同じ分位の値。正解は使わない"""
    pos = {c: i for i, c in enumerate(cols)}
    qm = {}
    for f in D7:
        src = np.sort(ab_all[:, pos[f]].astype(np.float64)); dst = np.sort(allM[:, pos[f]].astype(np.float64))
        assert len(src) == len(dst) and np.isfinite(src).all() and np.isfinite(dst).all(), f
        qm[f] = (src, dst)
    return qm


def qmap_apply(X, cols, qm):
    pos = {c: i for i, c in enumerate(cols)}
    Y = X.copy()
    for f, (src, dst) in qm.items():
        v = X[:, pos[f]].astype(np.float64)
        n = len(src)
        u = (np.searchsorted(src, v, 'left') + np.searchsorted(src, v, 'right')) / 2.0 / n   # 同点は平均の分位
        Y[:, pos[f]] = np.interp(u, (np.arange(n) + 0.5) / n, dst).astype(np.float32)
    return Y


def fill(M, cols, arm, med, qm=None):
    pos = {c: i for i, c in enumerate(cols)}
    X = M.copy()
    d = [pos[f] for f in D7]
    if arm == 'base':
        return X
    if arm == 'abq':
        assert qm is not None, 'abq には写像が要る'
        return qmap_apply(fill(M, cols, 'ab', med), cols, qm)
    if arm == 'nan':
        X[:, d] = np.nan
    elif arm == 'zero':
        X[:, d] = 0.0
    elif arm == 'med':
        X[:, d] = np.asarray([med[f] for f in D7], np.float32)[None, :]
    elif arm == 'ab':
        sys.path.insert(0, os.path.join(MAIN, 'data/processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code/fe_v4'))
        from ctxlib import _rank_norm, _z
        gA, gB = M[:, pos['model_views__fzA_gap']].astype(np.float64), M[:, pos['model_views__fzB_gap']].astype(np.float64)
        rA, rB = M[:, pos['model_views__fzA_rank']].astype(np.float64), M[:, pos['model_views__fzB_rank']].astype(np.float64)
        g = 0.5 * (gA + gB)                          # = (fe_AB − 定数) / 100 → gap・rank・z は fe_AB のものと同じ
        gap = (g - g.max()).astype(np.float32); rk = _rank_norm(g).astype(np.float32); zz = _z(g)
        for f, v in (('model_views__fzABD_gap', gap), ('model_views__fzABD_rank', rk), ('model_views__fzD_gap', gap),
                     ('model_views__fzD_rank', rk), ('model_views__fzD_z', zz),
                     ('model_views__rank_spread', np.abs(rA - rB).astype(np.float32)), ('model_views__rank_worst', np.maximum(rA, rB).astype(np.float32))):
            X[:, pos[f]] = v
    else:
        raise ValueError(arm)
    return X


def order_list(score, rec, pop, topn=60, mu=0.15):
    """cell 17 と同じ: 点の降順 (stable) → engine の key で重複除去 → 60 本 → 知名度の並べ替え (生成物は位置を固定)"""
    o = np.argsort(-score, kind='stable')
    seen, idx = set(), []
    for i in o:
        k = rec['key'][i]
        if k in seen:
            continue
        seen.add(k); idx.append(i)
        if len(idx) >= topn:
            break
    scs = np.asarray([score[i] for i in idx], np.float64)
    pid = rec['pid'][idx]
    if len(idx) > 1:
        z = (scs - scs.mean()) / (scs.std() + 1e-9)
        isg = pid < 0
        f = z + mu * np.where(isg, 0.0, pop[np.maximum(pid, 0)])
        pool_i = np.where(~isg)[0]; oo = np.empty(len(pid), np.int64)
        oo[isg] = np.where(isg)[0]; oo[~isg] = pool_i[np.argsort(-f[pool_i], kind='stable')]
        idx = [idx[i] for i in oo]
    return idx


def stage_arms(a):
    import pandas as pd, lightgbm as lgb
    from casmi.metric import metric_key, rdkit_version_ok, paired_delta_ci
    assert rdkit_version_ok()
    V4MOD = os.path.join(MAIN, 'data/processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models')
    RK = pickle.load(open(os.path.join(V4MOD, 'ranker_v4b.pkl'), 'rb'))
    feats = list(RK['features']); Bs = [lgb.Booster(model_str=s) for s in RK['boosters']]
    def pop_path(name):
        h = sorted(glob.glob(os.path.join(MAIN, 'data/processed/kaggle_assets/casmi26-p071-assets/**', name), recursive=True), key=len)
        assert h, name
        return h[0]
    pop = np.load(pop_path('pool_lsid.npy')).astype(np.float64) + np.load(pop_path('pool_lpmid.npy')).astype(np.float64)
    data = {}
    for panel in PANELS:
        fs = sorted(glob.glob(os.path.join(OUT, panel, 'c*of*.pkl')))
        assert fs, panel
        for f in fs:
            d = pickle.load(open(f, 'rb'))
            cols = d['meta']['cols']
            for m, r in d['rec'].items():
                data[(panel, m)] = (r, d['base'][m])
            data.setdefault('_meta', []).append({k: v for k, v in d['meta'].items() if k not in ('cols', 'mol_s')})
    metas = data.pop('_meta')
    assert cols[:len(feats)] == feats, 'ranker の特徴の順が違う'
    allM = np.concatenate([r['M'] for r, _ in data.values()], 0)
    pos = {c: i for i, c in enumerate(cols)}
    med = {f: float(np.median(allM[:, pos[f]])) for f in D7}
    dist = {f: dict(q05=float(np.quantile(allM[:, pos[f]], 0.05)), q50=med[f], q95=float(np.quantile(allM[:, pos[f]], 0.95)),
                    frac_zero=float((allM[:, pos[f]] == 0).mean())) for f in D7}
    def predict(X):
        Xs = np.ascontiguousarray(X[:, :len(feats)], dtype=np.float32)
        return np.mean([b.predict(Xs, num_threads=int(os.environ.get('CASMI_MAX_WORKERS', '4'))) for b in Bs], axis=0)
    truth = {}
    for panel in PANELS:
        T = pd.read_parquet(os.path.join(MAIN, 'data/processed/p033/panels', panel, 'truth.parquet'))
        truth.update({(panel, str(m)): k for m, k in zip(T.molecule_id, T.key)})
    arms = tuple(a.arms.split(',')) if a.arms else ARMS
    assert arms[0] == 'base' and all(x in ARMS_ALL for x in arms), arms
    qm = None
    if 'abq' in arms:
        ab_all = np.concatenate([fill(r['M'], cols, 'ab', med) for r, _ in data.values()], 0)
        qm = qmap_build(allM, cols, ab_all)
        _chk = qmap_apply(ab_all, cols, qm)
        out_q = {f: dict(abd_q=[float(np.quantile(allM[:, pos[f]], q)) for q in (0.1, 0.5, 0.9)],
                         ab_q=[float(np.quantile(ab_all[:, pos[f]], q)) for q in (0.1, 0.5, 0.9)],
                         abq_q=[float(np.quantile(_chk[:, pos[f]], q)) for q in (0.1, 0.5, 0.9)]) for f in D7}
    lists, ident = {arm: {} for arm in arms}, dict(score_maxdiff=0.0, top60_mismatch=0, nan_vs_zero_maxdiff=0.0)
    keycache = {}
    def mkey(s):
        if s not in keycache:
            keycache[s] = metric_key(s)
        return keycache[s]
    for (panel, m), (r, b) in data.items():
        sc = {}
        for arm in arms:
            sc[arm] = predict(fill(r['M'], cols, arm, med, qm))
            idx = order_list(sc[arm], r, pop)
            lists[arm][(panel, m)] = [r['smiles'][i] for i in idx]
        ident['score_maxdiff'] = max(ident['score_maxdiff'], float(np.abs(sc['base'] - r['score']).max()))
        if 'nan' in sc and 'zero' in sc:
            ident['nan_vs_zero_maxdiff'] = max(ident['nan_vs_zero_maxdiff'], float(np.abs(sc['nan'] - sc['zero']).max()))
        ident['top60_mismatch'] += int(lists['base'][(panel, m)] != b['smis'])
    out = dict(n_mol=len(data), per_panel={p: sum(1 for k in data if k[0] == p) for p in PANELS}, identity=ident, d7_dist=dist, med=med,
               engine_meta=metas, arms={})
    if qm is not None:
        out['qmap_quantiles'] = out_q
    rr = {}
    for arm in arms:
        rows = []
        for key, L in lists[arm].items():
            g, seen = [], set()
            for s in L:
                k = mkey(s)
                if k is None or k in seen:
                    continue
                seen.add(k); g.append(k)
                if len(g) == 25:
                    break
            t = truth[key]
            rank = next((i + 1 for i, k in enumerate(g) if k == t), None)
            b0 = lists['base'][key]
            rows.append(dict(panel=key[0], mid=key[1], rank=rank, rr=1.0 / rank if rank else 0.0,
                             top1_same=bool(L and b0 and mkey(L[0]) == mkey(b0[0])),
                             j25=len(set(map(mkey, L[:25])) & set(map(mkey, b0[:25]))) / max(1, len(set(map(mkey, L[:25])) | set(map(mkey, b0[:25]))))))
        R = pd.DataFrame(rows); rr[arm] = R
        o = dict(top1_same_all=float(R.top1_same.mean()), j25_all=float(R.j25.mean()))
        for p in PANELS:
            S = R[R.panel == p]
            o[p] = dict(n=int(len(S)), mrr=float(S.rr.mean()), hit1=int((S['rank'] == 1).sum()), in25=int(S['rank'].notna().sum()),
                        top1_same=float(S.top1_same.mean()), j25=float(S.j25.mean()))
        out['arms'][arm] = o
    for arm in arms[1:]:
        for p in PANELS:
            A = rr['base'][rr['base'].panel == p].set_index('mid').rr; Bv = rr[arm][rr[arm].panel == p].set_index('mid').rr.reindex(A.index)
            dm, ci = paired_delta_ci(A.values, Bv.values)
            out['arms'][arm][p].update(dmrr=float(dm), ci=[float(ci[0]), float(ci[1])], up=int((Bv > A).sum()), down=int((Bv < A).sum()))
    if not a.tag:
        # 主の腕 (docstring の規則、結果の前に固定)
        simple = ['nan', 'zero', 'med', 'ab']
        best = max(out['arms'][x]['top1_same_all'] for x in simple)
        out['main_arm'] = next(x for x in simple if out['arms'][x]['top1_same_all'] >= best - 0.01)
        out['rule'] = '1 位が base と同じ分子の割合 (全 probe 分子) が最大の腕。1 pt 未満の差なら nan → zero → med → ab の順で単純な方'
        ev, pq = EV, os.path.join(OUT, 'probe_per_molecule.parquet')
    else:
        assert a.tag == 'c1021i', a.tag
        ev = os.path.join(WT, 'experiments/evidence/info-c1021-i')
        pq = os.path.join(OUT, f'probe_per_molecule_{a.tag}.parquet')
        ab_top1 = out['arms']['ab']['top1_same_all']
        assert abs(ab_top1 - 0.8875968992248062) < 1e-12, f'ab の 1 位一致が p092-prep と違う: {ab_top1}'
        R_ = (out['arms']['abq']['top1_same_all'] - ab_top1) / (1 - ab_top1)
        out['c1021i'] = dict(R=float(R_), ab_top1_same_all=ab_top1, abq_top1_same_all=out['arms']['abq']['top1_same_all'],
                             line='R ≥ 0.5 水準のずれが主 → γ を先 / R ≤ 0.2 fe_D 固有の情報が主 → ① を δ の費用に / 間 → 両方 (ledger info-c1021-i-rule)',
                             band='level_shift_main' if R_ >= 0.5 else ('fed_info_main' if R_ <= 0.2 else 'both'))
        # 1 位一致の分子数 (panel 別) と、ab で 1 位が変わった分子のうち abq で戻った数
        A_ = rr['ab'].set_index(['panel', 'mid']).top1_same; Q_ = rr['abq'].set_index(['panel', 'mid']).top1_same.reindex(A_.index)
        out['c1021i'].update(n_ab_changed=int((~A_).sum()), n_restored=int(((~A_) & Q_).sum()), n_newly_changed=int((A_ & ~Q_).sum()))
    os.makedirs(ev, exist_ok=True)
    json.dump(out, open(os.path.join(ev, 'probe.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    pd.concat([R.assign(arm=a_) for a_, R in rr.items()]).to_parquet(pq, index=False)   # 分子ごとの表は git 外
    print(json.dumps({k: out[k] for k in ('n_mol', 'identity', 'main_arm', 'c1021i') if k in out}, ensure_ascii=False))
    for arm in arms:
        print(arm, json.dumps(out['arms'][arm], ensure_ascii=False))


if __name__ == '__main__':
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['engine', 'arms'])
    ap.add_argument('--panel', choices=PANELS)
    ap.add_argument('--chunk', default='0/1')
    ap.add_argument('--only', default='')
    ap.add_argument('--arms', default='', help='[c1021-I] 例 base,ab,abq (既定は p092-prep の 5 腕)')
    ap.add_argument('--tag', default='', help='[c1021-I] c1021i のとき出力を info-c1021-i に分ける')
    a = ap.parse_args()
    {'engine': stage_engine, 'arms': stage_arms}[a.stage](a)
