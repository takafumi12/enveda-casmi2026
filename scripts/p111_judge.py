"""PROP-111 段 4・4' (p111-rule・amend・amend2 の線で判定)。.venv (rdkit 2026.3.3、CPU)。
--stage train : 設定 w0.15_k1_c1no (p111-rule-amend2) = 今の行 6,694 group + B の draw 0 (窓に正解のある問い) を、B の行の重み
                c = 0.15 × 6,694 / n_B で seed 0-3 (δ′ の params・500 round) で学ぶ → 新の ranker の pkl (δ′ の pkl と同じ形)。
                私的な写しの Dataset (casmi26-p103-own の全ファイルを hardlink、ranker だけ新、MANIFEST の sha を更新) と、
                v4 NB の cell 9 の定数 P102P_OWN_SHA・P102P_MAN_SHA の 2 つだけを置換した NB を作り、v4 との diff を evidence へ
--stage comps : 害の層の MB32 (mb116 の非ペプチド 32 分子) の comp と、段 4' 用に MM2-A を 3 分割した comp (壁時計のためだけ)
--stage e1    : A (1,180)・CHNO・tims300 の e1 (capture の行列に新の ranker を当て order_list → RR@60) を δ′ の BASE と paired で。
                L1・L2 (p111-rule)。記述: top1・cov60・層 (cos・library 数・知名度・正イオンだけ)・測る版の jnp_c1 の e1。
                A はこの 1 回だけ読む。終了コード 0 = L1・L2 通過 (段 4' へ) / 20 = 落ちる (段 4' は回さない)
--stage harm  : 害の層 (MB32・E180 400・rest1172・jnp_c1 の提出版) と (あれば) A の post を、base・new の NB の submission.csv から
                採点 (p085_score.Ranker = casmi.metric の key で重複除去、MRR@25) → L3・L4・読みの表 → evidence p111-judge/judge.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p111_judge.py --stage train|comps|e1|harm
"""
import argparse, difflib, hashlib, json, os, pickle, shutil, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p111_score as SC  # noqa: E402
import p111_train as TR  # noqa: E402

MAIN = SC.MAIN; P111 = SC.P111
JD = os.path.join(P111, 'judge'); RUNS = os.path.join(JD, 'runs')
EV = os.path.join(ROOT, 'experiments/evidence/p111-judge')
OWN0 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p103-own')
OWN1 = os.path.join(JD, 'own_new')
NB0 = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p103s-src/casmi26-p103s.ipynb'); NB0_SHA = '3974382a'
NB1 = os.path.join(JD, 'nb/casmi26-p103s_p111new.ipynb')
RKN = 'p103_p2nodv_s11.pkl'
W, SEEDS = 0.15, (0, 1, 2, 3)
NTH = int(os.environ.get('CASMI_MAX_WORKERS', '16'))
LINES = dict(L1=0.010, SE_E=0.00883, rest_min=-0.005)
WE = dict(c1=0.10, MB32=0.515, rest1172=0.385)


def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def _ev(name, d):
    os.makedirs(EV, exist_ok=True)
    json.dump(d, open(os.path.join(EV, name), 'w'), indent=1, ensure_ascii=False, default=float)


def stage_train():
    feats, params, rounds = TR.rk_meta()
    X, y, g, keys = TR.cur_rows(feats)
    gs = TR.gsizes(g)
    rec = pickle.load(open(os.path.join(TR.ROWS, 'mm2b_k0.pkl'), 'rb'))
    assert rec['feats'] == feats
    Bi = [(m, r) for m, r in sorted(rec['rec'].items()) if r['M'] is not None]
    nB, nC = len(Bi), len(gs)
    assert nB >= 1000 and nC == 6694, (nB, nC)
    c = W * nC / nB
    Xt = np.ascontiguousarray(np.concatenate([X] + [r['M'] for _, r in Bi]), dtype=np.float32)
    yt = np.concatenate([y.astype(np.float32)] + [r['y'].astype(np.float32) for _, r in Bi])
    gt = np.concatenate([gs, np.array([len(r['y']) for _, r in Bi])])
    wt = np.concatenate([np.ones(len(y), np.float32), np.full(len(yt) - len(y), c, np.float32)])
    print(f'[p111 judge train] 今の行 {nC} group・{len(y)} 行 + B {nB} 問い・{len(yt) - len(y)} 行、B の重み c {c:.4f}', flush=True)
    t0 = time.time()
    _, bs = TR.fit(Xt, yt, gt, feats, dict(params, num_threads=NTH), rounds, SEEDS, w=wt)
    secs = time.time() - t0
    r0 = pickle.load(open(os.path.join(OWN0, RKN), 'rb'))
    new = dict(r0, boosters=[b.model_to_string() for b in bs],
               p111=dict(config='w0.15_k1_c1no', B='mm2b_k0', n_B=nB, n_cur=nC, w=W, c=c, seeds=list(SEEDS), base_sha=fsha(os.path.join(OWN0, RKN))))
    # 私的な写しの Dataset
    if os.path.isdir(OWN1):
        shutil.rmtree(OWN1)
    man = json.load(open(os.path.join(OWN0, 'MANIFEST.json')))
    for rel in list(man['sha256']) + ['dataset-metadata.json']:
        src, dst = os.path.join(OWN0, rel), os.path.join(OWN1, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if rel == RKN:
            continue
        os.link(os.path.realpath(src), dst)
    pickle.dump(new, open(os.path.join(OWN1, RKN), 'wb'), protocol=4)
    sha_rk = fsha(os.path.join(OWN1, RKN))
    man['sha256'][RKN] = sha_rk
    man['source'][RKN] = 'processed/p111/judge/own_new/' + RKN + ' (PROP-111 段 4、私的な写し)'
    man['prop'] = man.get('prop', '') + ' | PROP-111 段 4 の私的な写し: ranker だけ w0.15_k1_c1no に差し替え'
    json.dump(man, open(os.path.join(OWN1, 'MANIFEST.json'), 'w'), indent=1)
    sha_man = fsha(os.path.join(OWN1, 'MANIFEST.json'))
    for rel, s in man['sha256'].items():
        assert fsha(os.path.join(OWN1, rel)) == s, rel
    # NB: cell 9 の定数 2 つだけを置換
    assert fsha(NB0).startswith(NB0_SHA)
    nb = json.load(open(NB0))
    old = "P102P_OWN_SHA, P102P_MAN_SHA = 'aa48ddfbbe3407db6ff680d788860337195e8544994efeb2152afbce1c4b71b7', 'fc2e7975d75b70feafdb90f8d775ae2a51cef930cb519242388af73e64fea393'"
    newl = f"P102P_OWN_SHA, P102P_MAN_SHA = '{sha_rk}', '{sha_man}'"
    hit = 0
    for cc in nb['cells']:
        src = ''.join(cc['source']) if isinstance(cc['source'], list) else cc['source']
        if old in src:
            hit += src.count(old)
            cc['source'] = src.replace(old, newl).splitlines(True)
    assert hit == 1, hit
    os.makedirs(os.path.dirname(NB1), exist_ok=True)
    json.dump(nb, open(NB1, 'w'), indent=1, ensure_ascii=False)
    a = [''.join(c['source']) for c in json.load(open(NB0))['cells']]
    b = [''.join(c['source']) for c in json.load(open(NB1))['cells']]
    diff = [l for i, (x, z) in enumerate(zip(a, b)) if x != z for l in difflib.unified_diff(x.splitlines(), z.splitlines(), f'v4 cell{i}', f'new cell{i}', lineterm='', n=0)]
    assert len(a) == len(b) and sum(x != z for x, z in zip(a, b)) == 1
    os.makedirs(EV, exist_ok=True)
    open(os.path.join(EV, 'nb_diff.txt'), 'w').write('\n'.join(diff) + '\n')
    # 新の点が δ′ と違うこと (配線) — A の capture の行列で動いた候補の割合だけ (A の e1 は stage e1 で 1 回)
    d = SC.feats111('mm2a'); rk1 = SC.ranker(os.path.join(OWN1, RKN))
    mv = np.mean([float(np.mean(np.abs(SC.predict(r['M'], d['cols'], rk1) - r['score']) > 1e-9)) for r in list(d['mol'].values())[:50]])
    assert mv > 0.5, mv
    res = dict(config='w0.15_k1_c1no', n_cur_groups=nC, n_cur_rows=int(len(y)), n_B=nB, n_B_rows=int(len(yt) - len(y)), c=round(c, 4),
               seeds=list(SEEDS), rounds=rounds, secs=round(secs), sha_ranker=sha_rk, sha_manifest=sha_man, nb=NB1, nb_sha=fsha(NB1),
               nb_diff='experiments/evidence/p111-judge/nb_diff.txt', frac_cand_score_moved_A50=round(float(mv), 3))
    _ev('train.json', res)
    print('[p111 judge train]', json.dumps(res, ensure_ascii=False), flush=True)


def _subset_comp(src, dst, ids):
    os.makedirs(dst, exist_ok=True)
    t = pd.read_parquet(os.path.join(src, 'test.parquet')); t = t[t.molecule_id.astype(str).isin(ids)]
    s = pd.read_csv(os.path.join(src, 'sample_submission.csv')); s = s[s.molecule_id.astype(str).isin(ids)]
    tr = pd.read_parquet(os.path.join(src, 'truth.parquet')); tr = tr[tr.molecule_id.astype(str).isin(ids)]
    assert t.molecule_id.nunique() == len(s) == len(tr) == len(ids), (dst, t.molecule_id.nunique(), len(s), len(tr), len(ids))
    t.to_parquet(os.path.join(dst, 'test.parquet'), index=False); s.to_csv(os.path.join(dst, 'sample_submission.csv'), index=False)
    tr.to_parquet(os.path.join(dst, 'truth.parquet'), index=False)
    ln = os.path.join(dst, 'train.parquet')
    if not os.path.lexists(ln):
        os.symlink(os.path.realpath(os.path.join(src, 'train.parquet')), ln)
    return len(ids)


def mb32_ids():
    I6 = pd.read_parquet(os.path.join(MAIN, 'processed/p103/s3/i6_per_molecule.parquet'))
    k = sorted(set(I6[(I6.panel == 'mb116') & ~I6.pep.astype(bool)].molecule_id.astype(str)))
    assert len(k) == 32
    return k


def stage_comps():
    C = os.path.join(JD, 'comp'); out = {}
    out['mb32'] = _subset_comp(os.path.join(MAIN, 'processed/p033/panels/mb116'), os.path.join(C, 'mb32'), mb32_ids())
    a = sorted(pd.read_csv(os.path.join(SC.P110, 'panels/mm2a/sample_submission.csv')).molecule_id.astype(str))
    assert len(a) == 1180
    for i in range(3):
        out[f'mm2a_{i}'] = _subset_comp(os.path.join(SC.P110, 'panels/mm2a'), os.path.join(C, f'mm2a_{i}'), a[i::3])
    print('[p111 judge comps]', out, flush=True)


def _dsum(d, cl):
    d = np.asarray(d, float)
    return dict(n=len(d), mean=round(float(d.mean()), 4), sd=round(float(d.std(ddof=1)), 4), ci_cluster=SC.boot(d, cl), ci_mol=SC.boot(d, None),
                n_moved=int((np.abs(d) > 1e-12).sum()), n_up=int((d > 1e-12).sum()), n_down=int((d < -1e-12).sum()))


def jnp_measured(rk1, pop, mk):
    """測る版の jnp_c1 (記述、R2): PROP-103 p2nodv_s11 の eval の行列 (Q・D = 測る版) に δ′ と新の ranker を当てる"""
    try:
        import p103_s2_p2rk as P2K
        E, ecols = P2K.F._eval(os.path.join(P2K.rows_dir('p2s11'), 'eval/jnp_c1'))
        cols = list(P2K.F._cols_own(ecols)); rk0 = SC.ranker()
        tj = pd.read_parquet(os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp/truth.parquet'))
        L = {'dprime': {}, 'new': {}}
        for m, r in E.items():
            M = np.asarray(r['M'])
            for arm, rk in (('dprime', rk0), ('new', rk1)):
                idx, _, _ = SC.order_list(SC.predict(M, cols, rk), r, pop)
                L[arm][str(m)] = dict(smis=[r['smiles'][i] for i in idx])
        J = SC.score_lists(L, tj, mk)
        dj = J.rr60_new - J.rr60_dprime
        return dict(dprime=round(float(J.rr60_dprime.mean()), 4), new=round(float(J.rr60_new.mean()), 4),
                    **{k: v for k, v in _dsum(dj, None).items() if k != 'ci_cluster'}, note='記述 (R2)。提出版ではない')
    except Exception as e:  # noqa: BLE001 — 記述なので記録して続ける
        return dict(error=repr(e)[:300])


def stage_jnpm():
    """e1.json の jnp_c1_measured だけを作り直す (A は読み直さない)"""
    mk = SC.mk_factory(); pop = SC.pop_v1(); rk1 = SC.ranker(os.path.join(OWN1, RKN))
    p = os.path.join(EV, 'e1.json'); res = json.load(open(p))
    res['jnp_c1_measured'] = jnp_measured(rk1, pop, mk)
    _ev('e1.json', res)
    print('[p111 judge jnpm]', json.dumps(res['jnp_c1_measured'], ensure_ascii=False), flush=True)


def stage_e1():
    mk = SC.mk_factory(); pop = SC.pop_v1()
    rk1 = SC.ranker(os.path.join(OWN1, RKN))
    tr = json.load(open(os.path.join(EV, 'train.json')))
    assert fsha(os.path.join(OWN1, RKN)) == tr['sha_ranker']
    P1 = pd.read_parquet(os.path.join(SC.P110, 'e1_per_molecule.parquet'))
    lay = P1[P1.panel == 'mm2a'].set_index('molecule_id')

    def arm_lists(d):
        out = {}
        for m, r in d['mol'].items():
            idx, _, _ = SC.order_list(SC.predict(r['M'], d['cols'], rk1), r, pop)
            out[m] = dict(smis=[r['smiles'][i] for i in idx])
        return out
    res = dict(A_read='段 4 の 1 回 (p111-rule-amend2)、設定 w0.15_k1_c1no', ranker_sha=tr['sha_ranker'])
    per = []
    for panel in ('mm2a', 'mm2a_tims300'):
        d = SC.feats111(panel)
        truth = pd.read_parquet(os.path.join(SC.P110, f'panels/{panel}/truth.parquet'))
        df = SC.score_lists(dict(dprime=d['BASE'], new=arm_lists(d)), truth, mk)
        df['panel'] = panel
        per.append(df)
    A, T = per[0].set_index('molecule_id'), per[1].set_index('molecule_id')
    A = A.join(lay[['cluster', 'elem', 'cos_layer', 'nlib', 'pop_t', 'only_pos']]); T = T.join(lay[['cluster']])
    assert A.cluster.notna().all() and T.cluster.notna().all() and len(A) == 1180 and len(T) == 300
    dA = A.rr60_new - A.rr60_dprime; dT = T.rr60_new - T.rr60_dprime
    res['arms_A'] = {a: SC.arm_sum(A.reset_index(), a) for a in ('dprime', 'new')}
    res['arms_tims300'] = {a: SC.arm_sum(T.reset_index(), a) for a in ('dprime', 'new')}
    res['dA'] = _dsum(dA, A.cluster.values)
    ch = A.elem == 'CHNO'
    res['dCHNO'] = _dsum(dA[ch], A.cluster[ch].values)
    res['dtims300'] = _dsum(dT, T.cluster.values)
    res['dA_rr25'] = round(float((A.rr25_new - A.rr25_dprime).mean()), 4)
    res['top1_A'] = dict(dprime=round(float((A.rr60_dprime == 1).mean()), 4), new=round(float((A.rr60_new == 1).mean()), 4))
    lays = {}
    for col in ('elem', 'cos_layer', 'nlib', 'pop_t', 'only_pos'):
        for v, g in A.groupby(col):
            dd = dA[g.index]
            lays[f'{col}={v}'] = dict(n=len(dd), d=round(float(dd.mean()), 4), ci=SC.boot(dd.values, g.cluster.values) if len(dd) >= 20 else None,
                                      base=round(float(g.rr60_dprime.mean()), 4))
    res['layers'] = lays
    floor = 0.002
    L1 = dict(mean=res['dA']['mean'], ci=res['dA']['ci_cluster'], line=max(LINES['L1'], 2 * floor))
    L1['pass'] = bool(L1['mean'] >= L1['line'] and L1['ci'][0] > 0)
    L2 = dict(CHNO=res['dCHNO']['mean'], tims300=res['dtims300']['mean'])
    L2['pass'] = bool(L2['CHNO'] >= 0 and L2['tims300'] >= 0)
    res.update(L1=L1, L2=L2)
    res['jnp_c1_measured'] = jnp_measured(rk1, pop, mk)
    pd.concat([A.reset_index(), T.reset_index()]).to_parquet(os.path.join(JD, 'e1_per_molecule.parquet'), index=False)
    _ev('e1.json', res)
    print('[p111 judge e1]', json.dumps(dict(L1=L1, L2=L2, arms=res['arms_A'], jnp=res['jnp_c1_measured']), ensure_ascii=False), flush=True)
    sys.exit(0 if (L1['pass'] and L2['pass']) else 20)


# ---- 害の層・A の post ----
LAYERS = dict(MB32=['mb32'], E180_400=['e180_400'], rest1172=['rest_0', 'rest_1', 'rest_2'], jnp_c1=['jnp_c1'], A=['mm2a_0', 'mm2a_1', 'mm2a_2'])
REF = dict(  # 記述: 同じ NB 系 (engine 1 live) の過去の走り = GPU の再走の揺れ
    rest_0='processed/p105/s1/nb/rest_0', rest_1='processed/p105/s1/nb/rest_1', rest_2='processed/p105/s1/nb/rest_2',
    jnp_c1_p105='processed/p105/s1/nb/jnp_c1', e180_400_t0='processed/p104/t0/e180_400', mb116_t0='processed/p104/t0/mb116')


def run_dir(arm, lane):
    if arm == 'base' and lane == 'jnp_c1':
        return os.path.join(MAIN, 'processed/p104/t0/jnp_c1')   # v4 そのもの (3974382a) の全セル、amend2
    return os.path.join(RUNS, arm, lane)


def usable(w):
    """submission.csv があり、cell 32 (stereo 除去 = 最後の採点経路) まで走った。cell 33 (段の健全性) の失敗は記録して採点する"""
    rj = os.path.join(w, 'run.json'); sub = os.path.join(w, 'kroot/kaggle/working/submission.csv')
    if not (os.path.exists(rj) and os.path.exists(sub)):
        return False, 'run.json か submission.csv が無い'
    r = json.load(open(rj))
    done = {c['i'] for c in r['cells']}
    if not {31, 32} <= done:
        return False, f'cell 32 まで走っていない: {r.get("error")}'
    return True, dict(ok=r['ok'], error=(r.get('error') or '')[:200], soft=[s['error'][:120] for s in r.get('soft_fail', [])], nb_sha=r['nb_sha256'][:8],
                      own=r.get('inputs', {}))


def truth_all():
    import p085_score as S85
    T = S85.truth_tables()
    for p in ('processed/p093/diag/jnp_c1/comp/truth.parquet', 'processed/p110/panels/mm2a/truth.parquet'):
        t = pd.read_parquet(os.path.join(MAIN, p)); T.update({str(m): (k, s) for m, k, s in zip(t.molecule_id, t.key, t.smiles)})
    return T


def read_sub(w):
    s = pd.read_csv(os.path.join(w, 'kroot/kaggle/working/submission.csv'))
    return dict(zip(s.molecule_id.astype(str), s.smiles.astype(str)))


def stage_harm():
    import p085_score as S85
    T = truth_all()
    subs, meta = {}, {}
    for lay, lanes in LAYERS.items():
        for arm in ('base', 'new'):
            for ln in lanes:
                w = run_dir(arm, ln); ok, info = usable(w)
                meta[f'{arm}/{ln}'] = info
                if ok:
                    subs.setdefault((lay, arm), {}).update(read_sub(w))
    for k, p in REF.items():
        w = os.path.join(MAIN, p)
        if os.path.exists(os.path.join(w, 'kroot/kaggle/working/submission.csv')):
            subs[('ref', k)] = read_sub(w)
    keep32 = set(mb32_ids())
    allL = [(m, S85.toks(s)) for d in subs.values() for m, s in d.items() if m in T]
    R = S85.Ranker(allL, T)
    rr = lambda m, s: S85.rr(R.rank(m, S85.toks(s))[0])
    res = dict(runs=meta, layers={})
    for lay in LAYERS:
        b, n = subs.get((lay, 'base')), subs.get((lay, 'new'))
        if not b or not n:
            res['layers'][lay] = dict(missing=True); continue
        ids = sorted(set(b) & set(n))
        if lay == 'MB32':
            ids = [m for m in ids if m in keep32]
        exp_n = dict(MB32=32, E180_400=400, rest1172=1172, jnp_c1=250, A=1180)[lay]
        assert len(ids) == exp_n and set(b) == set(n), (lay, len(ids), len(b), len(n))
        rb = np.array([rr(m, b[m]) for m in ids]); rn = np.array([rr(m, n[m]) for m in ids]); d = rn - rb
        top25 = sum(S85.toks(b[m])[:25] != S85.toks(n[m])[:25] for m in ids)
        cl = None
        if lay == 'A':
            P1 = pd.read_parquet(os.path.join(SC.P110, 'e1_per_molecule.parquet'))
            cl = P1[P1.panel == 'mm2a'].set_index('molecule_id').loc[ids, 'cluster'].values
        s = _dsum(d, cl)
        res['layers'][lay] = dict(base=round(float(rb.mean()), 4), new=round(float(rn.mean()), 4), touched_top25=int(top25), **s)
    # 記述: GPU の再走の揺れ (同じ v4 系の NB の過去の走り − 今回の base)
    noise = {}
    for k, lanes, ref in (('rest1172', ['rest_0', 'rest_1', 'rest_2'], ['rest_0', 'rest_1', 'rest_2']), ('E180_400', ['e180_400'], ['e180_400_t0']),
                          ('jnp_c1', ['jnp_c1'], ['jnp_c1_p105']), ('MB32', ['mb32'], ['mb116_t0'])):
        b = subs.get((k, 'base')); rf = {}
        for x in ref:
            rf.update(subs.get(('ref', x), {}))
        if not b or not rf:
            continue
        ids = sorted(set(b) & set(rf))
        if k == 'MB32':
            ids = [m for m in ids if m in keep32]
        dd = np.array([rr(m, b[m]) - rr(m, rf[m]) for m in ids])
        noise[k] = dict(n=len(ids), mean=round(float(dd.mean()), 4), n_moved=int((np.abs(dd) > 1e-12).sum()), ci_mol=SC.boot(dd, None),
                        note='今回の base − 過去の同系統の走り (rest・jnp_c1 は PROP-105 s1 の nb_inj、E180・MB は PROP-104 T0 の nb_inj + engine 1 inject)')
    res['rerun_noise'] = noise
    Ls = res['layers']
    have = {k: not Ls[k].get('missing') for k in Ls}
    harm = [k for k in ('MB32', 'E180_400', 'rest1172', 'jnp_c1') if have[k] and Ls[k]['n_moved'] >= 10 and Ls[k]['ci_mol'][1] < 0]
    L3 = dict(fired=harm, rest_mean=Ls['rest1172'].get('mean'), complete=all(have[k] for k in ('MB32', 'E180_400', 'rest1172', 'jnp_c1')))
    L3['pass'] = bool(L3['complete'] and not harm and L3['rest_mean'] >= LINES['rest_min'])
    L4 = dict(SE_E=LINES['SE_E'])
    if have['A'] and have['MB32'] and have['rest1172']:
        E = WE['c1'] * Ls['A']['mean'] + WE['MB32'] * Ls['MB32']['mean'] + WE['rest1172'] * Ls['rest1172']['mean']
        L4.update(E=round(E, 5), terms=dict(c1=Ls['A']['mean'], MB32=Ls['MB32']['mean'], rest1172=Ls['rest1172']['mean']), pass_=bool(E > -LINES['SE_E']))
        # 実測の SE (記述、amend の要確認): 各層の分子ごとの差の SD から
        L4['SE_E_measured'] = round(float(np.sqrt(sum((WE[k2] * Ls[k1]['sd'] / np.sqrt(Ls[k1]['n'])) ** 2
                                                       for k1, k2 in (('A', 'c1'), ('MB32', 'MB32'), ('rest1172', 'rest1172'))))), 5)
    else:
        L4.update(E=None, pass_=None, note="段 4' を回していない (A の post が無い) → L4 は決まらない")
    if have['A'] and Ls['A'].get('mean') is not None:
        e1 = json.load(open(os.path.join(EV, 'e1.json')))
        res['transfer_A'] = dict(dpost=Ls['A']['mean'], de1=e1['dA']['mean'], ratio=round(Ls['A']['mean'] / e1['dA']['mean'], 3) if e1['dA']['mean'] else None)
    e1 = json.load(open(os.path.join(EV, 'e1.json')))
    L1p, L2p = e1['L1']['pass'], e1['L2']['pass']
    if not L3['pass'] or L4.get('pass_') is False:
        verdict = 'rejected'
    elif L4.get('pass_') is None:
        verdict = 'tie'
    elif L1p and L2p:
        verdict = 'adopted'
    else:
        verdict = 'tie'
    res.update(L1=e1['L1'], L2=e1['L2'], L3=L3, L4=L4, verdict=verdict)
    _ev('judge.json', res)
    print('[p111 judge harm]', json.dumps(dict(layers={k: {kk: v.get(kk) for kk in ('n', 'base', 'new', 'mean', 'ci_mol', 'n_moved')} for k, v in Ls.items()},
                                               L3=L3, L4=L4, noise=noise, verdict=verdict), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True)
    a = ap.parse_args()
    dict(train=stage_train, comps=stage_comps, e1=stage_e1, jnpm=stage_jnpm, harm=stage_harm)[a.stage]()
