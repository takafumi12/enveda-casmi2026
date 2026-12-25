"""info-el-g0 (c1029-EL の gate 0、CPU だけ): δ′ の engine 1 の ranker の el の 5 列を自前の D の元素の頭で埋める価値があるか。

--stage pred (.venv_fwd、torch CPU、Ahmed の casmi = v4b の code):
    元素の頭の予測 el_pred (log1p の個数 10 元素、engine.py と同じ 0.5·(single の平均 + merged の平均)) を query ごとに 3 つの頭で:
      Djh   = data/processed/p103/s2/dft_v1/own_d_s11/dft_ema.pt (δ′ の ranker の行の D、J ∪ H の構造を学習から除いた版。fpnet6、v6_items)
      Dfull = casmi26-p103-own/p103_own_d_full.pt (δ′ の推論の D、全 train。fpnet6、v6_items)
      full1 = casmi26-fpnet-full1/fpnet_full1.pt (Ahmed の engine 1 の頭。fpnet、engine.py の items)
    集合: rows (queries_v1 の drop なし 3,469 query = δ′ の ranker の学習行の query) / mm2a (1,180) / mb116 (116) / jnp_c1 (250) / e180_400 (400)
    正解の元素の数 = 正解 SMILES の分子式 (rdkit CalcMolFormula → Ahmed の frag.formula_vec)。
    候補の分子式 → 10 元素の個数 (frag.formula_vec) を行と capture の全候補で (rank の段の el の式を engine.py とそろえるため)。
    full1 の parity: p100 eval/ahmed/mb116 の保存行の el_c・el_n・el_o・el_sum を、ここで計算した full1 の el_pred と候補の式から作り直して一致を見る。
    → data/processed/info_el_g0/pred.pkl (git 外)
--stage acc (.venv): 頭ごと・集合ごとの C・N・O の log1p の MAE と個数を当てた割合 (round(expm1) = 正解)、学習内・外の区分つき → evidence acc.json
--stage rank (.venv、rdkit 2026.3.3): δ′ の ranker の学習行 (P2 s11、141 列、el は 0) の el を Djh の el_pred で埋めて学び直す (seed 0-3・4-7)。
    対照 = el を 0 のまま seed 0-3 (= 配布の aa48ddfb、p111 idt_b で一致) と 4-7。capture (p111 の δ′ の推論、mm2a・jnp_c1) の el を
    Dfull (推論と同じ) と Djh (感度) で埋めて採点。list = p100_score.order_list (60 本、pool_v1 の知名度)、RR@25・RR@60 は casmi.metric の key。
    → evidence rank.json (集計だけ)、分子ごとの表は data/processed/info_el_g0/ (git 外)
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/info_el_g0.py --stage pred
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/info_el_g0.py --stage acc|rank
"""
import argparse, glob, json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
EV = os.path.join(ROOT, 'experiments/evidence/info-el-g0')
OUTD = os.path.join(MAIN, 'processed/info_el_g0')
AS = os.path.join(MAIN, 'processed/kaggle_assets')
AH = os.path.join(AS, 'casmi26-p071-assets/casmi26-v4b-models')
HEADS = {'Djh': os.path.join(MAIN, 'processed/p103/s2/dft_v1/own_d_s11/dft_ema.pt'),
         'Dfull': os.path.join(AS, 'casmi26-p103-own/p103_own_d_full.pt'),
         'full1': os.path.join(AS, 'casmi26-p071-assets/casmi26-fpnet-full1/fpnet_full1.pt')}
SHA = {'Djh': 'd958e2508d408a3f3680afbbb66cc4b1180a5fd21d355163428ece031ade62bc',
       'Dfull': '69d7ce7a3807d457980776785c451477d7f326f3538997d22a6315f8a2d5efd5'}
PANELS = {'mm2a': os.path.join(MAIN, 'processed/p110/panels/mm2a'), 'mb116': os.path.join(MAIN, 'processed/p033/panels/mb116'),
          'jnp_c1': os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp'), 'e180_400': os.path.join(MAIN, 'processed/p033/panels/e180_400')}
QPANELS = {'h': os.path.join(MAIN, 'processed/p096/panels/h'), 'j_e180': os.path.join(MAIN, 'processed/p096/panels/j_e180')}
QV1 = os.path.join(MAIN, 'processed/p103/s2/queries_v1.parquet')
ROWS = os.path.join(MAIN, 'processed/p103/s2/p2/rows_fn_s11/jh_own3d_fix/rows/rows')
CAP = os.path.join(MAIN, 'processed/p111/e1/dprime/{}/kroot/kaggle/working/p111_feats.pkl')
AHM_MB = os.path.join(MAIN, 'processed/p100/eval/ahmed/mb116')
EL5 = ['el_c', 'el_n', 'el_o', 'el_sum', 'el_rank']
CNO = {'C': 0, 'N': 2, 'O': 3}
NTH = int(os.environ.get('CASMI_MAX_WORKERS', '16'))


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def _rank_norm(x):   # == casmi/engine.py (v4b)
    o = np.argsort(-x, kind='stable'); r = np.empty(len(x)); r[o] = np.arange(len(x))
    return r / max(1, len(x) - 1)


def el5(E, ok, pred):
    """engine.py 385-393 と同じ: E (n, 10) = log1p(候補の個数)、式が読めない候補は 0 の行 (engine と同じ)。"""
    d = np.abs(E - pred[None, :])
    out = np.zeros((len(E), 5), np.float32)
    out[:, 0] = d[:, 0]; out[:, 1] = d[:, 2]; out[:, 2] = d[:, 3]; out[:, 3] = d.sum(1); out[:, 4] = _rank_norm(-d.sum(1))
    return out


# ------------------------------------------------------------------ pred (.venv_fwd)
def stage_pred(limit):
    sys.path.insert(0, os.path.join(AH, 'code')); sys.path.insert(1, os.path.join(AH, 'code', 'fe_v4'))
    import torch
    torch.set_num_threads(NTH)
    import casmi
    from casmi import chem, fpnet, fpnet6, frag
    from casmi.spectra import merge_spectra, clean_peaks
    import ctxlib
    from v1engine import v6_items
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    assert os.path.dirname(casmi.__file__).startswith(os.path.join(AH, 'code'))
    for k, s in SHA.items():
        assert sha256(HEADS[k]) == s, k
    banks = {'Djh': fpnet6.ModelBank([HEADS['Djh']], device='cpu'), 'Dfull': fpnet6.ModelBank([HEADS['Dfull']], device='cpu'),
             'full1': fpnet.ModelBank([HEADS['full1']], device='cpu')}
    res = type('Res', (), {})(); res.cfg = type('Cfg', (), dict(max_query_spectra=16))()

    def spectra_of(sub):   # == p100_rows.spectra_of
        out = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            out.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                            mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                            ce=float(ce_arr.mean()) if len(ce_arr) else np.nan, ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
        return out

    def items_engine(spectra):   # == casmi/engine.py 339-359 (fpnet、full1 の engine)
        items_s = []
        for s in spectra:
            pm, pi = fpnet.prep_peaks(s['mz'], s['it'], s['prec'])
            ce_ok = s['ce'] is not None and not np.isnan(s['ce'])
            items_s.append(dict(mz=pm, it=pi, prec=float(s['prec']), adduct_ix=chem.adduct_index(s['adduct']),
                                ce=float(s['ce']) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                                n_merged=min(int(s.get('ce_n', 1)), 8), mode=float(s['mode'])))
        items_m = []
        for md in (1, -1):
            grp = [s for s in spectra if s['mode'] == md]
            if not grp:
                continue
            mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp])
            prec = float(np.median([s['prec'] for s in grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ces = [s['ce'] for s in grp if s['ce'] is not None and not np.isnan(s['ce'])]
            adducts = [s['adduct'] for s in grp]
            ad = max(set(adducts), key=adducts.count)
            items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad), ce=float(np.mean(ces)) if ces else 0.0,
                                ce_known=1.0 if ces else 0.0, n_merged=min(sum(max(1, int(s.get('ce_n', 1))) for s in grp), 8),
                                mode=float(md)))
        return items_s, items_m

    def predict(spectra):
        prep = ctxlib.Resources.prepare(res, spectra)
        out = {}
        s6, m6 = v6_items(prep)
        for k in ('Djh', 'Dfull'):
            _, es = banks[k].logits_el(s6); _, em = banks[k].logits_el(m6)
            out[k] = (0.5 * (es.mean(0) + em.mean(0))).astype(np.float32)
        se, me = items_engine(prep)
        _, es = banks['full1'].logits_el(se); _, em = banks['full1'].logits_el(me)
        out['full1'] = (0.5 * (es.mean(0) + em.mean(0))).astype(np.float32)
        for k, v in out.items():
            assert v.shape == (10,) and np.isfinite(v).all() and np.abs(v).sum() > 0, (k, v)
        return out

    def tvec(smi):
        m = Chem.MolFromSmiles(smi)
        assert m is not None, smi
        v = frag.formula_vec(CalcMolFormula(m))
        return None if v is None else v.astype(np.int64)

    sets = {}
    Q = pd.read_parquet(QV1); Q = Q[Q['drop'] == ''].reset_index(drop=True)
    groups = {}
    for p, d in QPANELS.items():
        te = pd.read_parquet(os.path.join(d, 'test.parquet')); te['molecule_id'] = te.molecule_id.astype(str)
        want = set(Q.molecule_id[Q.panel == p])
        groups.update({m: g for m, g in te.groupby('molecule_id', sort=False) if m in want})
    sets['rows'] = (groups, dict(zip(Q.molecule_id, Q.truth_smiles)))
    for pn, d in PANELS.items():
        te = pd.read_parquet(os.path.join(d, 'test.parquet')); te['molecule_id'] = te.molecule_id.astype(str)
        tr = pd.read_parquet(os.path.join(d, 'truth.parquet')); tr['molecule_id'] = tr.molecule_id.astype(str)
        sets[pn] = (dict(list(te.groupby('molecule_id', sort=False))), dict(zip(tr.molecule_id, tr.smiles)))
    out = dict(pred={}, truth={}, n={})
    for sn, (G, T) in sets.items():
        t0 = time.time(); P = {k: {} for k in banks}; TV = {}
        mids = sorted(T) if not limit else sorted(T)[:limit]
        for i, m in enumerate(mids):
            assert m in G, (sn, m)
            o = predict(spectra_of(G[m].reset_index(drop=True)))
            for k, v in o.items():
                P[k][m] = v
            TV[m] = tvec(T[m])
            if i % 500 == 0:
                print(f'[pred] {sn} {i}/{len(mids)} {time.time() - t0:.0f}s', flush=True)
        out['pred'][sn] = P; out['truth'][sn] = TV; out['n'][sn] = len(mids)
        print(f'[pred] {sn} done n={len(mids)} {time.time() - t0:.0f}s', flush=True)
    # 候補の分子式 → 10 元素の個数 (行・capture・Ahmed の mb116 の保存行)
    forms = set()
    for fn in sorted(glob.glob(os.path.join(ROWS, 'c*of*.pkl'))):
        for r in pickle.load(open(fn, 'rb'))['rec'].values():
            forms.update(r['formula'])
    for pn in ('mm2a', 'jnp_c1'):
        for r in pickle.load(open(CAP.format(pn), 'rb'))['mol'].values():
            forms.update(r['formula'])
    AM = {}
    for fn in sorted(glob.glob(os.path.join(AHM_MB, 'c*of*.pkl'))):
        d = pickle.load(open(fn, 'rb')); pos = {c: i for i, c in enumerate(d['meta']['cols'])}
        for key, r in d['rec'].items():
            forms.update(r['formula'])
            AM[key] = dict(formula=list(r['formula']), el=r['M'][:, [pos[c] for c in EL5]].copy())
    FV = {}
    for f in forms:
        v = frag.formula_vec(f) if isinstance(f, str) else None
        FV[f] = None if v is None else v.astype(np.int64)
    out['fvec'] = FV
    # full1 の parity (Ahmed の mb116 の保存行の el を作り直す)
    par = dict(n_groups=0, n_cand=0, maxdiff=0.0, n_bad=0, tol=0.05, note='NB は GPU の autocast、ここは CPU fp32 (smoke 20 分子で群ごとの最大差の中央値 0.009)')
    if not limit:
        for (m, _c), r in AM.items():
            E = np.array([np.log1p(FV[f]) if FV.get(f) is not None else np.zeros(10) for f in r['formula']], np.float64)
            new = el5(E, None, out['pred']['mb116']['full1'][str(m)].astype(np.float64))
            dd = np.abs(new[:, :4] - r['el'][:, :4]).max() if len(new) else 0.0
            par['n_groups'] += 1; par['n_cand'] += len(new); par['maxdiff'] = max(par['maxdiff'], float(dd)); par['n_bad'] += int(dd > 0.05)
        print('[pred] full1 parity (mb116 の Ahmed の保存行)', par, flush=True)
    out['parity_full1'] = par
    os.makedirs(OUTD, exist_ok=True)
    pickle.dump(out, open(os.path.join(OUTD, 'pred.pkl' if not limit else 'pred_smoke.pkl'), 'wb'), protocol=4)


def load_pred():
    return pickle.load(open(os.path.join(OUTD, 'pred.pkl'), 'rb'))


def is_peptide(smi):   # == scripts/p110_g0.py
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return False
    return m.HasSubstructMatch(Chem.MolFromSmarts("[NX3][CX4][CX3](=O)[NX3][CX4][CX3](=O)"))


# ------------------------------------------------------------------ acc (.venv)
def stage_acc():
    P = load_pred()
    # 学習内・外 (構造): Djh は J ∪ H の構造を学習から除く (rows は全部学習外)。Dfull・full1 は全 train。
    #   rows (H ∪ J-e180) と jnp_c1・e180_400 = train の構造 (Dfull は学習内)、mm2a = 構造は train・spectrum は train 外、mb116 = 構造も train 外
    memb = {'rows': dict(Djh='外 (構造を除いた)', Dfull='内 (構造・spectrum)', full1='内 (構造・spectrum とみなす)'),
            'jnp_c1': dict(Djh='外 (J を除いた)', Dfull='内', full1='内'),
            'e180_400': dict(Djh='外 (J-e180 を除いた)', Dfull='内', full1='内'),
            'mm2a': dict(Djh='構造は内・spectrum 外 (J ∪ H 以外)', Dfull='構造は内・spectrum 外', full1='構造は内・spectrum 外'),
            'mb116': dict(Djh='外', Dfull='外', full1='外'),
            'mb116_nonpep': dict(Djh='外', Dfull='外', full1='外')}
    tr = pd.read_parquet(os.path.join(PANELS['mb116'], 'truth.parquet')); tr['molecule_id'] = tr.molecule_id.astype(str)
    nonpep = set(tr.molecule_id[[not is_peptide(s) for s in tr.smiles]])
    res = dict(n_mb116_nonpep=len(nonpep), sets={})
    sets = list(P['pred']) + ['mb116_nonpep']
    for sn in sets:
        src = 'mb116' if sn == 'mb116_nonpep' else sn
        T = P['truth'][src]
        mids = [m for m in sorted(T) if T[m] is not None and (sn != 'mb116_nonpep' or m in nonpep)]
        tv = np.array([T[m] for m in mids])
        o = dict(n=len(mids), n_truth_unparsed=int(sum(T[m] is None for m in T)))
        for h in ('Djh', 'Dfull', 'full1'):
            pr = np.array([P['pred'][src][h][m] for m in mids], np.float64)
            r = {}
            for e, j in CNO.items():
                err = np.abs(pr[:, j] - np.log1p(tv[:, j]))
                cnt = np.rint(np.expm1(np.clip(pr[:, j], 0, None)))
                r[e] = dict(mae_log1p=round(float(err.mean()), 4), exact=round(float((cnt == tv[:, j]).mean()), 4),
                            within1=round(float((np.abs(cnt - tv[:, j]) <= 1).mean()), 4),
                            bias_log1p=round(float((pr[:, j] - np.log1p(tv[:, j])).mean()), 4))
            r['mae_cno_mean'] = round(float(np.mean([r[e]['mae_log1p'] for e in CNO])), 4)
            r['memb'] = memb[sn][h]
            o[h] = r
        # 対の差 (分子ごとの CNO の MAE の差、full1 − D) の bootstrap
        def permol(h):
            pr = np.array([P['pred'][src][h][m] for m in mids], np.float64)
            return np.mean([np.abs(pr[:, j] - np.log1p(tv[:, j])) for j in CNO.values()], 0)
        rng = np.random.default_rng(0)
        for h in ('Djh', 'Dfull'):
            d = permol(h) - permol('full1')
            b = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
            o[f'{h}_minus_full1'] = dict(d=round(float(d.mean()), 4), ci=[round(float(np.quantile(b, .025)), 4), round(float(np.quantile(b, .975)), 4)],
                                        ratio=round(float(permol(h).mean() / permol('full1').mean()), 3))
        res['sets'][sn] = o
        print('[acc]', sn, json.dumps({h: o[h]['mae_cno_mean'] for h in ('Djh', 'Dfull', 'full1')}), flush=True)
    res['parity_full1'] = P['parity_full1']
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'acc.json'), 'w'), indent=1, ensure_ascii=False)


# ------------------------------------------------------------------ rank (.venv)
def stage_rank():
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
    import p111_score as SC
    import p111_train as PT1
    import p103_s2_p2rk as P2K
    import p100_train as PT
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    P = load_pred(); FV = P['fvec']
    mk = SC.mk_factory(); pop = SC.pop_v1()
    feats, params, rounds = PT1.rk_meta()
    assert len(feats) == 141 and all(e in feats for e in EL5)
    elj = [feats.index(e) for e in EL5]

    def Evec(forms):
        return np.array([np.log1p(FV[f]) if FV.get(f) is not None else np.zeros(10) for f in forms], np.float64)

    # 学習行 (P2 s11) を el あり (Djh) で作る。cur_rows と同じ読み方
    Q = pd.read_parquet(P2K.QV1); Q = Q[Q['drop'] == ''].reset_index(drop=True)
    Y, _ = pickle.load(open(os.path.join(P2K.P2, 'labels_own.pkl'), 'rb'))
    rec, met = P2K.F._rows(os.path.join(P2K.rows_dir('p2s11'), 'rows/rows'))
    assert all(m['dcol']['own_d_sha'] == SHA['Djh'] for m in met)
    cols = P2K.F._cols_own(met[0]['cols'])
    X0, y, g, k = PT.matrix(rec, Y, cols, feats, set(Q.molecule_id), ('c1', 'c2', 'c3'), 'd')
    assert len(k) == 6694 and not X0[:, elj].any()
    pos = {c: i for i, c in enumerate(cols)}
    n_unp = 0
    for (m, c), r in rec.items():
        if m not in P['pred']['rows']['Djh']:
            continue   # drop された query (matrix が外す)
        E = Evec(r['formula']); n_unp += int(sum(FV.get(f) is None for f in r['formula']))
        r['M'][:, [pos[e] for e in EL5]] = el5(E, None, P['pred']['rows']['Djh'][m].astype(np.float64))
    X1, y1, g1, k1 = PT.matrix(rec, Y, cols, feats, set(Q.molecule_id), ('c1', 'c2', 'c3'), 'd')
    assert k1 == k and (y1 == y).all() and X1[:, elj].any()
    other = [j for j in range(len(feats)) if j not in elj]
    assert np.array_equal(X1[:, other], X0[:, other])
    del rec
    gs = PT1.gsizes(g)
    rowinfo = dict(n_rows=int(len(y)), n_groups=len(k), n_cand_formula_unparsed=n_unp,
                   el_nonzero_frac={e: round(float((X1[:, j] != 0).mean()), 4) for e, j in zip(EL5, elj)})
    print('[rank] rows', rowinfo, flush=True)
    os.makedirs(OUTD, exist_ok=True)
    RKS = {}
    for name, X, seeds in (('base03', None, None), ('base47', X0, (4, 5, 6, 7)), ('el03', X1, (0, 1, 2, 3)), ('el47', X1, (4, 5, 6, 7))):
        cache = os.path.join(OUTD, f'rk_{name}.pkl')
        if name == 'base03':
            RKS[name] = SC.ranker(); continue
        if os.path.exists(cache):
            import lightgbm as lgb
            RKS[name] = (feats, [lgb.Booster(model_str=s) for s in pickle.load(open(cache, 'rb'))]); continue
        t0 = time.time()
        RKS[name] = PT1.fit(X, y, gs, feats, params, rounds, seeds)
        pickle.dump([b.model_to_string() for b in RKS[name][1]], open(cache, 'wb'))
        print('[rank] fit', name, round(time.time() - t0), 's', flush=True)
    import lightgbm as lgb  # noqa: F401
    gain = {}
    for name in ('el03', 'el47'):
        gg = np.mean([b.feature_importance('gain') for b in RKS[name][1]], 0); gg = gg / gg.sum()
        gain[name] = {e: round(float(gg[j]), 5) for e, j in zip(EL5, elj)}
        gain[name]['el_total'] = round(float(gg[elj].sum()), 5)
    del X0, X1
    # 採点 (capture の el を Dfull / Djh で埋める)
    lay = pd.read_parquet(os.path.join(SC.P110, 'mm2a_layers.parquet')).set_index('molecule_id')
    per = []
    for pn in ('mm2a', 'jnp_c1'):
        d = SC.feats111(pn)
        if pn == 'mm2a':
            truth = pd.read_parquet(os.path.join(SC.P110, 'panels/mm2a/truth.parquet'))
        else:
            truth = pd.read_parquet(os.path.join(PANELS['jnp_c1'], 'truth.parquet'))
        tk = {str(m): kk for m, kk in zip(truth.molecule_id, truth.key)}
        cpos = {c: i for i, c in enumerate(d['cols'])}
        ec = [cpos[e] for e in EL5]
        for m, t in tk.items():
            r = d['mol'].get(m)
            row = dict(panel=pn, mid=m)
            if r is None:
                for a in ('base03', 'base47', 'el03_Dfull', 'el47_Dfull', 'el03_Djh', 'el47_Djh'):
                    row[f'{a}_rr25'] = 0.0; row[f'{a}_rr60'] = 0.0
                per.append(row); continue
            assert not r['M'][:, ec].any()
            E = Evec(r['formula'])
            Mf = {}
            for h in ('Dfull', 'Djh'):
                M = r['M'].copy(); M[:, ec] = el5(E, None, P['pred'][pn][h][m].astype(np.float64)); Mf[h] = M
            for a in ('base03', 'base47', 'el03_Dfull', 'el47_Dfull', 'el03_Djh', 'el47_Djh'):
                rk = a.split('_')[0]; M = r['M'] if rk.startswith('base') else Mf[a.split('_')[1]]
                sc = SC.predict(M, d['cols'], RKS[rk])
                if a == 'base03':
                    assert np.abs(sc - r['score']).max() < 1e-6, (pn, m)
                idx, _, _ = SC.order_list(sc, r, pop)
                smis = [r['smiles'][i] for i in idx]
                row[f'{a}_rr25'] = SC.rr(smis, t, mk, 25); row[f'{a}_rr60'] = SC.rr(smis, t, mk, 60)
            per.append(row)
        print('[rank] scored', pn, len(tk), flush=True)
    R = pd.DataFrame(per)
    R.to_parquet(os.path.join(OUTD, 'rank_per_molecule.parquet'), index=False)
    res = dict(rows=rowinfo, gain=gain, panels={})
    for pn in ('mm2a', 'jnp_c1'):
        S = R[R.panel == pn].set_index('mid')
        cl = lay.reindex(S.index)['cluster'].values if pn == 'mm2a' else None
        o = dict(n_mol=len(S))
        for met in ('rr25', 'rr60'):
            mm = {a: round(float(S[f'{a}_{met}'].mean()), 5) for a in ('base03', 'base47', 'el03_Dfull', 'el47_Dfull', 'el03_Djh', 'el47_Djh')}
            pairs = {}
            def pr(dv):
                return dict(d=round(float(dv.mean()), 5), ci=SC.boot(dv, cl), up=int((dv > 1e-12).sum()), down=int((dv < -1e-12).sum()))
            b03, b47 = S[f'base03_{met}'].values, S[f'base47_{met}'].values
            for h in ('Dfull', 'Djh'):
                e03, e47 = S[f'el03_{h}_{met}'].values, S[f'el47_{h}_{met}'].values
                pairs[f'el_{h}_minus_base (seed 組の平均)'] = pr(0.5 * ((e03 - b03) + (e47 - b47)))
                pairs[f'el03_{h}-base03'] = pr(e03 - b03); pairs[f'el47_{h}-base47'] = pr(e47 - b47)
                pairs[f'floor_el47_{h}-el03_{h}'] = pr(e47 - e03)
            pairs['floor_base47-base03'] = pr(b47 - b03)
            o[met] = dict(mrr=mm, pairs=pairs)
        res['panels'][pn] = o
        print('[rank]', pn, json.dumps(o['rr25']['pairs'], ensure_ascii=False)[:600], flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'rank.json'), 'w'), indent=1, ensure_ascii=False, default=float)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['pred', 'acc', 'rank'])
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    {'pred': lambda: stage_pred(a.limit), 'acc': stage_acc, 'rank': stage_rank}[a.stage]()
