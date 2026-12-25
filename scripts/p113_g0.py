"""PROP-113 段 2 (p113-g0): 学習済みの XEnc (seed 0) で MM2-A の異性体の事象を採点し、止める線 S0・S0b・S0′ を読む。
読み方は p113-rule (rules_sha256 e3191f9d…ced2)・p113-rule-amend のまま。この script の定義は A の XS を開く前に commit する。

--stage cands (.venv、CPU): 採点する (spectrum の分子, SMILES) の表を作る
    - MM2-A 1,180 分子ごとに: 正解の SMILES + c19 の入力 (base の再生 id2 の c19rec の fin) の全文字列 + e1・post の事象の異性体 (per_event の iso_smiles)
      (c19 の候補は段 3a の再生にも使う)
    - 構造だけの腕: e1・post の事象ごとに、正解と同じ CalcMolFormula の別の MM2-A 分子 (その正解の key が対の 2 構造のどちらでもない) を
      乱数 (seed 113) で 1 つ選び (同じ CalcMolFormula が無ければ同じ組成 = 重原子の数、事象の定義の p085_score.comp)、その spectrum で対の 2 構造を採点する。該当の分子が無い事象は構造だけの腕から外す (数を記録)
--stage xs (.venv_gpu、GPU): 上の表を XEnc で採点 (spectrum ごとの点の平均 = m4、p113_xenc_train.score_groups)。graph の失敗は記録
    (正解・事象の異性体の失敗は assert)、peak 0 は pack_spec の assert
--stage read (.venv、CPU): 量と線
    - acc_g (S0 の量) = Dp_mm2a の e1 の事象 353 のうち **正解と異性体が両方 train 構造** の層: 1[XS(正解) > XS(異性体)] (同点 0.5) の平均。
      95% CI = 兄弟の塊 (p110 e1_per_molecule の cluster) の bootstrap 2,000 回の百分位。全 353 も記述
    - ICE と同じ対: e1 の事象のうち ICE_t・ICE_i が両方有限の対で XS と ICE の paired 2×2 (記述)
    - acc_h (害の側) = base の c19 の後 (c19rec の fout) で正解が群 (正解と同じ CalcMolFormula の文字列) の 1 位の分子: 正解 vs 群の他の構造
      (key ごとに 1 本) の対の acc を分子で平均、分子の平均を塊の bootstrap。= 地図の a_h と同じ量
    - acc_g_grp (記述) = 得の側 (正解が群の 1 位でない) の同じ量 = 地図の a_g と同じ量
    - post の事象 219 の acc (記述)
    - S0  : acc_g の 95% CI の上端 < 0.70 → 閉じる
    - S0b : acc_g − acc_struct (両方 train 構造の層で、構造だけの腕のある事象、paired、塊の bootstrap) の 95% CI の上端 < 0.05 → 閉じる
    - S0′ : map_grid.csv の ALL・λ 1.0 の (a_g, a_h) の点を線形補間 (Delaunay、scipy LinearNDInterpolator) し、
            Δ_A(acc_g の上端, acc_h の上端) < +0.004 → 閉じる。主 = acc_g は S0 の量。記述 = acc_g_grp で換算した値、点推定で換算した値
出力: experiments/evidence/p113-g0/g0.json (集計だけ)。分子ごとの表と XS は data/processed/p113/g0/ (git 外)
usage:
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p113_g0.py --stage cands
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_gpu/bin/python scripts/p113_g0.py --stage xs --tag s0
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p113_g0.py --stage read --tag s0
"""
import argparse, json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p113_common as CM  # noqa: E402

G0 = os.path.join(CM.OUT, 'g0')
OUT_EV = os.path.join(CM.EV, 'p113-g0')
XD = os.path.join(CM.OUT, 'xenc')
MM2A = os.path.join(CM.PR, 'p110/panels/mm2a')
REPLAY_TAG = 'id2'
NB = 2000
WORKERS = int(os.environ.get('CASMI_MAX_WORKERS', '8'))


def _formula(s):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return CalcMolFormula(m) if m is not None else None


def pmap(f, xs, cs=64):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(WORKERS) as ex:
        return dict(zip(xs, ex.map(f, xs, chunksize=cs)))


def c19recs():
    rec, side = {}, {}
    for sp in CM.LAYERS['mm2a']:
        d = pickle.load(open(os.path.join(CM.OUT, 'replay', sp, REPLAY_TAG, 'c19rec.pkl'), 'rb'))
        rec.update(d['rec']); side.update(d['side'])
    keys = {}
    for sp in CM.LAYERS['mm2a']:
        keys.update(pickle.load(open(os.path.join(CM.OUT, 'keys', f'{sp}.pkl'), 'rb')))
    return rec, side, keys


# ---------------------------------------------------------------- cands
def stage_cands():
    os.makedirs(G0, exist_ok=True)
    t = pd.read_parquet(CM.TRUTH_MM2A); t['molecule_id'] = t.molecule_id.astype(str)
    T = dict(zip(t.molecule_id, zip(t.key, t.smiles)))
    rec, side, keys = c19recs()
    assert len(rec) == len(t) == 1180, (len(rec), len(t))
    P = pd.read_parquet(os.path.join(CM.PR, 'info_isodisc/per_event.parquet'))
    E = P[(P.case == 'Dp_mm2a')].copy()
    assert set(E.stage) == {'e1', 'post'} and (E.stage == 'e1').sum() == 353 and (E.stage == 'post').sum() == 219
    assert E.iso_smiles.notna().all() and E.iso_key.notna().all()
    strs = sorted({s for v in rec.values() for s in v[0]} | set(t.smiles) | set(E.iso_smiles))
    F = pmap(_formula, strs)
    rows = []
    for m in t.molecule_id:
        ss = list(dict.fromkeys([T[m][1]] + list(rec[m][0]) + list(E[E.molecule_id == m].iso_smiles)))
        rows += [(m, m, s, 'own') for s in ss]
    # 構造だけの腕
    import p085_score as S85
    Cp = pmap(S85.comp, sorted(set(t.smiles)))
    t['formula'] = t.smiles.map(F); t['comp'] = t.smiles.map(Cp)
    by_f = t.groupby('formula').molecule_id.apply(list).to_dict()
    by_c = t.groupby('comp').molecule_id.apply(list).to_dict()
    rng = np.random.default_rng(113)
    sw = []
    for r in E.itertuples():
        m = str(r.molecule_id); tk, ts = T[m]
        ok = lambda x: x != m and T[x][0] not in (tk, r.iso_key)
        cand, how = [x for x in by_f.get(F[ts], []) if ok(x)], 'formula'
        if not cand:      # 同じ CalcMolFormula が無ければ同じ組成 (重原子の数、p085_score.comp = 事象の定義の組成)
            cand, how = [x for x in by_c.get(Cp[ts], []) if ok(x)], 'comp'
        if not cand:
            sw.append((r.stage, m, None, None)); continue
        x = cand[int(rng.integers(len(cand)))]
        sw.append((r.stage, m, x, how))
        rows += [(m, x, ts, 'swap'), (m, x, r.iso_smiles, 'swap')]
    C = pd.DataFrame(rows, columns=['molecule_id', 'spec_mid', 'smiles', 'role']).drop_duplicates(['spec_mid', 'smiles'])
    C['formula'] = C.smiles.map(F)
    SW = pd.DataFrame(sw, columns=['stage', 'molecule_id', 'swap_mid', 'how'])
    C.to_parquet(os.path.join(G0, 'cands.parquet'), index=False)
    SW.to_parquet(os.path.join(G0, 'swap.parquet'), index=False)
    out = dict(n_rows=int(len(C)), n_smiles=int(C.smiles.nunique()), n_spec_mid=int(C.spec_mid.nunique()),
               swap={st: dict(n=int((SW.stage == st).sum()), with_swap=int(((SW.stage == st) & SW.swap_mid.notna()).sum()),
                       by_formula=int(((SW.stage == st) & (SW.how == 'formula')).sum())) for st in ('e1', 'post')})
    print('[p113 g0] cands', out, flush=True)
    return out


# ---------------------------------------------------------------- xs (GPU)
def _feat(s):
    from casmi.xenc_own import featurize_smiles
    try:
        return featurize_smiles(s)
    except Exception:
        return None


class _NZ(dict):
    @property
    def files(self):
        return list(self.keys())


def stage_xs(tag, ckpt=None, fp32=False):
    import torch
    import casmi.xenc_own as XO
    from p113_xenc_prep import pack_mols, pack_spec, spec_row
    from p113_xenc_train import score_groups
    assert os.path.dirname(XO.__file__) == os.path.join(ROOT, 'src', 'casmi')
    C = pd.read_parquet(os.path.join(G0, 'cands.parquet'))
    sm = sorted(C.smiles.unique())
    Fd = pmap(_feat, sm, 64)
    ok = [s for s in sm if Fd[s] is not None]
    fail = sorted(set(sm) - set(ok))
    imp = set(C[C.role == 'swap'].smiles) | set(pd.read_parquet(CM.TRUTH_MM2A).smiles)
    bad_imp = [s for s in fail if s in imp]
    assert not bad_imp, f'正解・事象の異性体の graph が作れない: {bad_imp[:5]}'
    mi = {s: i for i, s in enumerate(ok)}
    mols = pack_mols([Fd[s] for s in ok])
    te = pd.read_parquet(os.path.join(MM2A, 'test.parquet')); te['molecule_id'] = te.molecule_id.astype(str)
    te = te.reset_index(drop=True)
    vrows = [spec_row(a, b, c, d, e, f, g) for a, b, c, d, e, f, g in zip(te.ms2_mzs, te.ms2_normalized_intensities, te.precursor_mz, te.adduct,
                                                                         te.ionization_mode, te.instrument_type, te.collision_energy_ev)]
    spec = pack_spec(vrows)
    srows = te.groupby('molecule_id').apply(lambda x: list(x.index)).to_dict()
    st = XO.Store(_NZ(mols), _NZ(spec))     # Store は npz の .files を使うので dict を包む
    ck = torch.load(os.path.join(XD, f'run_{ckpt or tag}', 'ckpt_best.pt'), map_location='cpu')
    model = XO.build_model(); model.load_state_dict(ck['state']); model.to('cuda')
    Cg = C[C.smiles.isin(mi)]
    groups, gid = [], []
    for sm_mid, x in Cg.groupby('spec_mid'):
        groups.append((srows[sm_mid], [mi[s] for s in x.smiles])); gid.append((sm_mid, list(x.smiles)))
    S = score_groups(model, st, groups, 'cuda', amp=not fp32)
    out = []
    for (sm_mid, ss), sc in zip(gid, S):
        out += [(sm_mid, s, float(v)) for s, v in zip(ss, sc)]
    X = pd.DataFrame(out, columns=['spec_mid', 'smiles', 'xs'])
    print(f'[p113 g0] groups {len(groups)} rows {len(X)} dtype {X['xs'].dtype}', flush=True)
    od = os.path.join(G0, tag); os.makedirs(od, exist_ok=True)
    X.to_pickle(os.path.join(od, 'xs_raw.pkl'))
    X['xs'] = X['xs'].astype(float)
    assert np.isfinite(X['xs']).all() and X['xs'].std() > 0, 'XS が NaN か定数'
    X.to_parquet(os.path.join(od, 'xs_mm2a.parquet'), index=False)
    res = dict(tag=tag, ckpt=ckpt or tag, fp32=fp32, ckpt_epoch=int(ck['epoch']), ckpt_val=ck['val'], n_smiles=len(sm), n_graph_fail=len(fail), graph_fail_frac=round(len(fail) / len(sm), 4),
               n_scored=int(len(X)), n_spec=int(len(te)), xs_sd=round(float(X['xs'].std()), 4))
    print('[p113 g0] xs', res, flush=True)
    return res


# ---------------------------------------------------------------- read
def clusters():
    P1 = pd.read_parquet(os.path.join(CM.PR, 'p110/e1_per_molecule.parquet'))
    P1 = P1[P1.panel == 'mm2a']
    return dict(zip(P1.molecule_id.astype(str), P1.cluster))


def boot(vals, groups, seed=113, paired=None):
    """塊の bootstrap の平均の 95% 百分位 (vals: 単位ごとの値、groups: 単位ごとの塊)"""
    v = np.asarray(vals, float); g = np.asarray(groups)
    u, inv = np.unique(g, return_inverse=True)
    s = np.bincount(inv, weights=v, minlength=len(u)); c = np.bincount(inv, minlength=len(u)).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(u), (NB, len(u)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return dict(n=int(len(v)), n_cluster=int(len(u)), mean=round(float(v.mean()), 4), lo=round(float(np.percentile(bs, 2.5)), 4),
                hi=round(float(np.percentile(bs, 97.5)), 4), se=round(float(bs.std(ddof=1)), 4))


def cmp(a, b):
    return 1.0 if a > b else 0.5 if a == b else 0.0


def interp_map():
    from scipy.interpolate import LinearNDInterpolator
    M = pd.read_csv(os.path.join(CM.EV, 'p113-g0pre/map_grid.csv'))
    M = M[(M.br == 'ALL') & (M.lam == 1.0)]
    f = LinearNDInterpolator(M[['a_g', 'a_h']].values, M.d_mm2a.values)
    fn = LinearNDInterpolator(M[['a_g', 'a_h']].values, M.d_novel.values)

    def g(ag, ah, fun=f):
        ag = float(np.clip(ag, 0.5, 1.0)); ah = float(np.clip(ah, 0.5, 1.0))
        v = fun(ag, ah)
        v = float(np.asarray(v).ravel()[0])
        if not np.isfinite(v):      # 凸包の外 (例: a_g 0.95・a_h 0.6) は最も近い格子の点
            d = (M.a_g - ag) ** 2 + (M.a_h - ah) ** 2
            v = float((M.d_mm2a if fun is f else M.d_novel).iloc[int(np.argmin(d.values))])
        return round(v, 4)
    return g, (lambda ag, ah: g(ag, ah, fn)), M


def stage_read(tag):
    from rdkit import Chem  # noqa: F401  (rdkit の版の確認)
    import rdkit
    assert rdkit.__version__ == '2026.03.3', rdkit.__version__
    X = pd.read_parquet(os.path.join(G0, tag, 'xs_mm2a.parquet'))
    XS = {(a, b): v for a, b, v in zip(X.spec_mid, X.smiles, X['xs'])}
    t = pd.read_parquet(CM.TRUTH_MM2A); t['molecule_id'] = t.molecule_id.astype(str)
    T = dict(zip(t.molecule_id, zip(t.key, t.smiles)))
    trainK = set(pd.read_parquet(os.path.join(CM.OUT, 'train_struct_formula.parquet')).index)
    cl = clusters()
    P = pd.read_parquet(os.path.join(CM.PR, 'info_isodisc/per_event.parquet'))
    E = P[P.case == 'Dp_mm2a'].copy(); E['molecule_id'] = E.molecule_id.astype(str)
    SW = pd.read_parquet(os.path.join(G0, 'swap.parquet'))
    SWd = {(a, b): c for a, b, c in zip(SW.stage, SW.molecule_id, SW.swap_mid)}
    E['xs_t'] = [XS[(m, T[m][1])] for m in E.molecule_id]
    E['xs_i'] = [XS[(m, s)] for m, s in zip(E.molecule_id, E.iso_smiles)]
    E['acc'] = [cmp(a, b) for a, b in zip(E.xs_t, E.xs_i)]
    E['both_train'] = [T[m][0] in trainK and k in trainK for m, k in zip(E.molecule_id, E.iso_key)]
    E['swap'] = [SWd.get((s, m)) for s, m in zip(E.stage, E.molecule_id)]
    E['acc_struct'] = [cmp(XS[(w, T[m][1])], XS[(w, s)]) if isinstance(w, str) else np.nan for m, s, w in zip(E.molecule_id, E.iso_smiles, E.swap)]
    E['cl'] = E.molecule_id.map(cl)
    assert E.cl.notna().all()
    out = dict(tag=tag, rules='p113-rule (e3191f9d…ced2) + p113-rule-amend', replay_tag=REPLAY_TAG)
    e1 = E[E.stage == 'e1']; po = E[E.stage == 'post']
    L = e1[e1.both_train]
    out['acc_g'] = boot(L.acc, L.cl)
    out['acc_g_all353'] = boot(e1.acc, e1.cl)
    out['acc_g_iso_not_train'] = boot(e1[~e1.both_train].acc, e1[~e1.both_train].cl) if (~e1.both_train).any() else None
    out['acc_post219'] = boot(po.acc, po.cl)
    out['acc_post_both_train'] = boot(po[po.both_train].acc, po[po.both_train].cl)
    out['n_tie_xs_e1'] = int((e1.acc == 0.5).sum())
    # 構造だけの腕
    Ls = L[L.acc_struct.notna()]
    out['struct'] = dict(n_layer=int(len(L)), n_with_swap=int(len(Ls)), acc_g_sub=boot(Ls.acc, Ls.cl), acc_struct=boot(Ls.acc_struct, Ls.cl),
                         diff=boot(Ls.acc - Ls.acc_struct, Ls.cl))
    es = e1[e1.acc_struct.notna()]
    out['struct_all353'] = dict(n=int(len(es)), diff=boot(es.acc - es.acc_struct, es.cl), acc_struct=boot(es.acc_struct, es.cl))
    # ICE と同じ対
    I = e1[np.isfinite(e1.ICE_t) & np.isfinite(e1.ICE_i)].copy()
    I['ice'] = [cmp(a, b) for a, b in zip(I.ICE_t, I.ICE_i)]
    xw, iw = I.acc == 1, I.ice == 1
    out['ice_pairs'] = dict(n=int(len(I)), acc_xs=round(float(I.acc.mean()), 4), acc_ice=round(float(I.ice.mean()), 4),
                            both_right=int((xw & iw).sum()), xs_only=int((xw & ~iw).sum()), ice_only=int((~xw & iw).sum()), both_wrong=int((~xw & ~iw).sum()),
                            ties_xs=int((I.acc == 0.5).sum()), ties_ice=int((I.ice == 0.5).sum()), diff=boot(I.acc - I.ice, I.cl))
    # 群の側 (c19 の後の群、地図の a と同じ量)
    rec, side, keys = c19recs()
    F = pmap(_formula, sorted({s for v in rec.values() for s in v[1]} | set(t.smiles)))
    gr = []
    for m, (fin, fout, br) in rec.items():
        sd = side[m]
        if sd not in ('gain', 'harm'):
            continue
        kk = keys[m]; tk = kk['tk']
        tf = F[T[m][1]]
        ts = [q for q in fout if kk['K'].get(q) == tk]
        f = F[ts[0]]
        mem = {}
        for q in fout:
            if F[q] == f and kk['K'].get(q) != tk and kk['K'].get(q) is not None:
                mem.setdefault(kk['K'][q], q)
        xt = XS[(m, ts[0])]
        ac = [cmp(xt, XS[(m, q)]) for q in mem.values()]
        assert ac, m
        gr.append(dict(molecule_id=m, side=sd, br=br, gsz=len(mem) + 1, acc=float(np.mean(ac)), top1=float(all(a == 1 for a in ac)),
                       same_formula_truth=bool(f == tf), cl=cl[m]))
    Gd = pd.DataFrame(gr)
    Gd.to_parquet(os.path.join(G0, tag, 'groups_acc.parquet'), index=False)
    for sd in ('harm', 'gain'):
        x = Gd[Gd.side == sd]
        out[f'acc_{"h" if sd == "harm" else "g_grp"}'] = boot(x.acc, x.cl)
        out[f'by_gsz_{sd}'] = {g: boot(y.acc, y.cl) for g, y in x.groupby(np.where(x.gsz == 2, '2', '3+'))}
        out[f'by_br_{sd}'] = {b: boot(y.acc, y.cl) for b, y in x.groupby('br') if len(y) >= 5}
    # 線
    f, fn, M = interp_map()
    ag, ah = out['acc_g'], out['acc_h']
    out['S0'] = dict(hi=ag['hi'], line=0.70, fire=bool(ag['hi'] < 0.70))
    out['S0b'] = dict(hi=out['struct']['diff']['hi'], line=0.05, fire=bool(out['struct']['diff']['hi'] < 0.05))
    d_hi = f(ag['hi'], ah['hi'])
    out['S0p'] = dict(a_g_hi=ag['hi'], a_h_hi=ah['hi'], d_A_hi=d_hi, line=0.004, fire=bool(d_hi < 0.004),
                      d_A_point=f(ag['mean'], ah['mean']), d_A_lo=f(ag['lo'], ah['lo']),
                      d_novel_point=fn(ag['mean'], ah['mean']),
                      alt_grp=dict(note='記述: a_g を c19 の群の得の側の量 (地図と同じ定義) で換算', d_A_hi=f(out['acc_g_grp']['hi'], ah['hi']),
                                   d_A_point=f(out['acc_g_grp']['mean'], ah['mean'])))
    out['stop'] = any(out[k]['fire'] for k in ('S0', 'S0b', 'S0p'))
    E.drop(columns=[c for c in E.columns if c.endswith('_cmp')]).to_parquet(os.path.join(G0, tag, 'events_acc.parquet'), index=False)
    print('[p113 g0] read', json.dumps({k: out[k] for k in ('acc_g', 'acc_h', 'acc_g_grp', 'S0', 'S0b', 'S0p', 'stop')}, ensure_ascii=False), flush=True)
    return out


def stage_desc(tag):
    """記述 (線にしない、A を読んだ後に足した): 群の対を「競う側が train 構造か」「base の c19 の後で群の中の最上位の競う側か」で層別"""
    X = pd.read_parquet(os.path.join(G0, tag, 'xs_mm2a.parquet'))
    XS = {(a, b): v for a, b, v in zip(X.spec_mid, X.smiles, X['xs'])}
    t = pd.read_parquet(CM.TRUTH_MM2A); t['molecule_id'] = t.molecule_id.astype(str)
    T = dict(zip(t.molecule_id, zip(t.key, t.smiles)))
    trainK = set(pd.read_parquet(os.path.join(CM.OUT, 'train_struct_formula.parquet')).index)
    cl = clusters()
    rec, side, keys = c19recs()
    F = pmap(_formula, sorted({s for v in rec.values() for s in v[1]}))
    rows = []
    for m, (fin, fout, br) in rec.items():
        sd = side[m]
        if sd not in ('gain', 'harm'):
            continue
        kk = keys[m]; tk = kk['tk']
        ts = [q for q in fout if kk['K'].get(q) == tk][0]
        mem = {}
        for q in fout:
            if F[q] == F[ts] and kk['K'].get(q) != tk and kk['K'].get(q) is not None:
                mem.setdefault(kk['K'][q], q)
        for j, (k, q) in enumerate(mem.items()):
            rows.append(dict(molecule_id=m, side=sd, top=j == 0, comp_train=k in trainK, acc=cmp(XS[(m, ts)], XS[(m, q)]), cl=cl[m]))
    D = pd.DataFrame(rows)
    out = {}
    for (sd, top, tr), x in D.groupby(['side', 'top', 'comp_train']):
        g = x.groupby('molecule_id').agg(acc=('acc', 'mean'), cl=('cl', 'first'))
        out[f'{sd}|{"top" if top else "rest"}|{"train" if tr else "not_train"}'] = boot(g.acc, g.cl)
    for (sd, top), x in D.groupby(['side', 'top']):
        g = x.groupby('molecule_id').agg(acc=('acc', 'mean'), cl=('cl', 'first'))
        out[f'{sd}|{"top" if top else "rest"}|all'] = boot(g.acc, g.cl)
    out['note'] = 'top = base の c19 の後の群で正解を除いた最上位の構造 (得の側では正解の上にいる 1 位、害の側では 2 位)。分子ごとの平均を塊の bootstrap'
    print('[p113 g0] desc', json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--tag', default='s0')
    ap.add_argument('--ckpt', default=None, help='学習の run の tag (既定 = --tag)')
    ap.add_argument('--fp32', action='store_true', help='autocast を外す (段階 ③ の計器の検査、--tag s0fp32 --ckpt s0)')
    a = ap.parse_args()
    os.makedirs(OUT_EV, exist_ok=True)
    if a.stage == 'cands':
        res, fn = stage_cands(), 'g0_cands.json'
    elif a.stage == 'xs':
        res, fn = stage_xs(a.tag, a.ckpt, a.fp32), f'g0_xs_{a.tag}.json'
    elif a.stage == 'desc':
        res, fn = stage_desc(a.tag), f'g0_desc_{a.tag}.json'
    else:
        res, fn = stage_read(a.tag), f'g0_{a.tag}.json'
    json.dump(res, open(os.path.join(OUT_EV, fn), 'w'), ensure_ascii=False, indent=1, default=str)
    print(f'[p113 g0] {a.stage} DONE', flush=True)


if __name__ == '__main__':
    main()
