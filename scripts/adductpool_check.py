"""候補 c1118-ADDUCTPOOL の起案の前の確かめ (adductpool-check、2026-11-18、記述、読むだけ・学び直しなし・GPU なし)。

問い: E180 で [M+H]+ の spectrum が無い分子は正解が候補の窓に入らない (p152-s0-c3diag で 0.90)。どの段で落ちるのか、付加イオンの種類ごとの差、
test に近い enveda-np-examples の付加イオンの構成、伸びしろの上限 [仮定] を数える。

段の定義 (分子ごと、正解の一致はすべて key で):
  母集団 A = p117_feat の候補の表 (p134/feat117/<lane>.jsonl・a_out): PubChem の質量窓 ±10 ppm → 部分 f·z の上位 5,000 ∪ 知名度 200
             → fz の順に key 1,000 個まで (KEY_CAP) ∪ pool・e2 の DB・library の参照の構造 (質量窓)。
             手元の表は cap の後でも正解の骨格の PubChem の entry を残す (正解の位置を知るため) ので、A に居るの判定は
             truth_in_cand かつ (r_fz が cap の内 または 正解の源が pool・e2・library) とする (cap の外の正解は本番の A に居ない)
  窓 = A の頭 (H′ の A_a) の上位 n_B = C に渡す候補 = p136/feat_r の行。正解の旗は casmi.metric の key (p133 lanes_ymk、FX.fe_lane の y)
  最終の答え = δ_R+守り。E180 は本番の C (NP_full@R、seed 7〜77 の 8 本の平均、θ = p136-s3/s3_5.json の q50 2.2415、守りの相手 R_m)。
             EV1 は NP_full が np-examples の 241 構造を学んでいるので交差の 10 本 (NPX@R、測る版) を FX.combine で 1 本に
             (p136-s3/s3_4.json の per_mol の R 列と全分子で一致を assert)
  段: a1 = 正解が候補の表に居ない (PubChem の前選別か DB に無い)、a2 = 候補の表に居るが key の cap の外、
      b = A に居るが窓に入らない、c25 = 窓に入り 2〜25 位、cx = 窓に入るが 25 位の外、d = 1 位
付加イオンの層 (分子の spectrum の付加イオンの集合): MH = [M+H]+ あり / pos = [M+H]+ 無し・他の正イオンあり (負イオンとの混在を含む) /
  neg = 負イオンだけ。ctx_lay (0 / 2 / 1) と一致を assert
出力: experiments/evidence/adductpool-check-2026-11-18/check.json (集計だけ)、分子ごとの表 data/processed/adductpool_check/mols.parquet (git 外)
usage: PYTHONHASHSEED=0 PYTHONPATH=src CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/adductpool_check.py [--stage-mech2]
  --stage-mech2: 仕組みの補い (Enveda-180 の公開 mgf の注釈の構成と説明された強度、[M+NH4]+ の [M+H]+ の断片) → mech2.json
"""
import json, os, pickle, sys, time
from collections import Counter

os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for p in ('scripts/p136', 'scripts/p134', 'scripts', 'src'):
    sys.path.insert(0, os.path.join(ROOT, p))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_xr as XR  # noqa: E402
from casmi import metric  # noqa: E402

FX, S2 = XR.FX, XR.S2
MAIN = XR.MAIN
PR = os.path.join(MAIN, 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/adductpool-check-2026-11-18')
OUTD = os.path.join(PR, 'adductpool_check')
ARMS_R = os.path.join(PR, 'p136/fit_xr/R/arms')
E180_LANES = ('e180_400', 'e180_rest1172')
TEST_PQ = {'e180_400': os.path.join(PR, 'p112/runs/9c/e180_400/kroot/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'),
           'e180_rest1172': os.path.join(PR, 'p033/panels/e180_rest1172/test.parquet'),
           'ev1': os.path.join(PR, 'p134/panels/ev1/test.parquet')}
SEEDS8 = [7, 17, 27, 37, 47, 57, 67, 77]
LAYC = {'MH': 0, 'neg': 1, 'pos': 2}
STAGES = ('a1', 'a2', 'b', 'c25', 'cx', 'd')
T0 = time.time()


def log(*a):
    print(f'[adductpool {time.time() - T0:.0f}s]', *a, flush=True)


def lay3(adducts, modes):
    a, m = set(adducts), set(modes)
    if '[M+H]+' in a:
        return 'MH'
    if m == {'negative'}:
        return 'neg'
    return 'pos'


def mol_adducts(te):
    te = te.copy(); te['molecule_id'] = te.molecule_id.astype(str)
    g = te.groupby('molecule_id', sort=False)
    out = pd.DataFrame(dict(adset=g.adduct.agg(lambda s: '|'.join(sorted(set(s)))),
                            lay=[lay3(d.adduct, d.ionization_mode) for _, d in g],
                            mixed_pol=g.ionization_mode.agg(lambda s: len(set(s)) > 1),
                            n_spec=g.size(),
                            tims=g.instrument_type.agg(lambda s: float((s == 'timsTOF').mean()))))
    return out


def stage_table(lane):
    """分子ごとの A・窓の段 (C に依らない部分)"""
    J = [json.loads(l) for l in open(os.path.join(PR, f'p134/feat117/{lane}.jsonl'))]
    D = pd.DataFrame([dict(molecule_id=str(r['molecule_id']), target=r['target'], in_cand=bool(r.get('truth_in_cand')),
                           r_fz=r.get('r_fz'), src=tuple(r.get('truth_src') or ()), n_pc_window=r.get('n_pc_window'),
                           n_keys=r.get('n_keys')) for r in J]).set_index('molecule_id')
    assert D.index.is_unique and len(D) > 0, lane
    known = np.array([bool(set(s) & {1, 2, 3}) for s in D.src])
    D['in_A'] = D.in_cand & (D.r_fz.notna().values | known)
    A = pd.read_parquet(os.path.join(PR, f'p134/a_out/{lane}.parquet'), columns=['molecule_id', 'key', 'A_a_inB', 'y', 'ctx_lay'])
    A['molecule_id'] = A.molecule_id.astype(str)
    ga = A.groupby('molecule_id')
    D['in_A_table'] = ga.y.any().reindex(D.index).fillna(False).astype(bool)
    D['ctx_lay'] = ga.ctx_lay.first().reindex(D.index)
    D['n_win_aout'] = A[A.A_a_inB].groupby('molecule_id').size().reindex(D.index).fillna(0).astype(int)
    Fe = FX.fe_lane(lane)                                # δ の表の行 (= 窓、p136/feat_r) と metric key の正解の旗
    assert Fe.y.any(), lane
    gw = Fe.groupby('molecule_id')
    D['in_win'] = gw.y.any().reindex(D.index).fillna(False).astype(bool)
    D['n_win'] = gw.size().reindex(D.index).fillna(0).astype(int)
    # 配線: 窓の行の数 = a_out の A_a_inB の行の数、窓の key は a_out の key の部分
    have = D.n_win > 0
    assert (D.n_win[have] == D.n_win_aout[have]).all(), (lane, int((D.n_win[have] != D.n_win_aout[have]).sum()))
    ka = set(zip(A.molecule_id, A.key)); kw = set(zip(Fe.molecule_id, Fe.key))
    assert kw <= ka, (lane, len(kw - ka))
    return D


def rr_class(rr, in_win):
    """RR の値 → 段 (窓に入る分子だけ c25・cx・d)"""
    d = (rr >= 1 - 1e-12); c25 = (rr > 0) & ~d; cx = in_win & (rr <= 0)
    assert not ((rr > 0) & ~in_win).any(), '窓の外で RR > 0'
    return d.astype(float), c25.astype(float), cx.astype(float)


def e180_rr(D_lane, lane, NP, th):
    kl = list(D_lane.index)
    a = FX.agg_arm('NP_full', th, kl, n=8, lane=lane, pr=NP)
    return a['on'], a['off'], a['fire']


def ev1_cross(E, ke):
    """交差 10 本 (NPX@R、θ は規則の値) を FX.combine で 1 本に。RR と 1 位・2〜25 位の旗も同じ重みで"""
    ss = FX.seal_sets()['near']
    S34 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4.json')))
    acc = {k: [] for k in ('rr', 'd', 'c25', 'off')}
    for r in XR.SPL:
        C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
        n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
        per = {}
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            th = FX.theta_of(os.path.join(ARMS_R, nm, 'oof.pkl'))['theta_value']
            assert abs(th - S34['theta'][nm]['R']['value']) < 1e-3, nm
            pr = pickle.load(open(os.path.join(ARMS_R, nm, 'pred.pkl'), 'rb'))
            a = FX.agg_arm(nm, th, ke, pr=pr)
            on = np.asarray(a['on'], float)
            per[h] = dict(rr=on, d=(on >= 1 - 1e-12).astype(float), c25=((on > 0) & (on < 1 - 1e-12)).astype(float), off=np.asarray(a['off'], float))
        for k in acc:
            x, _, _ = FX.combine(E, per[0][k], per[1][k], C0, C1_, n0, n1)
            acc[k].append(x)
    return {k: np.mean(v, 0) for k, v in acc.items()}


def summarize(M, by, extra_mask=None):
    out = {}
    for k, g in M.groupby(by, sort=True):
        if extra_mask is not None:
            g = g[extra_mask.reindex(g.index).values]
        if not len(g):
            continue
        o = dict(n_mol=int(len(g)), mrr=round(float(g.rr.mean()), 4), mrr_off=round(float(g.rr_off.mean()), 4),
                 out_win=round(float((~g.in_win).mean()), 4), not_in_A=round(float((~g.in_A & ~g.in_win).mean()), 4))
        for s in STAGES:
            o[s] = round(float(g[s].mean()), 4)
        o['mrr_given_win'] = round(float(g.rr[g.in_win].mean()), 4) if g.in_win.any() else None
        out[str(k)] = o
    return out


def per_adduct(M):
    rows = {}
    ad = M.adset.str.split('|')
    names = sorted(set(a for s in ad for a in s))
    for a in names:
        has = ad.map(lambda s: a in s); only = M.adset == a
        o = {}
        for nm, m in (('has', has), ('only', only)):
            g = M[m.values]
            if not len(g):
                continue
            o[nm] = dict(n_mol=int(len(g)), out_win=round(float((~g.in_win).mean()), 4),
                         not_in_A=round(float((~g.in_A & ~g.in_win).mean()), 4), mrr=round(float(g.rr.mean()), 4),
                         a1=round(float(g.a1.mean()), 4), a2=round(float(g.a2.mean()), 4), b=round(float(g.b.mean()), 4))
        rows[a] = o
    return rows


def mech(M):
    """取りこぼしの仕組みの数え: 質量窓の当たり (目標の中性質量と正解の質量の ppm)・正解の fz の順位・PubChem の窓の大きさ"""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    out = {}
    for k, g in M.groupby('lay'):
        ppm = g.ppm.abs()
        rfz = g.r_fz.fillna(1001)
        o = dict(n_mol=int(len(g)), ppm_abs_max=round(float(ppm.max()), 3), ppm_within10=round(float((ppm <= 10).mean()), 4),
                 in_cand=round(float(g.in_cand.mean()), 4),
                 r_fz_med=float(rfz[g.in_cand].median()) if g.in_cand.any() else None,
                 r_fz_le10=round(float((g.in_cand & (rfz <= 10)).mean()), 4), r_fz_le100=round(float((g.in_cand & (rfz <= 100)).mean()), 4),
                 n_pc_window_med=float(g.n_pc_window.median()))
        out[k] = o
    return out


def np_examples():
    t = pd.read_parquet(os.path.join(MAIN, 'raw/train.parquet'), columns=['ingest_lib', 'normalized_smiles', 'adduct', 'ionization_mode', 'instrument_type'])
    counts_all = t.adduct.value_counts().to_dict()
    counts_e180 = t[t.ingest_lib == 'enveda-180'].adduct.value_counts().to_dict()
    n = t[t.ingest_lib == 'enveda-np-examples'].copy()
    assert len(n) > 1000, len(n)
    u = sorted(set(n.normalized_smiles))
    km = {s: metric.metric_key(s) for s in u}
    assert all(km.values()), [s for s, k in km.items() if not k][:3]
    n['molecule_id'] = n.normalized_smiles.map(km)
    return mol_adducts(n), n.adduct.value_counts().to_dict(), dict(all=counts_all, e180=counts_e180)


def comp(Mx):
    o = dict(n_mol=int(len(Mx)), lay={k: round(float(v), 4) for k, v in Mx.lay.value_counts(normalize=True).items()},
             lay_n={k: int(v) for k, v in Mx.lay.value_counts().items()},
             pos_mixed_pol=round(float(Mx.mixed_pol[Mx.lay == 'pos'].mean()), 4) if (Mx.lay == 'pos').any() else None,
             adset_top={k: round(float(v), 4) for k, v in Mx.adset.value_counts(normalize=True).head(15).items()},
             pos_adset={k: round(float(v), 4) for k, v in Mx.adset[Mx.lay == 'pos'].value_counts(normalize=True).head(12).items()})
    return o


def main():
    assert metric.rdkit_version_ok()
    os.makedirs(EV, exist_ok=True); os.makedirs(OUTD, exist_ok=True)
    S2.set_partner(XR.E1W_R)
    assert FX.F4.FEAT == XR.FEAT_R
    rep = dict(id='adductpool-check', candidate='c1118-ADDUCTPOOL', date='2026-11-18', kind='記述 (読むだけ、学び直しなし)',
               partner='R_m (p136/e1_up1_m)', feat=os.path.relpath(XR.FEAT_R, MAIN))
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    # ---------------- E180 (本番の C)
    S35 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_5.json')))
    th = S35['theta_Rm']['theta_value']
    assert abs(th - 2.2415) < 1e-3, th
    NP = pickle.load(open(os.path.join(ARMS_R, 'NP_full/pred.pkl'), 'rb'))
    assert NP['seeds'][:8] == SEEDS8
    mem = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'))
    parts = []
    for lane in E180_LANES:
        D = stage_table(lane)
        Ad = mol_adducts(pd.read_parquet(TEST_PQ[lane], columns=['molecule_id', 'adduct', 'ionization_mode', 'instrument_type']))
        assert set(D.index) <= set(Ad.index), lane
        D = D.join(Ad)
        on, off, fire = e180_rr(D, lane, NP, th)
        D['rr'] = on; D['rr_off'] = off; D['fire'] = fire
        lanes = ['e180_400'] if lane == 'e180_400' else ['rest_0', 'rest_1', 'rest_2']
        Mm = mem[mem.lane.isin(lanes)].drop_duplicates('molecule_id').set_index('molecule_id')
        D['smiles_t'] = Mm.smiles.reindex(D.index).values; D['layer'] = Mm.layer.reindex(D.index).values
        D['in_pubchem'] = Mm.pc.reindex(D.index).values
        D['panel'] = 'E180'; D['sublane'] = lane
        parts.append(D)
        log(lane, len(D), 'MRR', round(float(D.rr.mean()), 4))
    E180 = pd.concat(parts)
    assert len(E180) == 1572 and E180.smiles_t.notna().all()
    # 配線: 交差の 10 本の平均を s3_4.json の guards3 (E180 の層の水準) と照らす
    S34 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4.json')))
    chk = {}
    for lane in E180_LANES:
        g = E180[E180.sublane == lane]; kl = list(g.index)
        lv = []
        for r in XR.SPL:
            for h in (0, 1):
                nm = f'NPX_{r}_h{h}'
                t_ = FX.theta_of(os.path.join(ARMS_R, nm, 'oof.pkl'))['theta_value']
                lv.append(FX.agg_arm(nm, t_, kl, lane=lane, pr=pickle.load(open(os.path.join(ARMS_R, nm, 'pred.pkl'), 'rb')))['on'])
        lv = np.mean(lv, 0)
        for c in ('C2b', 'C3'):
            m = (g.layer == c).values
            ref = S34['guards3'][f'{lane}|{c}']
            assert int(m.sum()) == ref['n'] and abs(float(lv[m].mean()) - ref['R']) < 1e-4, (lane, c, float(lv[m].mean()), ref)
            chk[f'{lane}|{c}'] = dict(n=int(m.sum()), npx_cross=round(float(lv[m].mean()), 5), s3_4=ref['R'], np_full=round(float(g.rr[m].mean()), 5))
        E180.loc[g.index, 'rr_npx'] = lv
    rep['wiring_e180_vs_s3_4_guards3'] = chk
    log('E180 の配線 OK', chk)
    # ---------------- EV1 (交差の 10 本)
    E, ke, mk = FX.frame()
    X = ev1_cross(E, ke)
    pm = pd.read_parquet(os.path.join(PR, 'p136/s3_4/ev1_s3_4.parquet'))
    assert list(pm.molecule_id.astype(str)) == [str(m) for m in ke]
    dmax = float(np.abs(pm.R.values - X['rr']).max())
    assert dmax < 1e-9, dmax
    rep['wiring_ev1_vs_s3_4_per_mol_R'] = dict(maxabs=dmax, mrr=round(float(X['rr'].mean()), 5))
    log('EV1 の配線 OK', dmax)
    D = stage_table('ev1')
    Ev = pd.DataFrame(index=[str(m) for m in ke])
    Ev['rr'] = X['rr']; Ev['rr_off'] = X['off']; Ev['d_frac'] = X['d']; Ev['c25_frac'] = X['c25']
    Ev['layer'] = E.layer.values; Ev['source'] = E.source.values
    Ev = Ev.join(D, how='left')
    miss = Ev.in_cand.isna()
    rep['ev1_no_table'] = int(miss.sum())               # 候補の表の無い分子 (a1 に数える)
    for c in ('in_cand', 'in_A', 'in_A_table', 'in_win'):
        Ev[c] = Ev[c].fillna(False).astype(bool)
    Ad = mol_adducts(pd.read_parquet(TEST_PQ['ev1'], columns=['molecule_id', 'adduct', 'ionization_mode', 'instrument_type']))
    assert set(Ev.index) <= set(Ad.index)
    Ev = Ev.join(Ad)
    et = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/truth.parquet')).drop_duplicates('molecule_id')
    et['molecule_id'] = et.molecule_id.astype(str)
    Ev['smiles_t'] = et.set_index('molecule_id').smiles.reindex(Ev.index).values
    assert Ev.smiles_t.notna().all()
    Ev['panel'] = 'EV1'; Ev['sublane'] = 'ev1'
    # ---------------- 段 (両 panel)
    M = pd.concat([E180, Ev], sort=False)
    a1 = ~M.in_cand & ~M.in_win
    a2 = M.in_cand & ~M.in_A & ~M.in_win
    b = M.in_A & ~M.in_win
    leak = ~M.in_A & M.in_win                           # 本番の A に居ない正解が手元の窓に居る (cap の外の正解の骨格の entry)
    rep['leak_window_not_A'] = {p: int(leak[M.panel == p].sum()) for p in ('E180', 'EV1')}
    d_e = (M.rr >= 1 - 1e-12).astype(float); c25_e = ((M.rr > 0) & (M.rr < 1 - 1e-12)).astype(float)
    isev = (M.panel == 'EV1').values
    d = np.where(isev, M.d_frac.fillna(0).values, d_e.values); c25 = np.where(isev, M.c25_frac.fillna(0).values, c25_e.values)
    M['a1'] = a1.astype(float); M['a2'] = a2.astype(float); M['b'] = b.astype(float)
    M['d'] = d * M.in_win; M['c25'] = c25 * M.in_win; M['cx'] = M.in_win.astype(float) - M.d - M.c25
    assert (M.cx > -1e-9).all() and ((M.rr > 0) <= M.in_win).all()
    tot = M[list(STAGES)].sum(1)
    assert np.allclose(tot[~leak.values], 1.0), float(tot[~leak.values].min())
    # ctx_lay との一致
    lc = M.lay.map(LAYC)
    have = M.ctx_lay.notna()
    mis = int((lc[have] != M.ctx_lay[have].astype(int)).sum())
    assert mis == 0, ('付加イオンの層が ctx_lay と食い違う', mis)
    # 質量の当たり
    smu = sorted(set(M.smiles_t))
    mw = {s: ExactMolWt(Chem.MolFromSmiles(s)) for s in smu}
    M['ppm'] = (M.target - M.smiles_t.map(mw)) / M.smiles_t.map(mw) * 1e6
    rep['n'] = {p: int((M.panel == p).sum()) for p in ('E180', 'EV1')}
    res = {}
    for p in ('E180', 'EV1'):
        g = M[M.panel == p]
        res[p] = dict(by_lay=summarize(g, 'lay'), all=summarize(g.assign(_all='all'), '_all')['all'],
                      per_adduct=per_adduct(g), mech=mech(g.dropna(subset=['target'])),
                      by_lay_pos_mixed={k: v for k, v in summarize(g[g.lay == 'pos'], 'mixed_pol').items()})
    e = M[M.panel == 'E180']
    res['E180']['by_lay_layer'] = summarize(e.assign(k=e.lay + '|' + e.layer.astype(str)), 'k')
    res['E180']['out_win_in_pubchem'] = {k: round(float(g.in_pubchem[~g.in_win].astype(bool).mean()), 4) for k, g in e.groupby('lay')}
    v = M[M.panel == 'EV1']
    v = v.assign(inst=np.where(v.tims >= 0.5, 'tims', 'other'))
    res['EV1']['by_lay_layer'] = summarize(v.assign(k=v.lay + '|' + v.layer.astype(str)), 'k')
    res['EV1']['by_lay_inst'] = summarize(v.assign(k=v.lay + '|' + v.inst), 'k')
    rep['res'] = res
    # ---------------- 付加イオンの構成 (np-examples・E180・EV1)
    NPm, np_spec, trc = np_examples()
    rep['composition'] = dict(np_examples=comp(NPm), E180=comp(M[M.panel == 'E180']), EV1=comp(M[M.panel == 'EV1']),
                              EV1_tims=comp(v[v.inst == 'tims']), np_examples_spec=np_spec,
                              E180_spec=Counter(pd.concat([pd.read_parquet(TEST_PQ[l], columns=['adduct']) for l in E180_LANES]).adduct).most_common(),
                              train_spec_all=trc['all'], train_spec_enveda180=trc['e180'])
    # ---------------- 伸びしろの上限 [仮定]
    ub = {}
    for p in ('E180', 'EV1'):
        L = res[p]['by_lay']
        mh = L['MH']['mrr']; n = rep['n'][p]
        o = {}
        for k in ('pos', 'neg'):
            if k in L:
                gap = mh - L[k]['mrr']
                o[k] = dict(share=round(L[k]['n_mol'] / n, 4), mrr=L[k]['mrr'], mrr_MH=mh, gap=round(gap, 4),
                            gain_panel=round(L[k]['n_mol'] / n * gap, 4))
        ub[p] = o
    sh = rep['composition']['np_examples']['lay']
    ub['LB_np_share'] = {}
    for src in ('E180', 'EV1'):
        for k in ('pos', 'neg'):
            if k in ub[src]:
                ub['LB_np_share'][f'{k}|gap_{src}'] = dict(np_share=sh.get(k, 0.0), gap=ub[src][k]['gap'],
                                                         gain_LB=round(sh.get(k, 0.0) * ub[src][k]['gap'], 4))
    # 付加イオンの集合ごと (E180 で 20 分子以上の集合の差、np-examples の構成で重み)
    ee = M[M.panel == 'E180']; mh = float(ee.rr[ee.lay == 'MH'].mean())
    cls = {}
    npc = NPm.adset.value_counts(normalize=True)
    for a, w in npc.items():
        g = ee[ee.adset == a]
        if len(g) >= 20:
            cls[a] = dict(np_share=round(float(w), 4), e180_n=int(len(g)), e180_mrr=round(float(g.rr.mean()), 4),
                          gap=round(mh - float(g.rr.mean()), 4) if not a.startswith('[M+H]+') and '[M+H]+' not in a.split('|') else 0.0)
        else:
            cls[a] = dict(np_share=round(float(w), 4), e180_n=int(len(g)))
    ub['LB_by_adset'] = dict(rows=cls, gain_LB_covered=round(sum(r['np_share'] * max(r['gap'], 0) for r in cls.values() if 'gap' in r), 4),
                             np_share_covered=round(sum(r['np_share'] for r in cls.values() if 'gap' in r), 4))
    ub['note'] = ('[仮定] [M+H]+ 無しの層の正解が窓に入り、[M+H]+ あり層の MRR (窓の外の 8% を含む今の水準) が出るとしたときの得。'
                  'LB は np-examples の分子の層の割合 × 層の MRR の差 (E180 の差 / EV1 の差)。1 分子 ≈ 0.0025 (LB ~400 分子)')
    rep['upper_bound'] = ub
    rep['secs'] = round(time.time() - T0, 1)
    json.dump(rep, open(os.path.join(EV, 'check.json'), 'w'), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    keep = ['panel', 'sublane', 'lay', 'adset', 'mixed_pol', 'tims', 'layer', 'in_cand', 'in_A', 'in_A_table', 'in_win', 'r_fz', 'n_pc_window',
            'ppm', 'rr', 'rr_off'] + list(STAGES)
    M.index.name = "molecule_id"
    M[keep].reset_index().to_parquet(os.path.join(OUTD, 'mols.parquet'), index=False)
    log('書いた', os.path.join(EV, 'check.json'))


MGF = os.path.join(MAIN, 'external/enveda180/enveda-180.mgf.gz')
NH3 = 17.026549


def mgf_meta():
    """Enveda-180 の公開 mgf の頭の項目 (付加イオン・注釈で説明された強度の割合・説明された peak の数・peak の数) を全 record で"""
    import gzip
    keep = ('TITLE', 'ADDUCT', 'EXPLAINED_INTENSITY', 'NUM_EXPLAINED_PEAKS', 'NUM_PEAKS')
    rows, cur = [], None
    with gzip.open(MGF, 'rt', errors='replace') as f:
        for line in f:
            c0 = line[0]
            if c0 == 'B' and line.startswith('BEGIN IONS'):
                cur = {}
            elif c0 == 'E' and line.startswith('END IONS'):
                if cur is not None:
                    rows.append(cur)
                cur = None
            elif cur is not None and not c0.isdigit() and '=' in line:
                k, v = line.rstrip('\n').split('=', 1)
                if k in keep:
                    cur[k] = v
    D = pd.DataFrame(rows)
    assert len(D) > 1_000_000 and D.TITLE.is_unique, len(D)
    for c in ('EXPLAINED_INTENSITY', 'NUM_EXPLAINED_PEAKS', 'NUM_PEAKS'):
        D[c] = pd.to_numeric(D[c], errors='coerce')
    return D


def mh_frag(te, adduct='[M+NH4]+', tol=0.01):
    """[M+NH4]+ の spectrum に NH3 の抜けた [M+H]+ の peak (前駆体 − 17.0265 ± tol Da) が在る割合と、その相対強度の中央"""
    t = te[te.adduct == adduct]
    hit, inten = [], []
    for mz, it, pm in zip(t.ms2_mzs, t.ms2_normalized_intensities, t.precursor_mz):
        mz = np.asarray(mz, float); it = np.asarray(it, float)
        m = np.abs(mz - (float(pm) - NH3)) <= tol
        hit.append(bool(m.any())); inten.append(float(it[m].max() / it.max()) if m.any() else 0.0)
    return dict(n_spec=int(len(t)), frac_mh_peak=round(float(np.mean(hit)), 4) if hit else None,
                rel_int_median_if_hit=round(float(np.median([x for x, h in zip(inten, hit) if h])), 4) if any(hit) else None)


def stage_mech2():
    """仕組みの補い (記述): (1) Enveda-180 の公開 mgf で、train に入った構造と入らない構造の付加イオンの注釈の構成と、注釈が説明した強度の割合
    (2) [M+NH4]+ の spectrum の [M+H]+ の断片の有無を E180・EV1・np-examples で並べる"""
    rep = dict(id='adductpool-check', stage='mech2')
    R = pd.read_parquet(os.path.join(PR, 'p028/enveda180_records.parquet'), columns=['TITLE', 'adduct', 'key', 'in_train'])
    D = mgf_meta().merge(R, on='TITLE', how='inner')
    assert len(D) == len(R), (len(D), len(R))
    pan = set()
    for l in E180_LANES:
        pan |= set(pd.read_parquet(TEST_PQ[l], columns=['spectrum_id']).spectrum_id.astype(str))
    D['grp'] = np.where(D.TITLE.isin(pan), 'E180_panel', np.where(D.in_train, 'in_train', 'not_train_other'))
    top = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M-H2O+H]+', '[M-NH3+H]+', '[M-H2+H]+', '[M+O+H]+', '[2M+Na]+']
    o = {}
    for g, d in D.groupby('grp'):
        vc = d.adduct.value_counts()
        o[g] = dict(n_rec=int(len(d)), n_struct=int(d.key.nunique()),
                    adduct_share={a: round(float(vc.get(a, 0) / len(d)), 4) for a in top},
                    explained_intensity_median={a: round(float(d.EXPLAINED_INTENSITY[d.adduct == a].median()), 4) for a in top if (d.adduct == a).sum() >= 20},
                    explained_peak_frac_median={a: round(float((d.NUM_EXPLAINED_PEAKS / d.NUM_PEAKS)[d.adduct == a].median()), 4) for a in top if (d.adduct == a).sum() >= 20})
    rep['enveda180_mgf'] = o
    # 構造ごと: train に入った構造は [M+H]+ を持つか
    st = D.groupby('key').agg(in_train=('in_train', 'first'), has_mh=('adduct', lambda s: '[M+H]+' in set(s)))
    rep['enveda180_struct_has_mh'] = {str(k): round(float(g.has_mh.mean()), 4) for k, g in st.groupby('in_train')}
    te_e = pd.concat([pd.read_parquet(TEST_PQ[l]) for l in E180_LANES])
    te_v = pd.read_parquet(TEST_PQ['ev1'])
    t = pd.read_parquet(os.path.join(MAIN, 'raw/train.parquet'), columns=['ingest_lib', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    te_n = t[t.ingest_lib == 'enveda-np-examples']
    te_t = t[(t.ingest_lib == 'enveda-180') & (t.adduct == '[M+NH4]+')]
    rep['nh4_mh_fragment'] = dict(E180=mh_frag(te_e), EV1=mh_frag(te_v), np_examples=mh_frag(te_n), train_enveda180=mh_frag(te_t))
    json.dump(rep, open(os.path.join(EV, 'mech2.json'), 'w'), indent=1, ensure_ascii=False)
    log('書いた mech2.json', json.dumps(rep['nh4_mh_fragment'], ensure_ascii=False))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--stage-mech2':
        stage_mech2()
    else:
        main()
