"""PROP-137 段 0 K-skew と gate 0 (.venv、CPU)。測る版 (up1) で学んだ C (A′、8 seed のまとめた C) を、提出用の前段の特徴の表
(p128/feat/mm2a_{0,1,2}、v5 の NB の部品 qfull・own D full・fragnet jh・旧 H′ = A′ の頭) と up1 の表 (p134/feat/mm2a_*) の両方に当て、
G = C+守り − C なしの並び の MRR の差 d = G_sub − G_up1 を MM2-A (C1、1,180 分子) で読む。

  --stage gate0 : (i) p137-gate0-pre の 4 つの数の再現 (gate0_overlap_pre.py を runpy で回し、分子ごとの bin を受ける)
                  (ii) (a) 共通の (分子, 候補) の行で 150 列のどれかが相対差 > 1e-6 で変わった分子の割合 (b) C なしの並び (頭の順) と
                       C+守りの 1 位が替わった分子の割合 (層ごと、両方の表。正解は見ない)
                  (iii) 提出用の特徴の表の作り: Q の 4 net の設定の差・頭の版・候補の集合の重なり・照合の参照に問いの写しが入っているか
                       (正解の行の lib の分位を層ごとに。点の順位は見ない)
                  (iv) 写しの層 (c2 = key_query) と写しの無い層 (c3 + c4) の構成の表 (v) 層ごとの塊の数 (Tc >= 0.85 の union-find)
                  → evidence p137-s0/gate0.json、予測と分子の表は data/processed/p137/kskew/ (git 外)
  --stage rule_s_skew : d を作らずに SE だけ (塊の bootstrap の幅は平均に依らない: 分子ごとの差から中心を引いてから回す) と
                  確率の表 (p137-rule の行と線、真の値 0 / −0.010 / −0.020 / −0.030) → evidence p137-rule-s-skew/se.json
  --stage kskew : d (d_n 主・d_w・全体・対比 d_w − d_n、守りつき主・守りなし併記、比べる相手は頭の順が主・engine 1 の順を併記)
                  と行 → evidence p137-s0/kskew.json
usage: PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p137/kskew.py --stage gate0
"""
import argparse, json, os, pickle, runpy, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
EV = os.path.join(ROOT, 'experiments/evidence')
os.environ.setdefault('P133F_OUT', os.path.join(ROOT, 'data/processed/p137/fit/_p133f_unused'))
os.environ.setdefault('P133F_EV', os.path.join(EV, 'p137-s0/_p133f_unused'))
os.environ.setdefault('P133J_EV', os.path.join(EV, 'p137-s0/_p133f_unused'))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p133')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
OUT = os.path.join(PR, 'p137/kskew')
LANES = ['mm2a_0', 'mm2a_1', 'mm2a_2']
SIDES = {'sub': 'p128/feat', 'up1': 'p134/feat'}
SEEDS8 = list(range(7, 78, 10))
MODELS = os.path.join(PR, 'p137/fit/arms/A_prime/models')
RULE = json.load(open(os.path.join(EV, 'p137-rule/rules.json')))
THETA = RULE['theta_rule']['theta_A_prime']
NB, BSEED = 2000, 20261110
T0 = time.time()


def log(*a):
    print(f'[p137 kskew {time.time() - T0:.0f}s]', *a, flush=True)


def jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(type(o))


# ---------------------------------------------------------------- 分子の層と塊
def bins_and_clusters():
    from rdkit import DataStructs
    from casmi import roles as RO
    g = runpy.run_path(os.path.join(HERE, 'gate0_overlap_pre.py'), run_name='p137_gate0')
    res, T = g['res'], g['_T']
    t = T[tuple(LANES)].copy()
    assert len(t) == 1180 and t.molecule_id.is_unique
    t['layer'] = np.where(t.bin == 'key_query', 'w', 'n')
    fp = RO._fps(t.smiles.tolist())
    t['cl'] = ''
    for ly in ('w', 'n'):
        ix = np.flatnonzero((t.layer == ly).values)
        par = list(range(len(ix)))

        def f(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i

        for a in range(len(ix)):
            for j, s in enumerate(DataStructs.BulkTanimotoSimilarity(fp[ix[a]], [fp[k] for k in ix[a + 1:]])):
                if s >= RO.TC_SIB:
                    x, y = f(a), f(a + 1 + j)
                    if x != y:
                        par[max(x, y)] = min(x, y)
        lab = np.array([f(a) for a in range(len(ix))])
        t.iloc[ix, t.columns.get_loc('cl')] = [f'{ly}{v}' for v in lab]
    return res, t[['molecule_id', 'key', 'smiles', 'bin', 'layer', 'cl', 'tc_all']]


# ---------------------------------------------------------------- 表と予測
def load_side(side, lane, feats):
    import guard as GD
    F = pd.read_parquet(os.path.join(PR, SIDES[side], f'{lane}.parquet'))
    F['molecule_id'] = F.molecule_id.astype(str)
    if side == 'up1':
        F = GD.attach_e1(F, lane)
    assert F[feats].shape[1] == 150
    return F


def truth_mkeys():
    LY = pickle.load(open(os.path.join(PR, 'p133/fit/lanes_ymk.pkl'), 'rb'))
    tm = {}
    for l in LANES:
        F = pd.read_parquet(os.path.join(PR, 'p134/feat', f'{l}.parquet'), columns=['molecule_id', 'mkey'])
        F['molecule_id'] = F.molecule_id.astype(str)
        y = np.asarray(LY[l]).astype(bool)
        g = F[y].groupby('molecule_id').mkey.agg(lambda x: frozenset(x))
        tm.update(g.to_dict())
    assert len(tm) == 1180
    return tm


def predict_all():
    import lightgbm as lgb
    import fit_arms as FA
    feats, _ = FA.feats_mono()
    mods = [lgb.Booster(model_file=os.path.join(MODELS, f's{sd}.txt')) for sd in SEEDS8]
    assert all(m.num_trees() == 224 for m in mods), [m.num_trees() for m in mods]
    tm = truth_mkeys()
    out = {}
    for side in SIDES:
        parts = []
        for l in LANES:
            F = load_side(side, l, feats)
            P_ = np.stack([m.predict(F[feats]) for m in mods]); R_ = np.stack([m.predict(F[feats], raw_score=True) for m in mods])
            F = F.assign(s_bar=P_.mean(0), r_bar=R_.mean(0), lane=l)
            F['y'] = [mk in tm.get(m, ()) for m, mk in zip(F.molecule_id, F.mkey)]
            parts.append(F)
            log(side, l, len(F))
        out[side] = pd.concat(parts, ignore_index=True)
    # up1 の表の y は 133 の lanes_ymk (casmi.metric の key) と同じ
    LY = pickle.load(open(os.path.join(PR, 'p133/fit/lanes_ymk.pkl'), 'rb'))
    assert (out['up1'].y.values == np.concatenate([np.asarray(LY[l]).astype(bool) for l in LANES])).all(), 'up1 の y が lanes_ymk と違う'
    return out, feats


def positions(F, mode):
    """分子ごとの正解の位置 (25 超・居ない = 0) と 1 位の key。mode = c_g (C+守り) / c (C、守りなし) / head (頭の順) / e1 (engine 1 の順)"""
    from c127.guard import ranked_table, guard
    if mode in ('c_g', 'c'):
        s = F.s_bar.values
    elif mode == 'head':
        s = -F.A_a_rank.values.astype(float)
    else:
        s = -F.e1_rank.fillna(1e9).values.astype(float)
    Dd = pd.DataFrame(dict(m=F.molecule_id.values, s=s, r=F.r_bar.values, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                           e1top=(F.e1_rank == 1).values, y=F.y.values, smiles=F.smiles.values))
    Rt = ranked_table(Dd, drop_nosmiles=False)
    Xg, info = guard(Rt, THETA if mode == 'c_g' else 0.0)
    mids = sorted(set(F.molecule_id))
    t = Xg[Xg.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
    top = Xg[Xg.pos == 1].set_index('m').k.reindex(mids)
    fire = info.fire.reindex(mids).fillna(False).astype(bool) if mode == 'c_g' else pd.Series(False, index=mids)
    return pd.DataFrame(dict(pos=np.where((t >= 1) & (t <= 25), t, 0), top=top.values, fire=fire.values), index=mids)


def rr(pos):
    pos = np.asarray(pos)
    return np.where(pos > 0, 1.0 / np.maximum(pos, 1), 0.0)


# ---------------------------------------------------------------- 塊の bootstrap
def boot(v, cl, center=False, seed=BSEED):
    v = np.asarray(v, float); cl = np.asarray(cl)
    if center:
        v = v - v.mean()
    u, inv = np.unique(cl, return_inverse=True)
    s = np.bincount(inv, v); c = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(u), (NB, len(u)))
    m = s[ix].sum(1) / c[ix].sum(1)
    return dict(se=float(m.std(ddof=1)), n=int(len(v)), n_cl=int(len(u)), **({} if center else dict(
        d=float(v.mean()), lo=float(v.mean() - 1.96 * m.std(ddof=1)), hi=float(v.mean() + 1.96 * m.std(ddof=1)))))


def boot_contrast(v, cl, lay, center=False, seed=BSEED):
    """d_w − d_n (層ごとに独立に塊を引く)"""
    a = boot(v[lay == 'w'], cl[lay == 'w'], center, seed); b = boot(v[lay == 'n'], cl[lay == 'n'], center, seed + 1)
    se = float(np.hypot(a['se'], b['se']))
    o = dict(se=se)
    if not center:
        d = a['d'] - b['d']; o.update(d=d, lo=d - 1.96 * se, hi=d + 1.96 * se)
    return o


def per_mol_d(Pp, t, mode_c='c_g', mode_ref='head'):
    m = t.molecule_id.values
    G = {sd: rr(Pp[sd][mode_c].pos.reindex(m).fillna(0)) - rr(Pp[sd][mode_ref].pos.reindex(m).fillna(0)) for sd in SIDES}
    return G['sub'] - G['up1'], G


# ---------------------------------------------------------------- stages
def stage_gate0():
    os.makedirs(OUT, exist_ok=True)
    pj = os.path.join(EV, 'p137-s0/gate0.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    res0, t = bins_and_clusters()
    pre = json.load(open(os.path.join(EV, 'p137-gate0-pre/overlap.json')))
    k4 = ('key_struct', 'key_query', 'tc_only', 'none')
    rep = {k: (res0['mm2a'][k], pre['mm2a'][k]) for k in k4}
    assert all(a == b for a, b in rep.values()), rep
    log('(i) 再現', rep)
    t.to_parquet(os.path.join(OUT, 'mols.parquet'))
    S, feats = predict_all()
    pickle.dump(dict(S={k: v[['lane', 'molecule_id', 'key', 'mkey', 'smiles', 'y', 'A_a_rank', 'e1_rank', 's_bar', 'r_bar']] for k, v in S.items()},
                     theta=THETA, seeds=SEEDS8), open(os.path.join(OUT, 'pred.pkl'), 'wb'))
    lay = t.set_index('molecule_id').layer
    # (ii) (a) 共通の行で 150 列の変化
    a, b = S['sub'], S['up1']
    M = a[['molecule_id', 'key'] + feats].merge(b[['molecule_id', 'key'] + feats], on=['molecule_id', 'key'], suffixes=('_s', '_u'))
    X1 = M[[f + '_s' for f in feats]].to_numpy(float); X2 = M[[f + '_u' for f in feats]].to_numpy(float)
    both_nan = np.isnan(X1) & np.isnan(X2)
    ch = ~both_nan & ~(np.abs(X1 - X2) <= 1e-6 * np.maximum(1.0, np.abs(X2)))
    row_ch = ch.any(1)
    mol_ch = pd.Series(row_ch, index=M.molecule_id).groupby(level=0).any()
    col_rate = pd.Series(ch.mean(0), index=feats).sort_values(ascending=False)
    ii_a = dict(common_rows=int(len(M)), rows_changed=float(row_ch.mean()), mols_with_common_rows=int(mol_ch.size),
                mols_changed=float(mol_ch.mean()), by_layer={ly: float(mol_ch[mol_ch.index.map(lay) == ly].mean()) for ly in ('w', 'n')},
                cols_unchanged=[c for c in feats if col_rate[c] == 0], top_cols=col_rate.head(15).round(4).to_dict())
    # (ii) (b) C なしの並び (頭の順) と C+守りの 1 位が替わった分子 (正解は見ない)
    ii_b = {}
    for sd, F in S.items():
        pc, ph = positions(F, 'c_g'), positions(F, 'head')
        dif = pd.Series(pc.top.values != ph.top.values, index=pc.index)
        ii_b[sd] = dict(all=float(dif.mean()), by_layer={ly: float(dif[dif.index.map(lay) == ly].mean()) for ly in ('w', 'n')},
                        fire_rate=float(pc.fire.mean()))
    log('(ii)', ii_a['mols_changed'], ii_b)
    # (iii) 作り
    qa = json.load(open(os.path.join(PR, 'p102/qfull/fp_single_all_qfull_s7.json')))['args']
    qb = json.load(open(os.path.join(PR, 'p134/q_up1/fp_single_all_q_up1_s7.json')))['args']
    qdiff = {k: (str(qa.get(k)), str(qb.get(k))) for k in sorted(set(qa) | set(qb)) if str(qa.get(k)) != str(qb.get(k))}
    qsame = {k: qa[k] for k in ('steps', 'batch_size', 'lr', 'nbits', 'seed') if k in qa and str(qa.get(k)) == str(qb.get(k))}
    ga = a.groupby('molecule_id').key.agg(frozenset); gb = b.groupby('molecule_id').key.agg(frozenset)
    same = (ga == gb.reindex(ga.index))
    pa, pb = set(zip(a.molecule_id, a.key)), set(zip(b.molecule_id, b.key))
    jac = pd.Series({m: len(ga[m] & gb[m]) / len(ga[m] | gb[m]) for m in ga.index})
    tr_in = {sd: F[F.y].molecule_id.nunique() for sd, F in S.items()}
    libq = {}
    for sd, F in S.items():
        tl = F[F.y].groupby('molecule_id').lib.max()
        libq[sd] = {ly: {str(q): round(float(np.nanquantile(tl[tl.index.map(lay) == ly], q)), 4) for q in (0.1, 0.25, 0.5, 0.75)}
                    for ly in ('w', 'n')}
        libq[sd]['ge_0.99'] = {ly: float((tl[tl.index.map(lay) == ly] >= 0.99).mean()) for ly in ('w', 'n')}
    iii = dict(
        q=dict(nets_sub=['fp_single_all_qfull_s7', 'fp_merged_all_qfull_s7', 'fp_single_all_qfull_s17', 'fp_merged_all_qfull_s17'],
               nets_up1=['fp_single_all_q_up1_s7', 'fp_merged_all_q_up1_s7', 'fp_single_all_q_up1_s17', 'fp_merged_all_q_up1_s17'],
               args_diff=qdiff, args_same=qsame,
               note='4 net・step・学習の設定は同じ。違いは外す行と外す key (と out_dir・tag) だけ'),
        head=dict(sub='A′ (p121/a0/A、旧 H′ 4 seed。p128_table の base_table が p123_fit.aprime_swap で差し替え)',
                  up1='up1 の H′ (a_out_up1、4 seed、p134 の表)', same=False),
        candidates=dict(pairs_sub=len(pa), pairs_up1=len(pb), pairs_common=len(pa & pb), mols=int(len(ga)),
                        mols_same_set=int(same.sum()), jaccard_q=dict(zip(['10', '50', '90'], np.quantile(jac, [0.1, 0.5, 0.9]).round(3))),
                        truth_in_candidates=tr_in),
        lib_copy=dict(truth_row_lib_quantiles=libq,
                      note='正解の行の lib (照合の最大の cos)。写しの層で提出用の表が 1 に張り付き up1 で下がれば、提出用の照合の参照に問いの写しが入り up1 は外している'),
        verdict='候補の集合が対の両側で違う (頭の版が違い、PubChem の上位 50 も up1 の Q で選び直した) → d は「同じ候補で特徴だけ替える」対で'
                'ない。p137-rule の K-skew の行「測れない」に当たり、d は複合の差として記録するだけ (行を当てない)')
    # (iv) 構成の表
    L = pd.read_parquet(os.path.join(PR, 'p110/mm2a_layers.parquet')).set_index('molecule_id')
    SP = pd.read_parquet(os.path.join(PR, 'p110/mm2_spec.parquet'), columns=['metric_key', 'adduct', 'n_ref', 'mono_mass'])
    sk = SP.groupby('metric_key').agg(n_ref=('n_ref', 'median'), mass=('mono_mass', 'median'),
                                      adduct=('adduct', lambda x: x.value_counts().index[0]))
    tt = t.set_index('molecule_id').join(L[['elem', 'np_score', 'pop']]).join(sk, on='key')
    assert tt.elem.notna().all() and tt.n_ref.notna().mean() > 0.95, (tt.elem.isna().sum(), tt.n_ref.isna().sum())

    def comp(col, bins=None, labels=None):
        x = tt[col] if bins is None else pd.cut(tt[col], bins, labels=labels)
        return {ly: x[tt.layer == ly].value_counts(normalize=True).round(3).to_dict() for ly in ('w', 'n')}

    iv = dict(n={ly: int((tt.layer == ly).sum()) for ly in ('w', 'n')}, elem=comp('elem'),
              n_ref=comp('n_ref', [-1, 10, 100, 1e9], ['≤10', '11-100', '>100']), adduct=comp('adduct'),
              mass=comp('mass', [0, 300, 500, 1e9], ['<300', '300-500', '>500']),
              np_score=comp('np_score', [-1e9, 0, 1, 1e9], ['<0', '0-1', '>1']),
              pop_median={ly: float(tt['pop'][tt.layer == ly].median()) for ly in ('w', 'n')})
    v = {ly: int(t[t.layer == ly].cl.nunique()) for ly in ('w', 'n')}
    res = dict(prop='PROP-137', stage='段 0 gate 0 (K-skew の d を読む前)', script='scripts/p137/kskew.py --stage gate0',
               layers=dict(w='写しの層 c2 = key_query (問いの写しの行だけ up1 が外した)', n='写しの無い層 c3 + c4 (tc_only + none)'),
               i_reproduce={k: dict(now=a_, pre=b_) for k, (a_, b_) in rep.items()},
               ii_a=ii_a, ii_b=ii_b, iii=iii, iv=iv, v_clusters=v, theta=THETA, models='data/processed/p137/fit/arms/A_prime/models/s{7..77}.txt')
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=jd)
    log('gate0.json', v, iii['candidates']['mols_same_set'])


def load_positions():
    t = pd.read_parquet(os.path.join(OUT, 'mols.parquet'))
    S = pickle.load(open(os.path.join(OUT, 'pred.pkl'), 'rb'))['S']
    Pp = {sd: {md: positions(F, md) for md in ('c_g', 'c', 'head', 'e1')} for sd, F in S.items()}
    return t, Pp


def stage_rule_s_skew():
    pj = os.path.join(EV, 'p137-rule-s-skew/se.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    os.makedirs(os.path.dirname(pj), exist_ok=True)
    t, Pp = load_positions()
    lay, cl = t.layer.values, t.cl.values
    se = {}
    for mc, mr in (('c_g', 'head'), ('c', 'head'), ('c_g', 'e1')):
        dm, _ = per_mol_d(Pp, t, mc, mr)
        se[f'{mc}-{mr}'] = dict(d_n=boot(dm[lay == 'n'], cl[lay == 'n'], center=True), d_w=boot(dm[lay == 'w'], cl[lay == 'w'], center=True),
                                d_all=boot(dm, cl, center=True), contrast=boot_contrast(dm, cl, lay, center=True))
    sm = RULE['stage0']['K_skew']['small_line']
    prob = {}
    for tv in (0.0, -0.010, -0.020, -0.030):
        s_ = se['c_g-head']['d_n']['se']
        eat = float(norm.cdf(-1.96 - tv / s_)); small = float(1 - norm.cdf((sm + 1.96 * s_ - tv) / s_))
        prob[f'true={tv:+.3f}'] = dict(食う=round(eat, 3), 小さい=round(small, 3), 区別できない=round(1 - eat - small, 3))
    res = dict(prop='PROP-137', id='p137-rule-s-skew', stage='gate 0 の後・K-skew の d を読む前 (SE と確率の表だけ、点は作らない)',
               main='d_n (写しの無い層) の c_g-head (C+守り − 頭の順)。c-head (守りなし) と c_g-e1 (engine 1 の順) は併記',
               se=se, prob_main=prob, rows_rule=RULE['stage0']['K_skew']['rows'],
               rows_applied=False,
               rows_note='gate 0 (iii): 候補の集合が対の両側で違う (同じ集合の分子 8 / 1,180) → p137-rule の行「測れない」。d は複合の差として記録し、'
                         '「版の差が食う / 小さい / 区別できない」の行は当てない。確率の表は行を当てられた場合の記録',
               n_clusters={ly: int(t[t.layer == ly].cl.nunique()) for ly in ('w', 'n')}, nb=NB, bseed=BSEED)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=jd)
    log('se', {k: round(v['d_n']['se'], 4) for k, v in se.items()}, prob)


def stage_kskew():
    pj = os.path.join(EV, 'p137-s0/kskew.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    assert os.path.exists(os.path.join(EV, 'p137-rule-s-skew/se.json')), 'p137-rule-s-skew が先'
    t, Pp = load_positions()
    lay, cl = t.layer.values, t.cl.values
    out = {}
    for mc, mr in (('c_g', 'head'), ('c', 'head'), ('c_g', 'e1')):
        dm, G = per_mol_d(Pp, t, mc, mr)
        out[f'{mc}-{mr}'] = dict(d_n=boot(dm[lay == 'n'], cl[lay == 'n']), d_w=boot(dm[lay == 'w'], cl[lay == 'w']), d_all=boot(dm, cl),
                                 contrast=boot_contrast(dm, cl, lay),
                                 G={sd: {ly: float(G[sd][lay == ly].mean()) for ly in ('w', 'n')} for sd in SIDES})
    lev = {sd: {md: {ly: float(rr(Pp[sd][md].pos.reindex(t.molecule_id).fillna(0))[lay == ly].mean()) for ly in ('w', 'n')}
                for md in ('c_g', 'c', 'head', 'e1')} for sd in SIDES}
    res = dict(prop='PROP-137', id='p137-kskew', stage='段 0 K-skew (複合の差の記録、行は当てない)',
               row='測れない (gate 0 (iii): 候補の集合が対の両側で違う)', d=out, mrr_levels=lev,
               read='d = 提出用の前段の表と up1 の表で、同じ C (A′) の得 G がどれだけ違うか。候補の集合・頭の版・Q と own D の学習の 1 回の実現・'
                    'fragnet の recipe・照合の参照 (写しの有無) がまとめて入った複合の差。h1 (前段が構造を学んだか) は MM2-A では構成で 0')
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=jd)
    log('kskew', {k: {kk: round(v[kk]['d'], 4) for kk in ('d_n', 'd_w', 'd_all', 'contrast')} for k, v in out.items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['gate0', 'rule_s_skew', 'kskew'])
    dict(gate0=stage_gate0, rule_s_skew=stage_rule_s_skew, kskew=stage_kskew)[ap.parse_args().stage]()
