"""PROP-137 段 0 K-agg と段 1 の器 (.venv、CPU): 133 の fit_arms.py (scripts/p133/) を包み、np-examples の 241 構造の問いを交差の割りで
C の学習に入れる。133 の evidence・表は上書きしない (P133F_OUT・P133F_EV を 137 の dir に向けてから import する)。

  --stage prep : np の問いの行 (p134/feat/ev1.parquet の np の 241 分子、y は casmi.metric の key で付け直した lanes_ymk の ev1) を
                 133 の train.parquet と同じ列で作る → data/processed/p137/fit/np_rows.parquet、evidence p137-s0/fit_x_prep.json。
                 fold = sha256('p137-npx-fold' + K-split の群の id) % 5。H・hx の問いと np の key の重なり 0 を assert
  --stage arm --arm NAME [--nseed 8|16] [--no-oof] : 腕 1 本。NAME = A_prime | NPX_<r1..r6>_h<0|1> (割り r の学習側の半分 h)
                 学習の入口で casmi.roles.assert_sealed_queries_x(cross=CrossSplit)、木の数 = seed 7 の 5 割りの早期停止の中央値
                 (valid = その割りの H と np の問い、133 の器のまま)、OOF (先頭 8 seed) は H の行だけ保存 (np の行は oof_np.pkl に印つきで別に)、
                 全部の学習 (nseed 本) → 7 lane の確率と raw。交差の C は models/<NAME>_crossonly_s<seed>.txt と register_weight(cross_only)
                 → data/processed/p137/fit/arms/NAME/{pred.pkl,oof.pkl,oof_np.pkl,models/}・evidence p137-s0/arms/NAME.json
  --stage kagg : K-agg。A′ の作り直しが 133 の pred.pkl・木・θ と全桁一致、まとめた C (8 本の確率の平均で並べ raw の平均で守り、
                 133 の lb_c0.py (c) の作り) で EV1 を採点、θ は腕ごとに 133 の judge_arms.stage_guard の規則。
                 NPX_r1 − A′ の対の差 (np のセル・未使用のセル・C1・C2a・C2b・D_EV1^x、守りつき・なし)、まとめた C と seed の平均の差、
                 τ = 16 seed を 8 / 8 に 200 回分けた両側の対の差の差の RMS / √2 → evidence p137-s0/kagg.json
usage: CASMI_MAX_WORKERS=16 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p137/fit_x.py --stage ...
"""
import argparse, hashlib, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR0 = os.path.join(ROOT, 'data/processed')
OUT = os.environ.get('P137X_OUT', os.path.join(PR0, 'p137/fit'))          # 試しは scratchpad へ
EV = os.environ.get('P137X_EV', os.path.join(ROOT, 'experiments/evidence/p137-s0'))
TRY = 'P137X_OUT' in os.environ
os.environ['P133F_OUT'] = os.path.join(OUT, '_p133f_unused')   # fit_arms の書き出し先を 137 の dir に (133 の物を上書きしない)
os.environ['P133F_EV'] = os.path.join(EV, '_p133f_unused')
os.environ['P133J_EV'] = os.path.join(EV, '_p133f_unused')
sys.path.insert(0, os.path.join(ROOT, 'scripts/p133'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_arms as FA  # noqa: E402
import judge_arms as JA  # noqa: E402
from casmi import roles as R  # noqa: E402

assert os.path.dirname(R.__file__).startswith(os.path.join(ROOT, 'src')), ('branch の casmi を読んでいない', R.__file__)
F4, P, FT, D = FA.F4, FA.P, FA.FT, FA.D
PR = FA.PR
P133 = os.path.join(PR, 'p133/fit')
SEEDS16 = list(range(7, 158, 10))
SEEDS8 = SEEDS16[:8]
assert SEEDS8 == FA.SEEDS8
RULE = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-rule/rules.json')))
THETA_A = RULE['theta_rule']['theta_A_prime']
TL = ['0', 'q25', 'q50', 'q75', 'q90', 'inf']
LAY = ('C1', 'C2a', 'C2b')
T0 = time.time()


def log(*a):
    print(f'[p137 fit_x {time.time() - T0:.0f}s]', *a, flush=True)


def sha_fold(gid):
    return int.from_bytes(hashlib.sha256(f'p137-npx-fold{gid}'.encode()).digest()[:8], 'big') % 5


def file_sha(p):
    return R.file_sha(p)


# ---------------------------------------------------------------- 割り
def ksplit():
    return pd.read_parquet(os.path.join(PR0, 'p137/k_split.parquet'))


def seal_sets():
    return json.load(open(os.path.join(PR0, 'p137/k_seal_sets.json')))


def cross_of(split_id, half):
    ks = ksplit()
    assert split_id in RULE['seal']['splits_used'], split_id
    return R.CrossSplit(split_id, half, frozenset(ks.key[ks[split_id] == half]), frozenset(ks.key[ks[split_id] != half]))


def parse_arm(name):
    """'A_prime' → None、'NPX_r1_h0' → ('p137-npx-r1', 0)"""
    if name == 'A_prime':
        return None
    if name.startswith('FLOOR_'):          # K-floor: 'FLOOR_3_a' → ('floor', 3, 'a')
        _, k, sd = name.split('_')
        assert sd in ('a', 'b') and 0 <= int(k) < 5, name
        return 'floor', int(k), sd
    if name in ('NP_full', 'NP_full_det'):  # 段 2: 241 を全部学ぶ (final_train)。_det は決定性の確かめ (台帳に足さない)
        return 'final', name
    if name == 'E180C1':                    # 記述の腕 (考察レビュー 1 巡目 M1): A′ + enveda-180 の C1 の正例 (133 の D_T − D_T−c1 と同じ足し方)
        return 'e180c1', name
    assert name.startswith('NPX_') or name.startswith('NPXG_') or name.startswith('NPXN_'), name
    _, r, h = name.split('_')
    return f'p137-npx-{r}', int(h[1:])


# ---------------------------------------------------------------- 記述の腕 NPX_glp (腕の名前 NPXG_<r>_h<0|1>、§2.3)
# np の学習の行の GLACIER・ICEBERG の 8 列を、問いの中の候補の間で同じ並べ替えで入れ替える (欠けにしない)。
# 並べ替えは問いごとに rng = default_rng(sha256('p137-glp' + qid) の先頭 8 byte)。H の行と採点の表は替えない
GLP_COLS = ['gl_z', 'gl_rank', 'ice_z', 'ice_rank', 'gl_mrank', 'gl_mgap', 'ice_mrank', 'ice_mgap']


def glp_permute(Nt):
    Nt = Nt.reset_index(drop=True).copy()
    before = Nt[GLP_COLS].to_numpy(copy=True)
    for q, ix in Nt.groupby('qid').indices.items():
        if len(ix) < 2:
            continue
        sd = int.from_bytes(hashlib.sha256(f'p137-glp{q}'.encode()).digest()[:8], 'big')
        p = np.random.default_rng(sd).permutation(len(ix))
        Nt.loc[ix, GLP_COLS] = before[ix][p]
    after = Nt[GLP_COLS].to_numpy()
    same = np.isclose(np.nan_to_num(before, nan=-9e9), np.nan_to_num(after, nan=-9e9)).all(1)
    info = dict(glp_cols=GLP_COLS, glp_rows=int(len(Nt)), glp_rows_changed=int((~same).sum()),
                glp_y_row_changed=int((~same[Nt.y_mk.astype(bool).values]).sum()), glp_y_rows=int(Nt.y_mk.astype(bool).sum()))
    assert info['glp_rows_changed'] > 0.5 * len(Nt), ('並べ替えで行が動かない', info)
    return Nt, info


# ---------------------------------------------------------------- K-floor の割り (値の前に固定、11-10 の 5 人目の runner)
# 単位 = H の分子の正解 (p096 h truth の key) の roles_v2 の塊 (structs.parquet の cluster、870 塊 / 910 分子 / 1,137 問い)。
# 割り k = 0..4: 塊の名前を sort して np.random.default_rng(137000 + k) で並べ替え、先頭の半分 (⌊n/2⌋) を a、残りを b
def h_cluster():
    tr = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet'), columns=['molecule_id', 'key'])
    tr['molecule_id'] = tr.molecule_id.astype(str)
    TT = pd.read_parquet(os.path.join(P133, 'train.parquet'), columns=['molecule_id', 'kind'])
    tr = tr[tr.molecule_id.isin(set(TT.molecule_id[TT.kind == 'H'].astype(str)))]      # truth の重複 id (8) は H の外か assert で
    assert (tr.groupby('molecule_id').key.nunique() == 1).all()
    tk = tr.drop_duplicates('molecule_id').set_index('molecule_id').key
    S = pd.read_parquet(R.RV / 'structs.parquet', columns=['key', 'cluster']).drop_duplicates('key').set_index('key').cluster
    return tk.map(S)


def floor_half(k):
    TT = pd.read_parquet(os.path.join(P133, 'train.parquet'), columns=['molecule_id', 'kind'])
    mids = sorted(set(TT.molecule_id[TT.kind == 'H'].astype(str)))
    cl = sorted(set(h_cluster().reindex(mids)))
    assert len(cl) == 870 and all(isinstance(c, str) and c for c in cl), len(cl)
    p = np.random.default_rng(137000 + k).permutation(len(cl))
    return set(np.array(cl)[p[:len(cl) // 2]])


# ---------------------------------------------------------------- prep
def ev1_meta():
    M = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet'), columns=['molecule_id', 'group_id', 'key', 'source', 'layer'])
    M['molecule_id'] = M.molecule_id.astype(str)
    return M


def stage_prep():
    os.makedirs(OUT, exist_ok=True); os.makedirs(EV, exist_ok=True)
    feats, _ = FA.feats_mono()
    TT = pd.read_parquet(os.path.join(P133, 'train.parquet'))
    M = ev1_meta()
    ks = ksplit()
    assert set(ks.key) == R.np_keys(), 'k_split の 241 と台帳の np が違う'
    Mn = M[M.source == 'np_examples'].merge(ks[['key', 'grp']], on='key', how='left', validate='1:1')
    assert len(Mn) == 241 and Mn.grp.notna().all() and Mn.molecule_id.is_unique
    LY = pickle.load(open(os.path.join(P133, 'lanes_ymk.pkl'), 'rb'))
    F = pd.read_parquet(os.path.join(F4.FEAT, 'ev1.parquet'))
    F['molecule_id'] = F.molecule_id.astype(str)
    assert len(LY['ev1']) == len(F)
    F['y_mk'] = LY['ev1']
    F = F[F.molecule_id.isin(set(Mn.molecule_id))].copy()
    assert F.molecule_id.nunique() == 241, ('np の分子が表に揃わない', F.molecule_id.nunique())
    g = F.groupby('molecule_id').agg(n=('key', 'size'), pos=('y_mk', 'any'), e1=('e1_ok', 'any'), npos=('y_mk', 'sum'))
    rep = dict(prop='PROP-137', stage='段 0 K-agg prep (np の問いの行)', n_mol=241, n_rows=int(len(F)),
               no_cand=int((g.n == 0).sum()), no_truth=int((~g.pos).sum()), no_e1=int((~g.e1).sum()), two_truth_rows=int((g.npos > 1).sum()),
               rows_y_ne_ymk=int((F.y.astype(bool) != F.y_mk).sum()), cand_per_q=g.n.describe().round(2).to_dict())
    assert rep['no_truth'] <= 0.05 * 241, ('np の問いで正解の行なし > 5%', rep['no_truth'])
    use = set(g.index[g.pos & g.e1])          # hx と同じ使える問いの定義 (正解の行 ∧ e1_ok の行)
    rep['usable'] = len(use)
    F = F[F.molecule_id.isin(use)].copy()
    gm = dict(zip(Mn.molecule_id, Mn.grp)); gid = dict(zip(Mn.molecule_id, Mn.group_id)); kk = dict(zip(Mn.molecule_id, Mn.key))
    F['qid'] = 'np:' + F.molecule_id
    F['lane'] = 'np'; F['kind'] = 'np'; F['layer'] = 'C1'; F['grp'] = 0
    F['group_id'] = F.molecule_id.map(gid).astype('int64')
    F['cluster'] = 'np:' + F.molecule_id.map(gm).astype(str)          # K-split の群 (代表の key)
    F['f'] = F.molecule_id.map(lambda m: sha_fold(gm[m])).astype(int)
    F['ctx_q'] = -1; F['r3'] = False
    F['e1__mass_ppm_r3'] = F.e1__mass_ppm; F['e1__mass_ppm_rank_r3'] = F.e1__mass_ppm_rank
    F['np_key'] = F.molecule_id.map(kk)
    for c in TT.columns:
        assert c in F.columns, ('np の行に無い列', c)
    F = F[list(TT.columns) + ['np_key']].reset_index(drop=True)
    for c in feats:
        assert np.isfinite(F[c].fillna(0).values).all(), ('無限の値', c)
    # 列の dtype を 133 の表に合わせる
    for c in TT.columns:
        if F[c].dtype != TT[c].dtype:
            F[c] = F[c].astype(TT[c].dtype)
    assert F.groupby('qid').y_mk.any().all()
    assert F.groupby('group_id').f.nunique().max() == 1 and F.groupby('cluster').f.nunique().max() == 1
    rep['fold_counts'] = {int(k): int(v) for k, v in F.drop_duplicates('qid').f.value_counts().sort_index().items()}
    # ---- K-seal (c): H・hx の問いと np の key の重なり 0 (学習の表の入口)
    trh = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet'), columns=['key'])
    trx = pd.read_parquet(os.path.join(FA.HX, 'truth.parquet'), columns=['key'])
    ov = dict(h=len(set(trh.key) & R.np_keys()), hx=len(set(trx.key) & R.np_keys()),
              train_table=len(set(TT.key[TT.y_mk.astype(bool)]) & R.np_keys()))
    rep['h_np_key_overlap'] = ov
    assert not any(ov.values()), ('H・hx の問いと np の key が重なる', ov)
    F.to_parquet(os.path.join(OUT, 'np_rows.parquet'), index=False)
    rep['np_rows_sha'] = file_sha(os.path.join(OUT, 'np_rows.parquet'))
    json.dump(rep, open(os.path.join(EV, 'fit_x_prep.json'), 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('prep', rep)


# ---------------------------------------------------------------- arm
def build_T(name):
    arms = pickle.load(open(os.path.join(P133, 'arms.pkl'), 'rb'))
    d = arms['A_prime']
    TT = pd.read_parquet(os.path.join(P133, 'train.parquet'))
    T = TT[TT.qid.isin(set(d['qids']))].reset_index(drop=True)
    assert T.qid.nunique() == len(set(d['qids'])) == 1137
    T['wq'] = T.qid.map(d['wq']).astype(float)
    assert T.wq.notna().all() and (T.wq == 1.0).all()
    cx = parse_arm(name)
    info = dict(n_h_q=int(T.qid.nunique()))
    if cx is None:
        return T, None, info
    if cx[0] == 'floor':
        half = floor_half(cx[1])
        cl = T.molecule_id.astype(str).map(h_cluster())
        assert cl.notna().all()
        on = cl.isin(half).values if cx[2] == 'a' else ~cl.isin(half).values
        T = T[on].reset_index(drop=True)
        info.update(floor_k=cx[1], floor_side=cx[2], n_h_q=int(T.qid.nunique()), n_cluster=int(cl[on].nunique()),
                    n_q_by_layer=T.drop_duplicates('qid').layer.value_counts().to_dict())
        return T, None, info
    if cx[0] == 'e180c1':
        # 133 の arms.pkl の D_T の e180c1 の問い (2,168) を、D_T と同じ問いの重み wq・層 C1 の中の enveda-180 の割合 t = T_E180 で足す
        dt = arms['D_T']
        eq = set(TT.qid[TT.kind == 'e180c1']) & set(dt['qids'])
        Te = TT[TT.qid.isin(eq)].reset_index(drop=True)
        Te['wq'] = Te.qid.map(dt['wq']).astype(float)
        assert Te.qid.nunique() == 2168 and Te.wq.notna().all() and (Te.grp == 1).all() and (Te.layer == 'C1').all(), Te.qid.nunique()
        ek = set(Te.key[Te.y_mk.astype(bool)])
        assert not (ek & R.np_keys()), ('enveda-180 の C1 の正解に np の key', len(ek & R.np_keys()))
        T = pd.concat([T, Te[T.columns]], ignore_index=True)
        info.update(n_e180c1_q=int(Te.qid.nunique()), n_e180c1_rows=int(len(Te)), t_layer={'C1': FA.T_E180})
        return T, None, info
    NPR = pd.read_parquet(os.path.join(OUT if os.path.exists(os.path.join(OUT, 'np_rows.parquet')) else os.path.join(PR0, 'p137/fit'), 'np_rows.parquet'))
    if cx[0] == 'final':
        C = R.FinalTrain(R.np_keys())
        Nt = NPR.drop(columns=['np_key']).copy()
        Nt['wq'] = 1.0
        assert set(NPR.np_key) == set(R.np_keys()) and Nt.qid.nunique() == 241, ('np の 241 の問いが揃わない', Nt.qid.nunique())
        T = pd.concat([T, Nt[T.columns]], ignore_index=True)
        info.update(n_np_q=int(Nt.qid.nunique()), n_np_rows=int(len(Nt)), split_id='final', final_sha=C.sha())
        return T, C, info
    C = cross_of(*cx)
    Nt = NPR[NPR.np_key.isin(C.train_np)].drop(columns=['np_key']).copy()
    Nt['wq'] = 1.0                 # np の 1 問い = H の C1 の 1 問いと同じ (層 C1・grp 0 の中で wq に比例)
    assert Nt.qid.nunique() == len(C.train_np & set(NPR.np_key)), ('学習側の np の問いが揃わない', Nt.qid.nunique(), len(C.train_np))
    if name.startswith('NPXG_'):
        Nt, gi = glp_permute(Nt)
        info.update(gi)
    T = pd.concat([T, Nt[T.columns]], ignore_index=True)
    info.update(n_np_q=int(Nt.qid.nunique()), n_np_rows=int(len(Nt)), split_id=C.split_id, half=C.half, cross_sha=C.sha())
    return T, C, info


def seal_check(T, C, name):
    """学習の入口の封印: H の正解の key (dev・final でない) + 学習側の np の key を交差の例外つきで"""
    trh = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet'), columns=['molecule_id', 'key', 'smiles'])
    hq = set(T.molecule_id[T.kind == 'H'].astype(str))
    trh = trh[trh.molecule_id.astype(str).isin(hq)]
    keys = list(trh.key)
    sm = dict(zip(trh.key, trh.smiles))
    if name == 'E180C1':
        trx = pd.read_parquet(os.path.join(FA.HX, 'truth.parquet'), columns=['molecule_id', 'key', 'smiles'])
        trx = trx[trx.molecule_id.astype(str).isin(set(T.molecule_id[T.kind == 'e180c1'].astype(str)))]
        assert trx.molecule_id.nunique() > 0 and not (set(trx.key) & R.np_keys())
        keys += list(trx.key); sm.update(zip(trx.key, trx.smiles))
    if isinstance(C, R.FinalTrain):
        keys += sorted(C.np_keys)
        rep = R.assert_sealed_queries_x(keys, where=f'p137 fit_x {name} の学習の問い', smiles=sm, final=C)
        assert sorted(rep['near']) == sorted(seal_sets()['near_full']), ('near が K-seal の near_full と違う', rep['near'])
        return rep
    if C is not None:
        npk = sorted(C.train_np)
        keys += npk
    rep = R.assert_sealed_queries_x(keys, where=f'p137 fit_x {name} の学習の問い', smiles=sm, cross=C)
    if C is not None:
        ss = seal_sets()['near'][f'{C.split_id}/{C.half}']
        assert sorted(rep['near']) == sorted(ss), ('near が K-seal の数えと違う', rep['near'], ss)
    return rep


def stage_arm(name, nseed, do_oof):
    import lightgbm as lgb
    feats, mv = FA.feats_mono()
    T, C, info = build_T(name)
    FIN = isinstance(C, R.FinalTrain)
    srep = seal_check(T, C, name)
    seeds = SEEDS16[:nseed]
    AD = os.path.join(OUT, 'arms', name); MD = os.path.join(AD, 'models')
    os.makedirs(MD, exist_ok=True); os.makedirs(os.path.join(EV, 'arms'), exist_ok=True)
    pj = os.path.join(EV, 'arms', f'{name}.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    res = dict(arm=name, info=info, seal={k: v for k, v in srep.items() if k != 'near'}, near=srep.get('near'), seeds=seeds,
               threads=int(os.environ.get('CASMI_MAX_WORKERS', 0)), lightgbm=lgb.__version__)
    t = dict(info.get('t_layer', {}))
    # ---- 木の数 (133 の stage_arm と同じ: seed 7 の 5 割り、valid = その割りの全部の問い = H と np)
    #      NPXN (NPX@nA′、考察レビュー 1 巡目 M1) は木の数を A′ の数に固定し、早期停止と OOF を飛ばす (θ は同じ割りの NPX の θ を借りる)
    if name.startswith('NPXN_'):
        nb = None
        n = int(json.load(open(os.path.join(EV, 'arms', 'A_prime.json')))['n_trees'])
        assert n == 224, n
        do_oof = False
    else:
        nb = []
        for k in range(5):
            b = FA.train(T[T.f != k], feats, mv, 7, None, t, V=T[T.f == k])
            nb.append(int(b.best_iteration))
        n = max(1, int(np.median(nb)))
    res.update(n_trees=n, n_trees_by_fold=nb)
    log(name, 'trees', n, nb)
    # ---- OOF (先頭 8 seed)。H の行は oof.pkl (stage_guard の形)、np の行は oof_np.pkl (θ の併記だけ、印 oof_es_only)
    if do_oof:
        hi = np.where(T.kind.values == 'H')[0]
        ni = np.where(T.kind.values == 'np')[0]
        oof, oofn = {}, {}
        for sd in SEEDS8:
            pr_, rw_ = np.full(len(T), np.nan), np.full(len(T), np.nan)
            for k in range(5):
                b = FA.train(T[T.f != k], feats, mv, sd, None, t, V=T[T.f == k])
                ev = np.where(T.f.values == k)[0]
                pr_[ev] = b.predict(T.iloc[ev][feats], num_iteration=b.best_iteration)
                rw_[ev] = b.predict(T.iloc[ev][feats], num_iteration=b.best_iteration, raw_score=True)
            oof[sd] = (pr_[hi], rw_[hi]); oofn[sd] = (pr_[ni], rw_[ni])
            log(name, 'oof', sd)
        assert all(np.isfinite(v[0]).all() for v in oof.values())
        pickle.dump(dict(oof=oof, qid=T.qid.values[hi], key=T.key.values[hi], molecule_id=T.molecule_id.values[hi]),
                    open(os.path.join(AD, 'oof.pkl'), 'wb'))
        if len(ni):
            pickle.dump(dict(oof=oofn, qid=T.qid.values[ni], key=T.key.values[ni], molecule_id=T.molecule_id.values[ni], oof_es_only=True),
                        open(os.path.join(AD, 'oof_np.pkl'), 'wb'))
        res['oof'] = dict(n_h_rows=int(len(hi)), n_np_rows_excluded=int(len(ni)), n_np_q_excluded=int(pd.Series(T.qid.values[ni]).nunique()))
    # ---- 全部の学習と予測
    FL = FA.lane_frames(feats)
    pred = {l: {} for l in FA.LANES}
    msha = {}
    for sd in seeds:
        b = FA.train(T, feats, mv, sd, n, t)
        assert b.current_iteration() == n
        fn = f's{sd}.txt' if C is None else (f'{name}_finaltrain_s{sd}.txt' if FIN else f'{name}_crossonly_s{sd}.txt')
        mp = os.path.join(MD, fn)
        b.save_model(mp)
        if FIN:
            if TRY or name == 'NP_full_det':   # 決定性の確かめの写しは台帳に足さない (sha は NP_full と同じはず)
                msha[fn] = file_sha(mp)
            else:
                msha[fn] = R.register_weight(mp, 'final_train', learned=C.np_keys, near=set(srep['near']),
                                             meta=dict(prop='PROP-137', arm=name, split_id='final', seed=sd, n_trees=n))
                assert R.weight_kind(mp)[0] == 'final_train'
        elif C is not None:
            if TRY:     # 試しの重みは台帳に足さない (台帳の追記は本番の重みだけ)
                msha[fn] = file_sha(mp)
            else:
                msha[fn] = R.register_weight(mp, 'cross_only', learned=C.train_np, near=set(srep['near']),
                                             meta=dict(prop='PROP-137', arm=name, split_id=C.split_id, half=C.half, seed=sd, n_trees=n))
                assert R.weight_kind(mp)[0] == 'cross_only'
        else:
            msha[fn] = file_sha(mp)
        for l, F in FL.items():
            pred[l][sd] = (b.predict(F[feats]), b.predict(F[feats], raw_score=True))
        log(name, 'seed', sd)
    pickle.dump(dict(pred=pred, seeds=seeds, n_trees=n), open(os.path.join(AD, 'pred.pkl'), 'wb'))
    res['models'] = msha
    res['secs'] = round(time.time() - T0, 1)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log(name, '済み', res['secs'])


# ---------------------------------------------------------------- θ (133 の stage_guard の規則をそのまま 1 本の C に)
_HX = {}


def h_x_y():
    if 'X' not in _HX:
        import guard as GD
        X, base, cnt = GD.h_x()
        TT = pd.read_parquet(os.path.join(P133, 'train.parquet'), columns=['qid', 'key', 'kind', 'y_mk'])
        th = TT[TT.kind == 'H']
        ym = dict(zip(zip(th.qid, th.key), th.y_mk))
        inT = np.array([(q, k) in ym for q, k in zip(X.qid, X.key)])
        X = X.copy(); X['y'] = [bool(ym.get((q, k), False)) for q, k in zip(X.qid, X.key)]
        _HX.update(X=X, inT=inT)
    return _HX['X'], _HX['inT']


def theta_of(oof_path):
    import guard as GD
    X, inT = h_x_y()
    o = pickle.load(open(oof_path, 'rb'))
    rows = np.full(len(X), False)
    ix = {(q, k): i for i, (q, k) in enumerate(zip(X.qid, X.key)) if inT[i]}
    pos_ = np.array([ix[(q, k)] for q, k in zip(o['qid'], o['key'])])        # np の行が混ざると KeyError (H の行だけの oof.pkl)
    assert len(set(pos_)) == len(pos_)
    rows[pos_] = True
    oofd = {}
    for sd, (p_, r_) in o['oof'].items():
        pp = np.full(len(X), np.nan); rr_ = np.full(len(X), np.nan)
        pp[pos_] = p_; rr_[pos_] = r_
        oofd[sd] = (pp, rr_)
    bm = pd.Series(rows, index=X.index)
    pm = np.nanmean([oofd[sd][0] for sd in oofd], 0); rm = np.nanmean([oofd[sd][1] for sd in oofd], 0)
    _, info = D.ranked_oof(X, bm, pm, rm)
    g = info.gap[(info.e_pos >= 2) & info.gap.notna()]
    grid = [0.0] + [float(np.quantile(g, q)) for q in (0.25, 0.5, 0.75, 0.9)] + [float('inf')]
    hv = D.half_of(X[bm])
    cur, _ = GD.curve_h(X, bm, oofd, sorted(oofd), grid, hv)
    ch = [cur[i]['choose']['D_H'] for i in range(len(grid))]
    isel = next(i for i in range(len(grid)) if ch[i] >= max(ch) - 1e-12)
    rd = cur[isel]['read']['D_H']
    fb = isel in (0, len(grid) - 1) or rd <= 0
    return dict(grid=grid, theta_sel=TL[isel], theta_rule_value=grid[isel], read_D_H=rd, choose_D_H=dict(zip(TL, ch)),
                theta_fallback=bool(fb), theta_value=(THETA_A if fb else grid[isel]), theta_q50=grid[2], n_h_q=int(X[bm].qid.nunique()))


# ---------------------------------------------------------------- まとめた C の採点 (133 lb_c0.py (c) の作り)
_FE = {}


def fe_ev1():
    return fe_lane('ev1')


def fe_lane(lane):
    """lane の δ の表 (p134/feat/<lane>) に e1w の点と casmi.metric の key の正解の旗 (133 の lanes_ymk) を付ける"""
    if lane not in _FE:
        import guard as GD
        LY = pickle.load(open(os.path.join(P133, 'lanes_ymk.pkl'), 'rb'))
        Fe = pd.read_parquet(os.path.join(F4.FEAT, f'{lane}.parquet'), columns=['molecule_id', 'key', 'mkey', 'A_a_rank', 'smiles', 'e1_raw', 'e1_rank', 'e1_gap', 'y'])
        Fe['molecule_id'] = Fe.molecule_id.astype(str)
        Fe = GD.attach_e1(Fe, lane); Fe['y'] = LY[lane]
        assert Fe.y.any()
        _FE[lane] = Fe
    return _FE[lane]


def rr_agg(s_bar, r_bar, th, ke, lane='ev1'):
    """(守りつき RR, 守りなし RR, 発火の旗) を ke (lane の分子の並び、既定 EV1) で"""
    from c127.guard import ranked_table, guard
    Fe = fe_lane(lane)
    Dd = pd.DataFrame(dict(m=Fe.molecule_id.values, s=s_bar, r=r_bar, a=Fe.A_a_rank.values, k=Fe.mkey.fillna('#' + Fe.key).values,
                           e1top=(Fe.e1_rank == 1).values, y=Fe.y.values, smiles=Fe.smiles.values))
    Rt = ranked_table(Dd)
    mids = sorted(set(Fe.molecule_id))
    Xon, info = guard(Rt, th); Xoff, _ = guard(Rt, 0.0)
    pon = dict(zip(mids, JA_tpos(Xon, mids))); poff = dict(zip(mids, JA_tpos(Xoff, mids)))
    fire = info.fire.reindex(ke).fillna(False).values.astype(bool)
    p0 = np.array([poff.get(m, 0) for m in ke])
    return FT.rr([pon.get(m, 0) for m in ke]), FT.rr(list(p0)), fire, p0


def JA_tpos(Xg, mids):
    t = Xg[Xg.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
    return np.where((t >= 1) & (t <= 25), t, 0)


def load_pred(name):
    return pickle.load(open(os.path.join(OUT, 'arms', name, 'pred.pkl'), 'rb'))


def score_mask(E, C, near):
    """C で採点してよい分子 (学んだ np・near を除く) の旗と、assert_scorable の key"""
    k = E.key.values
    ok = ~np.isin(k, list(C.train_np | set(near)))
    return ok


# ---- 全体の作業 (Pool の子で使う): 腕ごとの s・r の束
_W = {}


def _init(payload):
    _W.update(payload)


def _one_split(ix):
    """1 回の 8 / 8 の分け: 両側の (腕ごとの守りつき・なしの RR) を返す"""
    a_idx, b_idx = _W['splits'][ix]
    out = []
    for side in (a_idx, b_idx):
        o = {}
        for c, (P_, R_, th) in _W['cs'].items():
            on, off, _f, _p = rr_agg(P_[side].mean(0), R_[side].mean(0), th, _W['ke'])
            o[c] = (on, off)
        out.append(o)
    return out


def combine(E, rr0, rr1, C0, C1, n0, n1):
    """交差の 2 本 (半分 0 を学んだ C0・半分 1 を学んだ C1) の分子ごとの RR を 1 本に。
    np の学習側・near は学んでいない側だけ、ほかは 2 本の平均。両側に近い分子は外す集合 (空) で assert"""
    k = E.key.values
    use0 = ~np.isin(k, list(C0.train_np | set(n0)))
    use1 = ~np.isin(k, list(C1.train_np | set(n1)))
    assert (use0 | use1).all(), ('どちらの C でも採点できない分子', int((~(use0 | use1)).sum()))
    w0 = use0.astype(float); w1 = use1.astype(float)
    return (w0 * rr0 + w1 * rr1) / (w0 + w1), use0, use1


def stage_kagg():
    import lightgbm as lgb
    pj = os.path.join(EV, 'kagg.json')
    assert not os.path.exists(pj), f'{pj} は書き済み'
    rep = dict(prop='PROP-137', stage='段 0 K-agg (まとめた C の採点・A′ の identity・θ・τ)', rule='experiments/evidence/p137-rule/rules.json')
    # ---- (1) A′ の identity: 133 の pred.pkl・木・θ と全桁
    A133 = pickle.load(open(os.path.join(P133, 'arms', 'A_prime', 'pred.pkl'), 'rb'))
    Aa = load_pred('A_prime')
    assert Aa['seeds'] == SEEDS16 and A133['seeds'] == SEEDS8
    idm = {}
    for l in FA.LANES:
        for sd in SEEDS8:
            p1, r1 = A133['pred'][l][sd]; p2, r2 = Aa['pred'][l][sd]
            idm[f'{l}|{sd}'] = float(max(np.abs(p1 - p2).max(), np.abs(r1 - r2).max()))
    msame = {}
    for sd in SEEDS8:
        a = os.path.join(P133, 'arms', 'A_prime', 'models', f's{sd}.txt'); b = os.path.join(OUT, 'arms', 'A_prime', 'models', f's{sd}.txt')
        tr = lambda s: s[s.index('Tree=0'):s.index('end of trees')]   # noqa: E731
        msame[sd] = dict(sha=file_sha(a) == file_sha(b), trees=tr(open(a).read()) == tr(open(b).read()))
    rep['identity_A_prime'] = dict(pred_max_abs=max(idm.values()), n_trees=Aa['n_trees'], n_trees_133=A133['n_trees'],
                                   models_trees_equal=all(v['trees'] for v in msame.values()), models_sha_equal=all(v['sha'] for v in msame.values()))
    assert rep['identity_A_prime']['pred_max_abs'] == 0.0 and Aa['n_trees'] == A133['n_trees'] and rep['identity_A_prime']['models_trees_equal'], rep['identity_A_prime']
    log('identity A′', rep['identity_A_prime'])
    # ---- (2) θ
    names = ['A_prime', 'NPX_r1_h0', 'NPX_r1_h1']
    TH = {}
    for nm in names:
        TH[nm] = theta_of(os.path.join(OUT, 'arms', nm, 'oof.pkl'))
        log('θ', nm, TH[nm]['theta_sel'], TH[nm]['theta_value'], 'fallback', TH[nm]['theta_fallback'])
    g133 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p133-s2/guard.json')))['arms']['A_prime']
    rep['identity_theta_A'] = dict(ours=TH['A_prime']['theta_value'], p133=g133['theta_value'], rule=THETA_A, sel=TH['A_prime']['theta_sel'])
    assert TH['A_prime']['theta_value'] == g133['theta_value'] == THETA_A, rep['identity_theta_A']
    rep['theta'] = TH
    rep['theta_not_q50'] = [nm for nm in names if TH[nm]['theta_sel'] != 'q50']
    # ---- (3) 分子の枠
    E = JA.ev1_frame_ext()
    M = ev1_meta().set_index('molecule_id')
    E['key'] = M.key.reindex(E.molecule_id).values
    assert E.key.notna().all()
    ke = list(E.molecule_id)
    lay = E.layer.values
    src = E.source.values
    m_np = (lay == 'C1') & (src == 'np_examples'); m_un = (lay == 'C1') & (src == 'dev_np_c1')
    assert m_np.sum() == 241 and m_un.sum() == 250
    C0, C1 = cross_of('p137-npx-r1', 0), cross_of('p137-npx-r1', 1)
    ss = seal_sets()['near']
    n0, n1 = ss['p137-npx-r1/0'], ss['p137-npx-r1/1']
    assert not (set(ss['p137-npx-r1/0']) & set(ss['p137-npx-r1/1'])), '両側に近い分子 (外す集合は空のはず)'
    # 採点の器の入口 (sha の台帳・学んだ np・near と照らす)
    asc = {}
    for nm, Cx, nn in (('NPX_r1_h0', C0, n0), ('NPX_r1_h1', C1, n1)):
        use = ~np.isin(E.key.values, list(Cx.train_np | set(nn)))
        js = json.load(open(os.path.join(EV, 'arms', f'{nm}.json')))
        for fn in js['models']:
            R.assert_scorable(os.path.join(OUT, 'arms', nm, 'models', fn), set(E.key.values[use]), learned=Cx.train_np, near=set(nn),
                              where=f'K-agg {nm}')
        asc[nm] = dict(n_scored=int(use.sum()), n_models=len(js['models']))
    try:
        R.assert_scorable(os.path.join(OUT, 'arms', 'NPX_r1_h0', 'models', f'NPX_r1_h0_crossonly_s7.txt'), set(E.key.values), learned=C0.train_np,
                          near=set(n0), where='負の確かめ')
        asc['negative'] = 'FAIL (学んだ np を採点できた)'
    except R.SealedError as e:
        asc['negative'] = f'ok: {e}'
    assert asc['negative'].startswith('ok'), asc
    rep['scorable'] = asc
    # ---- (4) 予測の束
    PS = {}
    for nm in names:
        pr = load_pred(nm)
        assert pr['seeds'] == SEEDS16, (nm, pr['seeds'])
        PS[nm] = (np.vstack([pr['pred']['ev1'][sd][0] for sd in SEEDS16]), np.vstack([pr['pred']['ev1'][sd][1] for sd in SEEDS16]), TH[nm]['theta_value'])
        rep.setdefault('trees', {})[nm] = pr['n_trees']
    i8 = np.arange(8)
    AGG = {}
    for nm in names:
        P_, R_, th = PS[nm]
        on, off, fire, p0 = rr_agg(P_[i8].mean(0), R_[i8].mean(0), th, ke)
        AGG[nm] = dict(on=on, off=off, fire=fire, p0=p0)
    # 133 の lb_c0 の A′ のまとめた C と照らす
    c0 = pd.read_parquet(os.path.join(PR, 'p133/lb/c0/ev1_agg.parquet')).set_index('molecule_id')
    rep['identity_agg_A_vs_p133_c0'] = dict(on=float(np.abs(AGG['A_prime']['on'] - c0['A_prime+g'].reindex(ke).values).max()),
                                            off=float(np.abs(AGG['A_prime']['off'] - c0['A_prime'].reindex(ke).values).max()))
    assert max(rep['identity_agg_A_vs_p133_c0'].values()) < 1e-12, rep['identity_agg_A_vs_p133_c0']
    x_on, u0, u1 = combine(E, AGG['NPX_r1_h0']['on'], AGG['NPX_r1_h1']['on'], C0, C1, n0, n1)
    x_off, _, _ = combine(E, AGG['NPX_r1_h0']['off'], AGG['NPX_r1_h1']['off'], C0, C1, n0, n1)
    rep['combine'] = dict(n_only_h0=int((u0 & ~u1).sum()), n_only_h1=int((u1 & ~u0).sum()), n_both=int((u0 & u1).sum()))
    # ---- (5) 対の差 (まとめた C、τ 0 で塊の bootstrap)
    A2 = {'NPX_r1+g': np.vstack([x_on, x_on]), 'A_prime+g': np.vstack([AGG['A_prime']['on']] * 2),
          'NPX_r1': np.vstack([x_off, x_off]), 'A_prime': np.vstack([AGG['A_prime']['off']] * 2)}

    def pairs(a, b):
        out = JA.pair(E, A2, a, b)
        o = {k: {kk: out[k][kk] for kk in ('pt', 'lo', 'hi', 'se', 'n') if kk in out[k]} for k in out}
        for nm_, mk in (('np', m_np), ('unused', m_un)):
            r = JA.pair(E, A2, a, b, mask=mk, cells=('C1',)).get('C1')
            o[nm_] = {kk: r[kk] for kk in ('pt', 'lo', 'hi', 'se', 'n') if kk in r}
        return o
    rep['pair_agg'] = {'NPX_r1+g-A_prime+g': pairs('NPX_r1+g', 'A_prime+g'), 'NPX_r1-A_prime': pairs('NPX_r1', 'A_prime')}
    # 水準
    def lv(v):
        o = {c: float(v[lay == c].mean()) for c in LAY}
        o['np'] = float(v[m_np].mean()); o['unused'] = float(v[m_un].mean()); o['D_EV1'] = float(sum(F4.W[c] * o[c] for c in F4.W))
        return o
    rep['level_agg'] = {'A_prime+g': lv(AGG['A_prime']['on']), 'A_prime': lv(AGG['A_prime']['off']), 'NPX_r1+g': lv(x_on), 'NPX_r1': lv(x_off)}
    # 守りの記録 (発火・C2b の上書き・C1 の戻し)
    gr = {}
    for nm in names:
        a = AGG[nm]
        gr[nm] = dict(fire_rate={c: float(a['fire'][lay == c].mean()) for c in LAY},
                      overwrite={c: int(((a['p0'] == 1) & a['fire'])[lay == c].sum()) for c in LAY})
    rep['guard_counts'] = gr
    # ---- (6) まとめた C と seed の平均 (先頭 8 本、seed ごとに同じ NB の作りで守り)
    seedavg = {}
    for nm in names:
        P_, R_, th = PS[nm]
        ons, offs = [], []
        for i in range(8):
            on, off, _f, _p = rr_agg(P_[i], R_[i], th, ke)
            ons.append(on); offs.append(off)
        seedavg[nm] = (np.mean(ons, 0), np.mean(offs, 0))
    xs_on, _, _ = combine(E, seedavg['NPX_r1_h0'][0], seedavg['NPX_r1_h1'][0], C0, C1, n0, n1)
    xs_off, _, _ = combine(E, seedavg['NPX_r1_h0'][1], seedavg['NPX_r1_h1'][1], C0, C1, n0, n1)
    rep['agg_minus_seedavg'] = {'A_prime+g': {k: rep['level_agg']['A_prime+g'][k] - v for k, v in lv(seedavg['A_prime'][0]).items()},
                                'A_prime': {k: rep['level_agg']['A_prime'][k] - v for k, v in lv(seedavg['A_prime'][1]).items()},
                                'NPX_r1+g': {k: rep['level_agg']['NPX_r1+g'][k] - v for k, v in lv(xs_on).items()},
                                'NPX_r1': {k: rep['level_agg']['NPX_r1'][k] - v for k, v in lv(xs_off).items()}}
    rep['pair_seedavg_pt'] = {'NPX_r1+g-A_prime+g': {k: lv(xs_on)[k] - lv(seedavg['A_prime'][0])[k] for k in lv(xs_on)},
                              'NPX_r1-A_prime': {k: lv(xs_off)[k] - lv(seedavg['A_prime'][1])[k] for k in lv(xs_off)}}
    # ---- (7) τ: 16 seed を 8 / 8 に 200 回
    from multiprocessing import Pool
    rng = np.random.default_rng(20261110)
    splits = []
    for _ in range(200):
        p = rng.permutation(16)
        splits.append((np.sort(p[:8]), np.sort(p[8:])))
    nw = int(os.environ.get('CASMI_MAX_WORKERS', 8))
    with Pool(nw, initializer=_init, initargs=(dict(splits=splits, cs=PS, ke=ke),)) as pool:
        res = pool.map(_one_split, range(200), chunksize=4)
    keys_ = ['np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1']
    dd = {g: {k: [] for k in keys_} for g in ('on', 'off')}
    for sides in res:
        dv = []
        for o in sides:
            v = {}
            for g, gi in (('on', 0), ('off', 1)):
                x, _, _ = combine(E, o['NPX_r1_h0'][gi], o['NPX_r1_h1'][gi], C0, C1, n0, n1)
                v[g] = {k: lv(x)[k] - lv(o['A_prime'][gi])[k] for k in keys_}
            dv.append(v)
        for g in ('on', 'off'):
            for k in keys_:
                dd[g][k].append(dv[0][g][k] - dv[1][g][k])
    rep['tau'] = {g: {k: float(np.sqrt(np.mean(np.square(dd[g][k]))) / np.sqrt(2)) for k in keys_} for g in dd}
    rep['tau_method'] = ('16 seed (7..157) を rng 20261110 で 8 / 8 に 200 回。各側でまとめた C (8 本の確率・raw の平均、θ は腕ごとに固定) の '
                         'NPX_r1 − A′ (交差の 2 本を combine) を層・セルごとに出し、両側の差の RMS / √2 = 8 本のまとめた C の対の差の seed の SD')
    rep['s_prior'] = RULE['stage1']['s_prior']
    rep['lightgbm'] = lgb.__version__
    rep['secs'] = round(time.time() - T0, 1)
    os.makedirs(os.path.join(OUT, 'kagg'), exist_ok=True)
    pm = E[['molecule_id', 'layer', 'source']].copy()
    pm['A_prime+g'] = AGG['A_prime']['on']; pm['A_prime'] = AGG['A_prime']['off']; pm['NPX_r1+g'] = x_on; pm['NPX_r1'] = x_off
    pm.to_parquet(os.path.join(OUT, 'kagg', 'ev1_agg_r1.parquet'), index=False)
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('kagg.json', 'τ', rep['tau'])


# ---------------------------------------------------------------- 段 0 K-floor・K-axis と段 1 の判定の共通の枠
def frame():
    E = JA.ev1_frame_ext()
    M = ev1_meta().set_index('molecule_id')
    E['key'] = M.key.reindex(E.molecule_id).values
    assert E.key.notna().all()
    lay = E.layer.values; src = E.source.values
    mk = dict(np=(lay == 'C1') & (src == 'np_examples'), unused=(lay == 'C1') & (src == 'dev_np_c1'),
              test=(lay == 'C1') & (E.c1_samelib.values == 'same=0'), nontest=(lay == 'C1') & (E.c1_samelib.values == 'same>=1'))
    assert mk['np'].sum() == 241 and mk['unused'].sum() == 250 and mk['test'].sum() == 314 and mk['nontest'].sum() == 177
    for c in LAY:
        mk[c] = lay == c
    return E, list(E.molecule_id), mk


def lvx(v, mk):
    o = {k: float(v[m].mean()) for k, m in mk.items()}
    o['D_EV1'] = float(sum(F4.W[c] * o[c] for c in F4.W))
    return o


def agg_arm(nm, th, ke, n=8, lane='ev1', pr=None):
    pr = load_pred(nm) if pr is None else pr
    sd = pr['seeds'][:n]
    P_ = np.vstack([pr['pred'][lane][x][0] for x in sd]); R_ = np.vstack([pr['pred'][lane][x][1] for x in sd])
    on, off, fire, p0 = rr_agg(P_.mean(0), R_.mean(0), th, ke, lane)
    return dict(on=on, off=off, fire=fire, p0=p0, n_trees=pr['n_trees'], s_bar=P_.mean(0), r_bar=R_.mean(0))


def stage_floor():
    pj = os.path.join(EV, 'floor.json'); assert not os.path.exists(pj), pj
    E, ke, mk = frame()
    rep = dict(prop='PROP-137', stage='段 0 K-floor (腕を作る揺れの床)', theta=dict(on=THETA_A, note='A′ の θ に固定 (値の前に決めた、K-floor は θ を選ばない)'),
               unit='H の分子の正解の roles_v2 の塊 870、割り k の rng 137000+k で半分', arms={}, diff={})
    lv = {}
    for k in range(5):
        for sd in 'ab':
            nm = f'FLOOR_{k}_{sd}'
            a = agg_arm(nm, THETA_A, ke)
            js = json.load(open(os.path.join(EV, 'arms', f'{nm}.json')))
            lv[nm] = dict(on=lvx(a['on'], mk), off=lvx(a['off'], mk))
            rep['arms'][nm] = dict(n_trees=a['n_trees'], n_h_q=js['info']['n_h_q'], level=lv[nm])
        for g in ('on', 'off'):
            rep['diff'].setdefault(g, {})[k] = {c: lv[f'FLOOR_{k}_a'][g][c] - lv[f'FLOOR_{k}_b'][g][c] for c in lv[f'FLOOR_{k}_a'][g]}
    rep['floor_rms'] = {g: {c: float(np.sqrt(np.mean([rep['diff'][g][k][c] ** 2 for k in range(5)]))) for c in rep['diff'][g][0]} for g in ('on', 'off')}
    rep['floor_note'] = '差 (a − b) の RMS、5 対。1 本の腕の揺れの SD は RMS/√2。半分の量の腕なので上側の見積もり。s にも門にも入れない (併記だけ)'
    # K-axis: 基準 (A′ と A′+守り) の test 型のマス 314 / それ以外 177
    A = agg_arm('A_prime', THETA_A, ke)
    rep['kaxis_A_prime'] = dict(on=lvx(A['on'], mk), off=lvx(A['off'], mk), def_='JA.ev1_frame_ext の c1_samelib (same=0 が test 型、133 judge_arms L89-98)')
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('floor', rep['floor_rms'])


# ---------------------------------------------------------------- 段 1 の判定の器 (11-10 の 6 人目の runner)
# s1s: s の成分 (SE_boot・τ・SD_split) だけを p137-s0/s1_s.json に書く (点は書かない)。中間物は data/processed/p137/fit/s1/res.pkl
# → rule.py --rule-s で実測の s から確率の表を作り直して p137-rule-s を登録 → s1: 4 つの帯・D(f)・必須の併記 → p137-s1/s1.json
SPL = ['r1', 'r2', 'r3', 'r4', 'r6']
S1D = os.path.join(OUT, 's1')
FGRID = (0.08, 0.10, 0.14, 0.17, 0.19)
VARS = ('on', 'q50', 'off')          # 守りつき (規則の θ・判定に使う)・守りつき (q50 固定、併記)・守りなし
GLANES = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172']
# セルの τ の借り先 (K-agg で測ったのは np・未使用・C1・C2a・C2b・D_EV1 だけ。他は [仮])
TAU_OF = dict(np='np', unused='unused', test='np', nontest='unused', unused_test='unused', C1='C1', C2a='C2a', C2b='C2b',
              D_EV1x='D_EV1', D_EV1_mout='D_EV1')
TAU_MEASURED = ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x')


def s1_cells(E, mk):
    lay = E.layer.values; src = E.source.values
    S = pd.read_parquet(os.path.join(PR, 'splits/roles_v1/structs.parquet'), columns=['group_id', 'in_msg']).drop_duplicates('group_id')
    im = E.group_id.map(dict(zip(S.group_id, S.in_msg)))
    c2 = np.isin(lay, ['C2a', 'C2b'])
    assert im[c2].notna().all(), ('C2 の in_msg が欠ける', int(im[c2].isna().sum()))
    cells = {k: (v, 'C1') for k, v in mk.items() if k in ('np', 'unused', 'test', 'nontest')}
    cells['unused_test'] = (mk['unused'] & mk['test'], 'C1')
    assert cells['unused_test'][0].sum() == 73
    for c in ('C1', 'C2a', 'C2b'):
        cells[c] = (lay == c, c)
    for c in ('C2a', 'C2b'):
        for s_ in sorted(set(src[lay == c])):
            cells[f'{c}|{s_}'] = ((lay == c) & (src == s_), c)
        cells[f'{c}|msg_in'] = ((lay == c) & (im.values == True), c)   # noqa: E712
        cells[f'{c}|msg_out'] = ((lay == c) & (im.values == False), c)  # noqa: E712
    for b in ('ref>100', 'ref11-100', 'ref<=10', 'ref?'):
        m = mk['np'] & (E.c1_ref.values == b)
        if m.any():
            cells[f'np|{b}'] = (m, 'C1')
    return cells


def tau_key(c):
    if c in TAU_OF:
        return TAU_OF[c], c not in TAU_MEASURED
    if c.startswith('np|'):
        return 'np', True
    return c.split('|')[0], True


def s1_points(x, a, cells, lay):
    """分子ごとの RR (腕 x・相手 a) の差をセルごとに平均 (bootstrap なし)。D_EV1^x・(m-out)・D(f)"""
    d = x - a
    o = {c: float(d[m].mean()) for c, (m, _) in cells.items()}
    o['D_EV1x'] = float(sum(F4.W[c] * d[lay == c].mean() for c in F4.W))
    o['D_EV1_mout'] = float(F4.W['C1'] * o['unused'] + sum(F4.W[c] * o[c] for c in F4.W if c != 'C1'))
    for f in FGRID:
        o[f'Df_{f}'] = f * o['np'] + (1 - f) * (o['C2a'] + o['C2b']) / 2
        o[f'DfC1_{f}'] = f * o['C1'] + (1 - f) * (o['C2a'] + o['C2b']) / 2
    return o


def pop_cols(feats):
    """知名度の列 = EV1 の候補の行で pop (log1p SID + log1p PMID) との Spearman |ρ| ≥ 0.5 の C の列 (腕に依らず値の前に決める)"""
    F = pd.read_parquet(os.path.join(F4.FEAT, 'ev1.parquet'), columns=['pop'] + list(feats))
    F = F.sample(n=min(len(F), 200_000), random_state=137)
    rho = F.rank().corr()['pop'].drop('pop')
    return sorted(rho.index[rho.abs() >= 0.5]), {k: round(float(v), 3) for k, v in rho.abs().sort_values(ascending=False).head(12).items()}


def gain_share(nm, cols):
    import lightgbm as lgb
    js = json.load(open(os.path.join(EV, 'arms', f'{nm}.json')))
    sh = []
    for fn in list(js['models'])[:8]:
        b = lgb.Booster(model_file=os.path.join(OUT, 'arms', nm, 'models', fn))
        g = pd.Series(b.feature_importance('gain'), index=b.feature_name())
        sh.append((g / g.sum()).reindex(cols).fillna(0.0))
    return pd.concat(sh, axis=1).mean(axis=1)


def stage_s1s():
    pj = os.path.join(EV, 's1_s.json'); assert not os.path.exists(pj), pj
    os.makedirs(S1D, exist_ok=True)
    feats, _ = FA.feats_mono()
    E, ke, mk = frame()
    lay = E.layer.values
    cells = s1_cells(E, mk)
    KG = json.load(open(os.path.join(EV, 'kagg.json')))
    TAU = dict(on=KG['tau']['on'], q50=KG['tau']['on'], off=KG['tau']['off'])
    ss = seal_sets()['near']
    # ---- θ (規則) と q50、採点の入口
    TH = {'A_prime': dict(theta_value=THETA_A, theta_q50=THETA_A, theta_sel='q50', theta_fallback=False)}
    asc = {}
    for r in SPL:
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            TH[nm] = theta_of(os.path.join(OUT, 'arms', nm, 'oof.pkl'))
            Cx = cross_of(f'p137-npx-{r}', h); nn = ss[f'p137-npx-{r}/{h}']
            use = ~np.isin(E.key.values, list(Cx.train_np | set(nn)))
            js = json.load(open(os.path.join(EV, 'arms', f'{nm}.json')))
            for fn in list(js['models'])[:8]:
                R.assert_scorable(os.path.join(OUT, 'arms', nm, 'models', fn), set(E.key.values[use]), learned=Cx.train_np, near=set(nn),
                                  where=f's1 {nm}')
            asc[nm] = int(use.sum())
            log('θ', nm, TH[nm]['theta_sel'], round(TH[nm]['theta_value'], 4), 'fallback', TH[nm]['theta_fallback'])

    def arm_rr(nm, pr=None):
        a = agg_arm(nm, TH[nm]['theta_value'], ke, pr=pr)
        q = a if TH[nm]['theta_q50'] == TH[nm]['theta_value'] else agg_arm(nm, TH[nm]['theta_q50'], ke, pr=pr)
        return dict(on=a['on'], q50=q['on'], off=a['off'], fire=a['fire'], p0=a['p0'], n_trees=a['n_trees'])
    A = arm_rr('A_prime')
    XR = {v: {} for v in VARS}; USE = {}; GREC = {}
    GREC['A_prime'] = dict(fire_rate={c: float(A['fire'][lay == c].mean()) for c in LAY}, fire_rate_np=float(A['fire'][mk['np']].mean()),
                           overwrite={c: int(((A['p0'] == 1) & A['fire'])[lay == c].sum()) for c in LAY}, n_trees=A['n_trees'])
    PRD = {}
    for r in SPL:
        C0, C1_ = cross_of(f'p137-npx-{r}', 0), cross_of(f'p137-npx-{r}', 1)
        n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
        assert not (set(n0) & set(n1))
        rr = {}
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            PRD[nm] = load_pred(nm)
            rr[h] = arm_rr(nm, PRD[nm])
        for v in VARS:
            XR[v][r], u0, u1 = combine(E, rr[0][v], rr[1][v], C0, C1_, n0, n1)
        USE[r] = (u0, u1)
        for h, u in ((0, u0), (1, u1)):
            a = rr[h]
            GREC[f'NPX_{r}_h{h}'] = dict(fire_rate={c: float(a['fire'][(lay == c) & u].mean()) for c in LAY},
                                         fire_rate_np=float(a['fire'][mk['np'] & u].mean()),
                                         overwrite={c: int(((a['p0'] == 1) & a['fire'] & u)[lay == c].sum()) for c in LAY},
                                         n_scored=int(u.sum()), n_trees=a['n_trees'])
        log('s1s', r, '済み')
    XB = {v: np.mean([XR[v][r] for r in SPL], 0) for v in VARS}
    # ---- 守り 3 つ (MM2-A・MB32・E180、記録だけ): 10 本の C の RR の平均 − A′
    G = F4.guard_frame()
    GR = {v: {} for v in ('on', 'off')}
    pA = load_pred('A_prime')
    for l in GLANES:
        kl = list(G.molecule_id[G.new_lane == l])
        a = agg_arm('A_prime', THETA_A, kl, lane=l, pr=pA)
        xs_on, xs_off = [], []
        for nm in PRD:
            b = agg_arm(nm, TH[nm]['theta_value'], kl, lane=l, pr=PRD[nm])
            xs_on.append(b['on']); xs_off.append(b['off'])
        GR['on'][l] = (a['on'], np.mean(xs_on, 0)); GR['off'][l] = (a['off'], np.mean(xs_off, 0))
        log('守り', l)
    # ---- 知名度の列の利得
    pc, rho = pop_cols(feats)
    gs = {nm: gain_share(nm, pc) for nm in ['A_prime'] + list(PRD)}
    # ---- s の成分 (点は書かない)
    out = {}
    for v in VARS:
        PER = {'X': np.vstack([XB[v]] * 2), 'A': np.vstack([A[v]] * 2)}
        full = JA.pair(E, PER, 'X', 'A')
        mo = JA.pair(E, PER, 'X', 'A', mask=~mk['np'])
        se = {c: full[c]['se'] for c in LAY}
        se['D_EV1x'] = full['D_EV1']['se']; se['D_EV1_mout'] = mo['D_EV1']['se']
        nn_ = {c: int(full[c]['n']) for c in LAY}
        nn_['D_EV1x'] = int(len(E)); nn_['D_EV1_mout'] = int((~mk['np']).sum())
        for c, (m, ly) in cells.items():
            if c in LAY:
                continue
            q = JA.pair(E, PER, 'X', 'A', mask=m, cells=(ly,))[ly]
            se[c] = q['se']; nn_[c] = int(q['n'])
        for f in FGRID:
            se[f'Df_{f}'] = float(np.sqrt((f * se['np']) ** 2 + ((1 - f) / 2) ** 2 * (se['C2a'] ** 2 + se['C2b'] ** 2)))
            se[f'DfC1_{f}'] = float(np.sqrt((f * se['C1']) ** 2 + ((1 - f) / 2) ** 2 * (se['C2a'] ** 2 + se['C2b'] ** 2)))
        sp = {r: s1_points(XR[v][r], A[v], cells, lay) for r in SPL}
        sd = {c: float(np.std([sp[r][c] for r in SPL], ddof=1)) for c in sp[SPL[0]]}
        tau, tau_prov = {}, {}
        for c in se:
            if c.startswith('Df'):
                f = float(c.split('_')[1]); c1 = 'np' if c.startswith('Df_') else 'C1'
                tau[c] = float(np.sqrt((f * TAU[v][c1]) ** 2 + ((1 - f) / 2) ** 2 * (TAU[v]['C2a'] ** 2 + TAU[v]['C2b'] ** 2)))
                tau_prov[c] = True
            else:
                k, pv = tau_key(c); tau[c] = float(TAU[v][k]); tau_prov[c] = pv
        out[v] = {c: dict(se=round(se[c], 6), tau=round(tau[c], 6), sd_split=round(sd[c], 6),
                          s=round(float(np.sqrt(se[c] ** 2 + tau[c] ** 2 + sd[c] ** 2 / 5)), 6), n=nn_.get(c), tau_borrowed=tau_prov[c]) for c in se}
        log('s', v, {c: out[v][c]['s'] for c in ('np', 'unused', 'C2a', 'C2b', 'D_EV1x', 'Df_0.1')})
    rep = dict(prop='PROP-137', stage='段 1 s の成分 (点は書かない。帯の確率の表を作り直す前)', s_formula=RULE['stage1']['s'],
               main='NPX+守り − A′+守り (割り 5 通りの分子ごとの平均、まとめた C、θ は C ごとに規則)', splits=SPL, variants=VARS,
               s=out, s_for_band={k: out['on'][c]['s'] for k, c in (('np', 'np'), ('un', 'unused'), ('c2a', 'C2a'), ('c2b', 'C2b'),
                                                                   ('dx', 'D_EV1x'), ('df', 'Df_0.1'))},
               s_prior=RULE['stage1']['s_prior'],
               theta={nm: dict(sel=t['theta_sel'], value=t['theta_value'], q50=t['theta_q50'], fallback=t['theta_fallback'],
                               read_D_H=t.get('read_D_H')) for nm, t in TH.items()},
               theta_not_q50=[nm for nm, t in TH.items() if t['theta_sel'] != 'q50'], n_scored=asc,
               tau_source='p137-s0/kagg.json の tau (on は規則の θ と q50 で共用)。tau_borrowed = 測っていないセルで借りた値 [仮]',
               pop_cols=pc, pop_rho_top=rho, secs=round(time.time() - T0, 1))
    pickle.dump(dict(E=E[['molecule_id', 'layer', 'source', 'key', 'cl', 'c1_ref', 'c1_samelib', 'group_id']], cells=cells, XR=XR, XB=XB, A=A,
                     USE=USE, GREC=GREC, GR=GR, G=G, gain=gs, TH=TH), open(os.path.join(S1D, 'res.pkl'), 'wb'))
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('s1_s.json', rep['s_for_band'])


def band_of(pt, s, z=1.96):
    hi = {c: pt[c] + z * s[c] for c in pt}; lo = {c: pt[c] - z * s[c] for c in pt}
    if hi['np'] < 0 or hi['D_EV1x'] < 0 or hi['Df_0.1'] < 0:
        b = '入れない向き'
    elif hi['C2a'] < 0 or hi['C2b'] < 0 or hi['unused'] < 0:
        b = '見直し'
    elif pt['np'] >= 0 and pt['Df_0.1'] >= 0:
        b = '入れる向き'
    else:
        b = '区別できない'
    return dict(band=b, recommend=bool(b == '入れる向き' and lo['np'] > 0),
                why=dict(np_hi=hi['np'], D_EV1x_hi=hi['D_EV1x'], Df10_hi=hi['Df_0.1'], C2a_hi=hi['C2a'], C2b_hi=hi['C2b'],
                         unused_hi=hi['unused'], np_pt=pt['np'], Df10_pt=pt['Df_0.1'], np_lo=lo['np']))


def stage_s1():
    pj = os.path.join(ROOT, 'experiments/evidence/p137-s1/s1.json'); assert not os.path.exists(pj), pj
    rs = os.path.join(ROOT, 'experiments/evidence/p137-rule-s/rule_s.json')
    assert os.path.exists(rs), 'p137-rule-s (実測の s の確率の表) を先に登録する'
    RS = json.load(open(rs)); SS = json.load(open(os.path.join(EV, 's1_s.json')))
    assert RS['s1_s_sha'] == file_sha(os.path.join(EV, 's1_s.json')), 'rule-s が見た s1_s.json と違う'
    X = pickle.load(open(os.path.join(S1D, 'res.pkl'), 'rb'))
    E, cells = X['E'], X['cells']; lay = E.layer.values
    mkc = {k: m for k, (m, _) in cells.items()}
    rep = dict(prop='PROP-137', id='p137-s1', stage='段 1 交差の判定 (4 つの帯・D(f)・必須の併記)', rule_s=os.path.relpath(rs, ROOT))
    res = {}
    for v in VARS:
        pt = s1_points(X['XB'][v], X['A'][v], cells, lay)
        s = {c: SS['s'][v][c]['s'] for c in SS['s'][v]}
        assert set(s) == set(pt), (set(s) ^ set(pt))
        ci = {c: dict(pt=round(pt[c], 5), lo=round(pt[c] - 1.96 * s[c], 5), hi=round(pt[c] + 1.96 * s[c], 5), s=s[c], n=SS['s'][v][c]['n'])
              for c in pt}
        dC1, dC2 = pt['np'], (pt['C2a'] + pt['C2b']) / 2
        fstar = None if dC1 == dC2 else -dC2 / (dC1 - dC2)
        dx = ci['D_EV1x']
        verdict = 'positive' if dx['lo'] > 0 and dx['pt'] >= RULE['stage1']['tie_line'] else ('rejected' if dx['hi'] < 0 else 'tie')
        res[v] = dict(cells=ci, band=band_of(pt, s), verdict_D_EV1x=verdict, fstar=fstar,
                      Df={f: ci[f'Df_{f}'] for f in FGRID}, DfC1={f: ci[f'DfC1_{f}'] for f in FGRID},
                      by_split={r: {c: round(val, 5) for c, val in s1_points(X['XR'][v][r], X['A'][v], cells, lay).items()
                                    if c in ('np', 'unused', 'test', 'C1', 'C2a', 'C2b', 'D_EV1x', 'Df_0.1')} for r in SPL},
                      level=dict(X=lvx(X['XB'][v], mkc), A=lvx(X['A'][v], mkc)))
        log(v, res[v]['band']['band'], 'np', ci['np'], 'D_EV1x', ci['D_EV1x'], 'Df0.1', ci['Df_0.1'])
    rep['main'] = res['on']; rep['q50'] = res['q50']; rep['noguard'] = res['off']
    rep['band'] = res['on']['band']['band']; rep['recommend'] = res['on']['band']['recommend']
    rep['verdict'] = res['on']['verdict_D_EV1x']
    # ---- 予言の照合 (§1.2 (ii))
    m = res['on']['cells']
    fl = json.load(open(os.path.join(EV, 'floor.json')))['floor_rms']['on']
    rb = {b: m.get(f'np|{b}', {}).get('pt') for b in ('ref>100', 'ref11-100', 'ref<=10')}
    rep['prediction'] = dict(
        np_ref_gt100_larger=dict(**rb, n={b: m.get(f'np|{b}', {}).get('n') for b in rb},
                                 hit=bool(rb['ref>100'] is not None and all(rb['ref>100'] > x for b, x in rb.items() if b != 'ref>100' and x is not None))),
        unused_test_pt_ge0=dict(pt=m['unused_test']['pt'], n=m['unused_test']['n'], hit=bool(m['unused_test']['pt'] >= 0)),
        c2_within_floor=dict(C2a=m['C2a']['pt'], C2b=m['C2b']['pt'], floor_C2a=fl['C2a'], floor_C2b=fl['C2b'],
                             hit=bool(abs(m['C2a']['pt']) <= fl['C2a'] and abs(m['C2b']['pt']) <= fl['C2b'])))
    # ---- 守りの記録・木・θ
    rep['guard_counts'] = X['GREC']
    ow = {c: float(np.mean([X['GREC'][f'NPX_{r}_h{h}']['overwrite'][c] for r in SPL for h in (0, 1)])) for c in LAY}
    fr = {c: float(np.mean([X['GREC'][f'NPX_{r}_h{h}']['fire_rate'][c] for r in SPL for h in (0, 1)])) for c in LAY}
    rep['overwrite_mean_per_C'] = dict(NPX=ow, A_prime=X['GREC']['A_prime']['overwrite'], NPX_fire=fr, A_prime_fire=X['GREC']['A_prime']['fire_rate'],
                                       note='上書き = C の 1 位が正解 ∧ 発火。NPX は 10 本の C ごと (採点した分子) の平均')
    rep['n_trees'] = {k: v['n_trees'] for k, v in X['GREC'].items()}
    rep['theta'] = SS['theta']; rep['theta_not_q50'] = SS['theta_not_q50']
    # ---- 守り 3 つ
    G = X['G']; g3 = {}
    for v in ('on', 'off'):
        for l, (a, x) in X['GR'][v].items():
            Gl = G[G.new_lane == l]
            for c in sorted(set(Gl.layer)):
                mm = (Gl.layer == c).values
                g3.setdefault(v, {})[f'{l}|{c}'] = dict(n=int(mm.sum()), A=round(float(a[mm].mean()), 5), X=round(float(x[mm].mean()), 5),
                                                         d=round(float((x - a)[mm].mean()), 5))
    rep['guards3'] = g3
    # ---- 知名度の列の利得
    gs = X['gain']; ks = [k for k in gs if k != 'A_prime']
    # |ρ| ≥ 0.5 の列が無いとき (s1s で空と分かった) は併記として |ρ| ≥ 0.25 の列の利得を並べる (点と無関係の木の量)
    wk = [c for c, r in SS['pop_rho_top'].items() if r >= 0.25]
    gw = {nm: gain_share(nm, wk) for nm in gs}
    rep['pop_gain_weak'] = dict(cols=wk, rule='|ρ| ≥ 0.25 (|ρ| ≥ 0.5 の列が 0 のため併記)',
                                by_col={c: dict(A_prime=round(float(gw['A_prime'][c]), 5), NPX=round(float(np.mean([gw[k][c] for k in ks])), 5)) for c in wk},
                                sum=dict(A_prime=round(float(gw['A_prime'].sum()), 5), NPX=round(float(np.mean([gw[k].sum() for k in ks])), 5)))
    rep['pop_gain'] = dict(cols=SS['pop_cols'], rho_top=SS['pop_rho_top'], A_prime=round(float(gs['A_prime'].sum()), 5),
                           NPX_mean=round(float(np.mean([gs[k].sum() for k in ks])), 5),
                           NPX_min=round(float(min(gs[k].sum() for k in ks)), 5), NPX_max=round(float(max(gs[k].sum() for k in ks)), 5),
                           by_col={c: dict(A_prime=round(float(gs['A_prime'][c]), 5), NPX=round(float(np.mean([gs[k][c] for k in ks])), 5))
                                   for c in SS['pop_cols']})
    rep['floor'] = fl
    rep['band_prob_rule_s'] = RS.get('band_prob')
    os.makedirs(os.path.dirname(pj), exist_ok=True)
    pm = E[['molecule_id', 'layer', 'source']].copy()
    for v in VARS:
        pm[f'X_{v}'] = X['XB'][v]; pm[f'A_{v}'] = X['A'][v]
    pm.to_parquet(os.path.join(S1D, 'ev1_s1.parquet'), index=False)
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('s1.json', rep['band'], rep['verdict'])


# ---------------------------------------------------------------- 段 1 の記述の腕 NPX_glp (11-10 の 8 人目の runner、採否に使わない)
def _se_cells(E, x, a, cells):
    """分子ごとの RR x・a の差のセルごとの SE (塊の bootstrap、τ 0 の形)。cells = {名前: (mask, 層)}、'D_EV1x' は全体"""
    PER = {'X': np.vstack([x] * 2), 'A': np.vstack([a] * 2)}
    full = JA.pair(E, PER, 'X', 'A')
    se = {c: full[c]['se'] for c in LAY}
    se['D_EV1x'] = full['D_EV1']['se']
    for c, (m, ly) in cells.items():
        if c in LAY:
            continue
        se[c] = JA.pair(E, PER, 'X', 'A', mask=m, cells=(ly,))[ly]['se']
    return se


def stage_glp():
    pj = os.path.join(ROOT, 'experiments/evidence/p137-glp/glp.json'); assert not os.path.exists(pj), pj
    E, ke, mk = frame(); lay = E.layer.values
    cells = {c: v for c, v in s1_cells(E, mk).items() if c in ('np', 'unused', 'test', 'nontest', 'unused_test') or c in LAY or c.startswith('np|')}
    KG = json.load(open(os.path.join(EV, 'kagg.json')))
    X = pickle.load(open(os.path.join(S1D, 'res.pkl'), 'rb'))
    ss = seal_sets()['near']
    TH, XG, GREC = {}, {v: {} for v in VARS}, {}
    for r in SPL:
        rr = {}
        Cs = (cross_of(f'p137-npx-{r}', 0), cross_of(f'p137-npx-{r}', 1)); ns = (ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1'])
        for h in (0, 1):
            nm = f'NPXG_{r}_h{h}'
            TH[nm] = theta_of(os.path.join(OUT, 'arms', nm, 'oof.pkl'))
            use = ~np.isin(E.key.values, list(Cs[h].train_np | set(ns[h])))
            js = json.load(open(os.path.join(EV, 'arms', f'{nm}.json')))
            for fn in list(js['models'])[:8]:
                R.assert_scorable(os.path.join(OUT, 'arms', nm, 'models', fn), set(E.key.values[use]), learned=Cs[h].train_np, near=set(ns[h]),
                                  where=f'glp {nm}')
            a = agg_arm(nm, TH[nm]['theta_value'], ke)
            q = a if TH[nm]['theta_q50'] == TH[nm]['theta_value'] else agg_arm(nm, TH[nm]['theta_q50'], ke)
            rr[h] = dict(on=a['on'], q50=q['on'], off=a['off'])
            GREC[nm] = dict(n_trees=a['n_trees'], theta_sel=TH[nm]['theta_sel'], theta=TH[nm]['theta_value'], fallback=TH[nm]['theta_fallback'],
                            overwrite={c: int(((a['p0'] == 1) & a['fire'] & use)[lay == c].sum()) for c in LAY},
                            fire_rate={c: float(a['fire'][(lay == c) & use].mean()) for c in LAY}, glp=js['info'].get('glp_rows_changed'))
        for v in VARS:
            XG[v][r], _, _ = combine(E, rr[0][v], rr[1][v], Cs[0], Cs[1], ns[0], ns[1])
        log('glp', r)
    XGB = {v: np.mean([XG[v][r] for r in SPL], 0) for v in VARS}
    TAU = dict(on=KG['tau']['on'], q50=KG['tau']['on'], off=KG['tau']['off'])
    keep = list(cells) + ['D_EV1x']
    out = {}
    for v in VARS:
        out[v] = {}
        for pname, ref, refr in (('NPXG+g-A_prime+g', X['A'][v], {r: X['A'][v] for r in SPL}), ('NPXG+g-NPX+g', X['XB'][v], X['XR'][v])):
            pt = s1_points(XGB[v], ref, cells, lay)
            se = _se_cells(E, XGB[v], ref, cells)
            sp = {r: s1_points(XG[v][r], refr[r], cells, lay) for r in SPL}
            o = {}
            for c in keep:
                k, pv = tau_key(c); t = float(TAU[v][k])
                sd = float(np.std([sp[r][c] for r in SPL], ddof=1))
                s_ = float(np.sqrt(se[c] ** 2 + t ** 2 + sd ** 2 / 5))
                o[c] = dict(pt=round(pt[c], 5), lo=round(pt[c] - 1.96 * s_, 5), hi=round(pt[c] + 1.96 * s_, 5), se=round(se[c], 6), tau=round(t, 6),
                            sd_split=round(sd, 6), s=round(s_, 6), tau_borrowed=True, n=int(cells[c][0].sum()) if c in cells else len(E),
                            by_split={r: round(sp[r][c], 5) for r in SPL})
            out[v][pname] = o
        log('glp', v, {k: out[v][k]['np']['pt'] for k in out[v]})
    S1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s1/s1.json')))
    npx_np = S1['main']['cells']['np']['pt']; g_np = out['on']['NPXG+g-A_prime+g']['np']['pt']
    rep = dict(prop='PROP-137', id='p137-glp', stage='段 1 の記述の腕 NPX_glp (np の学習の行の GLACIER・ICEBERG の 8 列を問いの中で並べ替え)',
               note='記述。帯にも verdict にも入れない。τ は K-agg の NPX r1 − A′ の借り [仮] (NPXG − NPX の τ も同じ値を借りる)',
               glp_cols=GLP_COLS, pairs=out, arms=GREC,
               reading=dict(np_NPX_minus_A=npx_np, np_NPXG_minus_A=g_np, vanish=round(npx_np - g_np, 5),
                            vanish_share=(round((npx_np - g_np) / npx_np, 3) if npx_np else None),
                            rule='np の得 (NPX − A′) のうち NPXG で消える分 = GLACIER・ICEBERG の 8 列の型の目印の分の上限 (採否に使わない)'),
               secs=round(time.time() - T0, 1))
    os.makedirs(os.path.dirname(pj), exist_ok=True)
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    pm = E[['molecule_id', 'layer', 'source']].copy()
    for v in VARS:
        pm[f'G_{v}'] = XGB[v]
    pm.to_parquet(os.path.join(S1D, 'ev1_glp.parquet'), index=False)
    log('glp.json', rep['reading'])


# ---------------------------------------------------------------- 段 2 の 2-2・2-3 (11-10 の 8 人目の runner): p137-s2
S2D = os.path.join(OUT, 's2')


def stage_s2():
    from multiprocessing import Pool
    pj = os.path.join(ROOT, 'experiments/evidence/p137-s2/s2.json'); assert not os.path.exists(pj), pj
    os.makedirs(S2D, exist_ok=True)
    feats, _ = FA.feats_mono()
    E, ke, mk = frame(); lay = E.layer.values; keys = E.key.values
    NPK = R.np_keys(); NF = set(seal_sets()['near_full'])
    assert set(keys[mk['np']]) == set(NPK), '枠の np と roles の np_keys が違う'
    m_near = np.isin(keys, list(NF)); assert m_near.sum() == 3, int(m_near.sum())
    ok = ~mk['np'] & ~m_near
    assert ok.sum() == 1327, int(ok.sum())
    rep = dict(prop='PROP-137', id='p137-s2', stage='段 2 の 2-2・2-3 (NP_full+守り − A′+守り を np と near_full を除いた 1,327 分子で)',
               rule='experiments/evidence/p137-rule/rules.json', n_scored=int(ok.sum()),
               near_full=dict(n=3, layer={c: int((m_near & (lay == c)).sum()) for c in LAY}, in_unused=int((m_near & mk['unused']).sum())))
    # ---- 採点の入口 (8 本) と負の確かめ 2 つ
    js = json.load(open(os.path.join(EV, 'arms', 'NP_full.json')))
    fns = list(js['models'])
    for fn in fns[:8]:
        R.assert_scorable(os.path.join(OUT, 'arms', 'NP_full', 'models', fn), set(keys[ok]), learned=NPK, near=NF, where='s2 NP_full')
    neg = {}
    try:
        R.assert_scorable(os.path.join(OUT, 'arms', 'NP_full', 'models', fns[0]), set(keys), learned=NPK, near=NF, where='負の確かめ (np を採点)')
        neg['np_key'] = 'FAIL (np を採点できた)'
    except R.SealedError as e:
        neg['np_key'] = f'ok: {e}'
    on = pickle.load(open(os.path.join(OUT, 'arms', 'NP_full', 'oof_np.pkl'), 'rb'))
    dfo = pd.DataFrame(dict(qid=on['qid'], key=on['key'], molecule_id=on['molecule_id'], oof_es_only=on['oof_es_only']))
    try:
        R.reject_oof_es_only(dfo, where='負の確かめ (NP_full の OOF の np の行)')
        neg['oof_es_only'] = 'FAIL (oof_es_only の行を受けた)'
    except R.SealedError as e:
        neg['oof_es_only'] = f'ok: {e}'
    assert all(v.startswith('ok') for v in neg.values()), neg
    rep['negative'] = neg
    # ---- θ (2-2)
    TH = theta_of(os.path.join(OUT, 'arms', 'NP_full', 'oof.pkl'))
    rep['theta'] = dict(NP_full={k: TH[k] for k in ('theta_sel', 'theta_value', 'theta_rule_value', 'theta_q50', 'theta_fallback', 'read_D_H', 'grid')},
                        A_prime=THETA_A, np_in_theta='未 (oof_np.pkl の np の行を入れた θ の併記は作っていない、要確認)')
    log('θ NP_full', TH['theta_sel'], TH['theta_value'], 'fallback', TH['theta_fallback'])
    # ---- まとめた C (先頭 8 本)
    pN = load_pred('NP_full'); pA = load_pred('A_prime')
    assert pN['seeds'] == SEEDS16 and pA['seeds'] == SEEDS16
    N = agg_arm('NP_full', TH['theta_value'], ke, pr=pN)
    Nq = N if TH['theta_q50'] == TH['theta_value'] else agg_arm('NP_full', TH['theta_q50'], ke, pr=pN)
    A = agg_arm('A_prime', THETA_A, ke, pr=pA)
    X1 = pickle.load(open(os.path.join(S1D, 'res.pkl'), 'rb'))
    assert np.abs(X1['A']['on'] - A['on']).max() < 1e-12, '段 1 の A′+守り と違う'
    cells = {'unused': (mk['unused'] & ok, 'C1'), 'C1': (mk['C1'] & ok, 'C1'), 'C2a': (mk['C2a'] & ok, 'C2a'), 'C2b': (mk['C2b'] & ok, 'C2b'),
             'unused_test': (mk['unused'] & mk['test'] & ok, 'C1')}
    assert (cells['C1'][0] == cells['unused'][0]).all(), 'm-out の C1 が未使用の 250 と違う'

    def pts(x, a):
        d = x - a
        o = {c: float(d[m].mean()) for c, (m, _) in cells.items()}
        o['D_EV1_mout'] = float(sum(F4.W[c] * o[c] for c in F4.W))
        return o

    def ses(x, a):
        PER = {'X': np.vstack([x] * 2), 'A': np.vstack([a] * 2)}
        full = JA.pair(E, PER, 'X', 'A', mask=ok)
        se = {c: full[c]['se'] for c in LAY}; se['D_EV1_mout'] = full['D_EV1']['se']; se['unused'] = se['C1']
        se['unused_test'] = JA.pair(E, PER, 'X', 'A', mask=cells['unused_test'][0], cells=('C1',))['C1']['se']
        return se
    # ---- τ (16 seed を 8 / 8 に 200 回、K-agg と同じ rng)
    PS = {'NP_full': (np.vstack([pN['pred']['ev1'][sd][0] for sd in SEEDS16]), np.vstack([pN['pred']['ev1'][sd][1] for sd in SEEDS16]), TH['theta_value']),
          'A_prime': (np.vstack([pA['pred']['ev1'][sd][0] for sd in SEEDS16]), np.vstack([pA['pred']['ev1'][sd][1] for sd in SEEDS16]), THETA_A)}
    rng = np.random.default_rng(20261110)
    splits = []
    for _ in range(200):
        p = rng.permutation(16)
        splits.append((np.sort(p[:8]), np.sort(p[8:])))
    nw = int(os.environ.get('CASMI_MAX_WORKERS', 8))
    with Pool(nw, initializer=_init, initargs=(dict(splits=splits, cs=PS, ke=ke),)) as pool:
        res = pool.map(_one_split, range(200), chunksize=4)
    dd = {g: {} for g in ('on', 'off')}
    for sides in res:
        for g, gi in (('on', 0), ('off', 1)):
            v0 = pts(sides[0]['NP_full'][gi], sides[0]['A_prime'][gi]); v1 = pts(sides[1]['NP_full'][gi], sides[1]['A_prime'][gi])
            for c in v0:
                dd[g].setdefault(c, []).append(v0[c] - v1[c])
    TAU = {g: {c: float(np.sqrt(np.mean(np.square(v))) / np.sqrt(2)) for c, v in dd[g].items()} for g in dd}
    TAU['q50'] = TAU['on']
    rep['tau'] = TAU
    rep['tau_method'] = 'NP_full と A′ の 16 seed を rng 20261110 で 8 / 8 に 200 回 (K-agg と同じ)、両側の対の差の差の RMS / √2。q50 は on を借りる'
    # ---- 読む量と線
    V = dict(on=(N['on'], A['on']), q50=(Nq['on'], A['on']), off=(N['off'], A['off']))
    rd = {}
    for v, (x, a) in V.items():
        pt = pts(x, a); se = ses(x, a)
        rd[v] = {c: dict(pt=round(pt[c], 5), se=round(se[c], 6), tau=round(TAU[v][c], 6), s=round(float(np.hypot(se[c], TAU[v][c])), 6),
                         lo=round(pt[c] - 1.96 * float(np.hypot(se[c], TAU[v][c])), 5), hi=round(pt[c] + 1.96 * float(np.hypot(se[c], TAU[v][c])), 5),
                         n=int(cells[c][0].sum()) if c in cells else int(ok.sum())) for c in pt}
        log('s2', v, {c: (rd[v][c]['pt'], rd[v][c]['hi']) for c in ('unused', 'C2a', 'C2b', 'D_EV1_mout')})
    rep['read'] = rd
    S1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s1/s1.json')))
    det = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s2/det.json')))
    prep = json.load(open(os.path.join(EV, 'fit_x_prep.json')))
    m = rd['on']
    l4a = S1['main']['cells']['D_EV1x']['hi']; l4b = m['D_EV1_mout']['hi']
    s3 = {c: m[c]['hi'] for c in ('unused', 'C2a', 'C2b')}
    rep['lines'] = {
        '1_rules': '外部資産の追加なし (np-examples はコンペの train)。internet off・≤ 9 h は smoke で',
        '2_wiring': dict(determinism=det['ok'], det='experiments/evidence/p137-s2/det.json', np_no_pos_rate=prep.get('np_no_pos_rate', prep.get('n_no_pos')),
                         export_identity='2-4 (lb_c0) で', smoke='smoke で'),
        '3_leak': dict(seal=js['seal'], near=js['near'], np_cell_scored=False,
                       note='np と near_full は採点の器が拒み (negative)、NP_full の np のセルの値はどこにも書いていない'),
        '4a': dict(D_EV1x_hi=l4a, stop=bool(l4a < 0)), '4b': dict(D_EV1_mout_hi=l4b, stop=bool(l4b < 0))}
    stop = [k for k in ('4a', '4b') if rep['lines'][k]['stop']]
    rep['lb_stage1'] = 'go' if not stop and det['ok'] else f'stop({",".join(stop) or "2_wiring"})'
    rep['S3'] = dict(hi=s3, ok=bool(all(h >= 0 for h in s3.values())))
    rep['S2'] = dict(band=S1['band'], ok=bool(S1['band'] in ('入れる向き', '区別できない')))
    # ---- 守りの記録・木
    def grec(a, u):
        return dict(fire={c: int((a['fire'] & u)[lay == c].sum()) for c in LAY}, fire_rate={c: float(a['fire'][(lay == c) & u].mean()) for c in LAY},
                    overwrite={c: int(((a['p0'] == 1) & a['fire'] & u)[lay == c].sum()) for c in LAY},
                    restore={c: int(((a['on'] > a['off']) & u)[lay == c].sum()) for c in LAY},
                    harm={c: int(((a['on'] < a['off']) & u)[lay == c].sum()) for c in LAY})
    rep['guard_counts'] = dict(NP_full=grec(N, ok), A_prime=grec(A, ok), note='1,327 分子。overwrite = C の 1 位が正解 ∧ 発火、restore = 守りで RR が上がった、harm = 下がった')
    rep['n_trees'] = dict(NP_full=N['n_trees'], A_prime=A['n_trees'], NP_full_by_fold=js['n_trees_by_fold'])
    # ---- NP_full − NPX (割り 5 通りの平均) の np 以外の層
    rep['NP_full_minus_NPX'] = {v: {c: round(val, 5) for c, val in pts(V[v][0], X1['XB'][v]).items()} for v in VARS}
    rep['NPX_minus_A_on_same_cells'] = {c: round(val, 5) for c, val in pts(X1['XB']['on'], A['on']).items()}
    # ---- 守り 3 つ (np と重なる分子を外した値が主、K-seal (b) で重なりは 0 の見込み)
    G = F4.guard_frame()
    g3 = {}
    for l in GLANES:
        Gl = G[G.new_lane == l]; kl = list(Gl.molecule_id)
        Fe = fe_lane(l); Fy = Fe[Fe.y.astype(bool)]
        tk = Fy.groupby('molecule_id').mkey.apply(lambda s_: set(s_.dropna()))     # 正解の行の casmi.metric の key
        a = agg_arm('A_prime', THETA_A, kl, lane=l, pr=pA); b = agg_arm('NP_full', TH['theta_value'], kl, lane=l, pr=pN)
        ovl = np.array([bool(tk.get(m_, set()) & (NPK | NF)) for m_ in kl])
        for c in sorted(set(Gl.layer)):
            mm = (Gl.layer == c).values & ~ovl
            g3[f'{l}|{c}'] = dict(n=int(mm.sum()), n_overlap_removed=int(((Gl.layer == c).values & ovl).sum()), A=round(float(a['on'][mm].mean()), 5),
                                  NP=round(float(b['on'][mm].mean()), 5), d=round(float((b['on'] - a['on'])[mm].mean()), 5),
                                  d_off=round(float((b['off'] - a['off'])[mm].mean()), 5))
        log('守り', l)
    rep['guards3'] = g3; rep['guards3_overlap_by'] = '正解の行の mkey (casmi.metric の key) ∩ (np の 241 ∪ near_full)、正解が候補に無い分子は重なりを数えられない'
    # ---- 知名度の列の利得 (|ρ| ≥ 0.5 は 0 列 → 段 1 と同じ |ρ| ≥ 0.25 の列を併記)
    wk = S1['pop_gain_weak']['cols']
    gN, gA = gain_share('NP_full', wk), gain_share('A_prime', wk)
    rep['pop_gain_weak'] = dict(cols=wk, NP_full=round(float(gN.sum()), 5), A_prime=round(float(gA.sum()), 5), NPX_s1=S1['pop_gain_weak']['sum']['NPX'])
    rep['secs'] = round(time.time() - T0, 1)
    pm = E[['molecule_id', 'layer', 'source', 'key']].copy()
    pm['scored'] = ok; pm['near_full'] = m_near
    pm['NP_on'] = np.where(ok, N['on'], np.nan); pm['NP_off'] = np.where(ok, N['off'], np.nan); pm['NP_q50'] = np.where(ok, Nq['on'], np.nan)
    pm['A_on'] = A['on']; pm['A_off'] = A['off']
    pm.drop(columns=['key']).to_parquet(os.path.join(S2D, 'ev1_s2.parquet'), index=False)
    os.makedirs(os.path.dirname(pj), exist_ok=True)
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('s2.json', rep['lb_stage1'], 'S3', rep['S3'])

# ---------------------------------------------------------------- 記述の腕 E180C1・NPX@nA′ (考察レビュー 1 巡目 M1、11-11): p137-m1
def stage_m1():
    """E180C1 (A′ + enveda-180 の C1 の正例 2,168 問い、C 1 本) と NPXN (= NPX@nA′、NPX と同じ問いで木を A′ の 224 に固定、θ は同じ割りの
    NPX の規則の θ を借りる) を EV1 で採点し、E180C1+守り − A′+守り・NPXN+守り − A′+守り・NPXN+守り − NPX+守り を glp と同じセルで。
    記述: 帯にも verdict にも入れない。s は E180C1 が √(SE² + τ²) (割りなし)、NPXN は glp と同じ √(SE² + τ² + SD²/5)、τ は K-agg の借り [仮]"""
    pj = os.path.join(ROOT, 'experiments/evidence/p137-m1/m1.json'); assert not os.path.exists(pj), pj
    E, ke, mk = frame(); lay = E.layer.values
    cells = {c: v for c, v in s1_cells(E, mk).items() if c in ('np', 'unused', 'test', 'nontest', 'unused_test') or c in LAY or c.startswith('np|')}
    KG = json.load(open(os.path.join(EV, 'kagg.json')))
    TAU = dict(on=KG['tau']['on'], q50=KG['tau']['on'], off=KG['tau']['off'])
    X = pickle.load(open(os.path.join(S1D, 'res.pkl'), 'rb'))
    ss = seal_sets()['near']
    keep = list(cells) + ['D_EV1x']
    rec, out = {}, {}

    def guard_rec(a, use):
        return dict(overwrite={c: int(((a['p0'] == 1) & a['fire'] & use)[lay == c].sum()) for c in LAY},
                    fire_rate={c: float(a['fire'][(lay == c) & use].mean()) for c in LAY})

    # ---- E180C1: 学んだ正解の key と EV1 の key の重なり 0 (np の 241 を含む全部)
    TT = pd.read_parquet(os.path.join(P133, 'train.parquet'), columns=['qid', 'kind', 'key', 'y_mk'])
    ek = set(TT.key[(TT.kind == 'e180c1') & TT.y_mk.astype(bool)])
    assert len(ek) > 0 and not (ek & set(E.key.values)), ('E180C1 の正解と EV1 の key が重なる', len(ek & set(E.key.values)))
    THe = theta_of(os.path.join(OUT, 'arms', 'E180C1', 'oof.pkl'))
    a = agg_arm('E180C1', THe['theta_value'], ke)
    q = a if THe['theta_q50'] == THe['theta_value'] else agg_arm('E180C1', THe['theta_q50'], ke)
    EE = dict(on=a['on'], q50=q['on'], off=a['off'])
    rec['E180C1'] = dict(n_trees=a['n_trees'], theta_sel=THe['theta_sel'], theta=THe['theta_value'], theta_q50=THe['theta_q50'],
                         fallback=THe['theta_fallback'], n_e180c1_keys=len(ek), **guard_rec(a, np.ones(len(E), bool)))
    out['E180C1'] = {}
    for v in VARS:
        pt = s1_points(EE[v], X['A'][v], cells, lay); se = _se_cells(E, EE[v], X['A'][v], cells)
        o = {}
        for c in keep:
            k, _ = tau_key(c); t = float(TAU[v][k]); s_ = float(np.sqrt(se[c] ** 2 + t ** 2))
            o[c] = dict(pt=round(pt[c], 5), lo=round(pt[c] - 1.96 * s_, 5), hi=round(pt[c] + 1.96 * s_, 5), se=round(se[c], 6), tau=round(t, 6),
                        s=round(s_, 6), tau_borrowed=True, n=int(cells[c][0].sum()) if c in cells else len(E))
        out['E180C1'][v] = {'E180C1+g-A_prime+g': o}
    log('m1 E180C1', {v: out['E180C1'][v]['E180C1+g-A_prime+g']['np']['pt'] for v in VARS})
    # ---- NPXN
    XN = {v: {} for v in VARS}
    for r in SPL:
        rr = {}
        Cs = (cross_of(f'p137-npx-{r}', 0), cross_of(f'p137-npx-{r}', 1)); ns = (ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1'])
        for h in (0, 1):
            nm = f'NPXN_{r}_h{h}'
            TH = theta_of(os.path.join(OUT, 'arms', f'NPX_{r}_h{h}', 'oof.pkl'))     # 同じ割りの NPX の θ (守りの θ の差を混ぜない)
            use = ~np.isin(E.key.values, list(Cs[h].train_np | set(ns[h])))
            js = json.load(open(os.path.join(EV, 'arms', f'{nm}.json')))
            assert js['n_trees'] == 224, (nm, js['n_trees'])
            for fn in list(js['models'])[:8]:
                R.assert_scorable(os.path.join(OUT, 'arms', nm, 'models', fn), set(E.key.values[use]), learned=Cs[h].train_np, near=set(ns[h]),
                                  where=f'm1 {nm}')
            a = agg_arm(nm, TH['theta_value'], ke)
            q = a if TH['theta_q50'] == TH['theta_value'] else agg_arm(nm, TH['theta_q50'], ke)
            rr[h] = dict(on=a['on'], q50=q['on'], off=a['off'])
            rec[nm] = dict(n_trees=a['n_trees'], theta_sel=TH['theta_sel'], theta=TH['theta_value'], fallback=TH['theta_fallback'],
                           npx_n_trees=json.load(open(os.path.join(EV, 'arms', f'NPX_{r}_h{h}.json')))['n_trees'], **guard_rec(a, use))
        for v in VARS:
            XN[v][r], _, _ = combine(E, rr[0][v], rr[1][v], Cs[0], Cs[1], ns[0], ns[1])
        log('m1', r)
    XNB = {v: np.mean([XN[v][r] for r in SPL], 0) for v in VARS}
    out['NPXN'] = {}
    for v in VARS:
        out['NPXN'][v] = {}
        for pname, ref, refr in (('NPXN+g-A_prime+g', X['A'][v], {r: X['A'][v] for r in SPL}), ('NPXN+g-NPX+g', X['XB'][v], X['XR'][v])):
            pt = s1_points(XNB[v], ref, cells, lay); se = _se_cells(E, XNB[v], ref, cells)
            sp = {r: s1_points(XN[v][r], refr[r], cells, lay) for r in SPL}
            o = {}
            for c in keep:
                k, _ = tau_key(c); t = float(TAU[v][k])
                sd = float(np.std([sp[r][c] for r in SPL], ddof=1))
                s_ = float(np.sqrt(se[c] ** 2 + t ** 2 + sd ** 2 / 5))
                o[c] = dict(pt=round(pt[c], 5), lo=round(pt[c] - 1.96 * s_, 5), hi=round(pt[c] + 1.96 * s_, 5), se=round(se[c], 6), tau=round(t, 6),
                            sd_split=round(sd, 6), s=round(s_, 6), tau_borrowed=True, n=int(cells[c][0].sum()) if c in cells else len(E),
                            by_split={r: round(sp[r][c], 5) for r in SPL})
            out['NPXN'][v][pname] = o
        log('m1 NPXN', v, {k: out['NPXN'][v][k]['np']['pt'] for k in out['NPXN'][v]})
    S1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s1/s1.json')))
    npx_np = S1['main']['cells']['np']['pt']
    rep = dict(prop='PROP-137', id='p137-m1', stage='考察レビュー 1 巡目 M1 の記述の腕 E180C1 (型か兄弟か) と NPX@nA′ (木の数)',
               note='記述。帯にも verdict にも入れない。τ は K-agg の NPX r1 − A′ の借り [仮]。NPXN の θ は同じ割りの NPX の規則の θ',
               pairs=out, arms=rec,
               reading=dict(np_NPX_minus_A=npx_np, np_E180C1_minus_A=out['E180C1']['on']['E180C1+g-A_prime+g']['np']['pt'],
                            np_NPXN_minus_A=out['NPXN']['on']['NPXN+g-A_prime+g']['np']['pt'], np_NPXN_minus_NPX=out['NPXN']['on']['NPXN+g-NPX+g']['np']['pt'],
                            rule=('E180C1: np の兄弟を持たない参照の多い C1 の正例で np のセルに得が出れば「型」の効き、出なければ兄弟・np 固有。'
                                  'NPXN − NPX: 木の数を A′ に揃えたときの np の得の変化 = 木の数の分 (採否に使わない)')),
               secs=round(time.time() - T0, 1))
    os.makedirs(os.path.dirname(pj), exist_ok=True)
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    pm = E[['molecule_id', 'layer', 'source']].copy()
    for v in VARS:
        pm[f'E_{v}'] = EE[v]; pm[f'N_{v}'] = XNB[v]
    pm.to_parquet(os.path.join(S1D, 'ev1_m1.parquet'), index=False)
    log('m1.json', rep['reading'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['prep', 'arm', 'kagg', 'floor', 's1s', 's1', 'glp', 's2', 'm1'])
    ap.add_argument('--arm')
    ap.add_argument('--nseed', type=int, default=8)
    ap.add_argument('--no-oof', action='store_true')
    a = ap.parse_args()
    if a.stage == 'arm':
        stage_arm(a.arm, a.nseed, not a.no_oof)
    else:
        dict(prep=stage_prep, kagg=stage_kagg, floor=stage_floor, s1s=stage_s1s, s1=stage_s1, glp=stage_glp, s2=stage_s2, m1=stage_m1)[a.stage]()
