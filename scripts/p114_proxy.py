"""PROP-114 段 2a: 真の層の所属 (--stage member) と推定の層の AUC (--stage auc) (.venv、rdkit 2026.3.3)。

member (再生も AUC も開く前に r の中心を出す):
  panel の正解ごとに「どの DB に届くか」を casmi.metric の key で引く。各 DB は正解の中性質量 ±10 ppm の窓から
  重原子の組成 (heavy_formula) が正解と同じ候補だけ metric_key を計算して照合する (保存の key 列は使わない)。
    train  = label_keys.parquet の metric_key (train の全構造)
    pool   = engine 1 の DB (candidate_db/pool_v1/pool.parquet、mass 列)
    pc     = PubChem の索引 (pubchem_idx、91.2M、hform 列 = 重原子の組成の hash で絞る)
    e2db   = engine 2 の DB: COCONUT 10-2026 (coconut_2026-10.parquet)・ChEBI/LMSD (chebi_lm_v1.parquet)・PCL (cosmicbe の CSV)
  層: C1 = train / C2a = pool (train 外) / C2b = pc か e2db (train・pool 外) / C3 = どれにも無い
  副の層 (10-31 ユーザー承認の不変性の検査): 化合物の種類 (peptide → lipid → np → other の優先順、規則は RULE_CTYPE) と adduct (MH = [M+H]+ の spectrum が 1 本以上)
  出力: data/processed/p114/member.parquet (git 外、分子ごと) と experiments/evidence/p114-proxy/member.json (数だけ)
auc (段 2a、再生なし): E180 400 + rest1172 の C2a / C2b / C3 の対ごとに推定の層の AUC と 107 の推定量との差の塊 bootstrap CI、§3.3 の止め。
  e1 の 1 位 = v5 の BASE (capture p112/e1/dprime/<lane> の行列に 9c′ の ranker → order_list、p111_score.identity_a の組み立て)。
  推定の層: lib_max (BASE) / tan_lib (e1 の 1 位の行の best_tan) / rel (pc_lists、c15 と同じ式、pc 無しは −1e9) /
    agree (e1 の 1 位 = engine 2 の 1 位、metric_key) / g107 (engine 2 が e1 の 1 位を metric_key の重複除去で上位 8 に置く = 107 の推定量、棒) /
    e2rank (同じ順位の連続版、200 位の外 = 201) / quirk (前駆体質量・spectrum 数・MH の割合のロジスティック、塊 5 分割の交差予測)
  AUC の向き: 対 (c1, c2) の c1 を陽性にした AUC a を点推定で記録し、比べる量は折り返し max(a, 1−a) (向きは全標本の点推定で固定し、bootstrap でも同じ向き)。
  塊 = 正解の ECFP4 2048 Tc ≥ 0.85 の union-find (E180 400 + rest1172 を合わせて、p110_panel.clusters)。bootstrap 10,000 (seed 20261031)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p114_proxy.py --stage member
"""
import argparse, json, os, sys, time
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
PR = os.path.join(MAIN, 'processed')
OUT = os.path.join(PR, 'p114'); os.makedirs(OUT, exist_ok=True)
EV = os.path.join(ROOT, 'experiments/evidence/p114-proxy'); os.makedirs(EV, exist_ok=True)
PPM = 10.0

RULE_CTYPE = dict(
    order=['peptide', 'lipid', 'np', 'other'],
    peptide="SMARTS [NX3][CX3](=O)[#6] の一致 ≥ 3 (PROP-047 の is_peptide と同じ)",
    lipid="非環の炭素 (sp3 の CH2 か CH=) が 8 個以上連なる鎖 (SMARTS [C;!R;H1,H2]~ を 8 個) を持つ",
    np="RDKit Contrib の NP-likeness (npscorer、publicnp.model.gz、make_label_keys と同じ) > 0",
    other="上のどれでもない",
    adduct="MH = その分子の spectrum に [M+H]+ が 1 本以上、非 MH = 0 本",
)


def panels():
    """[(panel, lane, molecule_id, truth_smiles, truth_key, has_mh)]"""
    rows = []
    def add(panel, lane, comp, truth, keep=None):
        te = pd.read_parquet(os.path.join(comp, 'test.parquet'), columns=['molecule_id', 'adduct'])
        te['molecule_id'] = te.molecule_id.astype(str)
        mh = te.groupby('molecule_id').adduct.apply(lambda a: bool((a == '[M+H]+').any()))
        T = truth.set_index(truth.molecule_id.astype(str))
        for m in mh.index:
            if keep is not None and m not in keep:
                continue
            rows.append((panel, lane, m, str(T.loc[m, 'smiles']), str(T.loc[m, 'key']), bool(mh[m])))
    e180 = pd.read_parquet(os.path.join(PR, 'p033/panels/e180_all1572/truth.parquet'))
    mb = pd.read_parquet(os.path.join(PR, 'p033/panels/mb116/truth.parquet'))
    add('e180_400', 'e180_400', os.path.join(PR, 'p033/panels/e180_400'), e180)
    for k in range(3):
        add('rest1172', f'rest_{k}', os.path.join(PR, 'p105/s1/comp', f'rest_{k}'), pd.read_parquet(os.path.join(PR, 'p105/s1/comp', f'rest_{k}', 'truth.parquet')))
    I6 = pd.read_parquet(os.path.join(PR, 'p103/s3/i6_per_molecule.parquet'))
    keep = set(I6[(I6.panel == 'mb116') & ~I6.pep.astype(bool)].molecule_id.astype(str)); assert len(keep) == 32
    add('mb32', 'mb32', os.path.join(PR, 'p033/panels/mb116'), mb, keep)
    mm = pd.read_parquet(os.path.join(PR, 'p110/panels/mm2a/truth.parquet'))
    for k in range(3):
        add('mm2a', f'mm2a_{k}', os.path.join(PR, 'p111/judge/comp', f'mm2a_{k}'), mm)
    add('jnp_c1', 'jnp_c1', os.path.join(PR, 'p093/diag/jnp_c1/comp'), pd.read_parquet(os.path.join(PR, 'p093/diag/jnp_c1/comp/truth.parquet')))
    D = pd.DataFrame(rows, columns=['panel', 'lane', 'molecule_id', 'smiles', 'tk', 'has_mh'])
    assert D.groupby('panel').size().to_dict() == {'e180_400': 400, 'rest1172': 1172, 'mb32': 32, 'mm2a': 1180, 'jnp_c1': 250}, D.groupby('panel').size().to_dict()
    return D


# ------------------------------------------------------------------ worker
_G = {}


def _init():
    import rdkit
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok(), rdkit.__version__
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    p = os.path.join(os.path.dirname(rdkit.__file__), 'Contrib', 'NP_Score'); sys.path.insert(0, p)
    import npscorer
    _G['np'] = npscorer.readNPModel(os.path.join(p, 'publicnp.model.gz'))
    I = os.path.join(PR, 'pubchem_idx')
    _G['pcm'] = np.load(os.path.join(I, 'mass.npy'), mmap_mode='r')
    _G['pch'] = np.load(os.path.join(I, 'hform.npy'), mmap_mode='r')
    _G['pco'] = np.load(os.path.join(I, 'off.npy'), mmap_mode='r')
    _G['pcs'] = np.load(os.path.join(I, 'smiles.npy'), mmap_mode='r')
    dbs = {}
    P = pd.read_parquet(os.path.join(PR, 'candidate_db/pool_v1/pool.parquet'), columns=['smiles', 'mass'])
    dbs['pool'] = P
    dbs['coco'] = pd.read_parquet(os.path.join(PR, 'candidate_db/coconut_2026-10.parquet'), columns=['smiles', 'mass'])
    dbs['chebi'] = pd.read_parquet(os.path.join(PR, 'candidate_db/chebi_lm_v1.parquet'), columns=['smiles', 'mass'])
    dbs['pcl'] = pd.read_csv(os.path.join(MAIN, 'external/pubchemlite_cosmicbe/files/pubchemlite_filtered.csv'), usecols=['smiles', 'mass'])
    for k, d in dbs.items():
        d = d.dropna().sort_values('mass', kind='stable').reset_index(drop=True)
        dbs[k] = (d.mass.to_numpy(np.float64), d.smiles.to_numpy(object))
    _G['dbs'] = dbs
    from rdkit import Chem
    _G['amide'] = Chem.MolFromSmarts('[NX3][CX3](=O)[#6]')
    _G['chain'] = Chem.MolFromSmarts('~'.join(['[C;!R;H1,H2]'] * 8))


def _hf(s):
    from rdkit import Chem
    from casmi.pubchem import heavy_formula
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return heavy_formula(m) if m is not None else None


def _mk(s):
    from casmi.metric import metric_key
    try:
        return metric_key(s)
    except Exception:
        return None


def _hit(smis, hf, tk, sk):
    """同じ重原子の組成 → 同じ骨格 (casmi.pubchem.skeleton、key 一致の必要条件) → metric_key の順に絞る。(一致, 同じ組成の数)"""
    from casmi.pubchem import skeleton
    n = 0
    for s in smis:
        if _hf(s) != hf:
            continue
        n += 1
        if skeleton(s) == sk and _mk(s) == tk:
            return True, n
    return False, n


def one(args):
    smi, tk = args
    from rdkit import Chem
    from casmi.pubchem import process_smiles, heavy_formula, hform_hash, skeleton
    import npscorer
    r, ss, mass, q, h = process_smiles(smi)
    mol = Chem.MolFromSmiles(smi)
    out = dict(ok=r == 'ok' and mol is not None)
    if mol is None:
        return out
    hf = heavy_formula(mol)
    sk = skeleton(smi)
    out['ctype'] = ('peptide' if len(mol.GetSubstructMatches(_G['amide'])) >= 3 else
                    'lipid' if mol.HasSubstructMatch(_G['chain']) else
                    'np' if float(npscorer.scoreMol(mol, _G['np'])) > 0 else 'other')
    if mass is None:
        from rdkit.Chem.Descriptors import ExactMolWt
        mass = ExactMolWt(mol)
    out['mass'] = float(mass)
    lo, hi = mass * (1 - PPM * 1e-6), mass * (1 + PPM * 1e-6)
    for k, (M, S) in _G['dbs'].items():
        a, b = np.searchsorted(M, lo), np.searchsorted(M, hi, 'right')
        out[k], out[f'n_{k}'] = _hit(S[a:b], hf, tk, sk)
    a, b = int(np.searchsorted(_G['pcm'], lo)), int(np.searchsorted(_G['pcm'], hi, 'right'))
    hh = hform_hash(hf)
    idx = [i for i in range(a, b) if int(_G['pch'][i]) == hh]
    smis = [bytes(_G['pcs'][int(_G['pco'][i]):int(_G['pco'][i + 1])]).decode() for i in idx]
    out['pc'], out['n_pc'] = _hit(smis, hf, tk, sk)
    out['n_pc_win'] = b - a
    return out


def stage_member(workers):
    t0 = time.time()
    D = panels()
    L = pd.read_parquet(os.path.join(PR, 'label_keys.parquet'), columns=['metric_key'])
    trk = set(L.metric_key.dropna())
    D['train'] = D.tk.isin(trk)
    U = D.drop_duplicates('tk')[['smiles', 'tk']]
    if os.environ.get('P114_LIMIT'):
        U = U.head(int(os.environ['P114_LIMIT']))
    _init()   # 親で読んで fork (copy-on-write)
    from multiprocessing import get_context
    with get_context('fork').Pool(workers) as pool:
        res = pool.map(one, list(zip(U.smiles, U.tk)), chunksize=4)
    R = pd.DataFrame(res, index=U.tk.values)
    assert R.ok.mean() > 0.99, f'正解の parse の失敗が多い {(~R.ok).sum()}'
    D = D.join(R.drop(columns=['ok']), on='tk')
    if os.environ.get('P114_LIMIT'):
        print(R.head(20).to_string()); return
    D['e2db'] = D[['coco', 'chebi', 'pcl']].fillna(False).any(axis=1)
    D['layer'] = np.where(D.train, 'C1', np.where(D['pool'].fillna(False), 'C2a', np.where(D.pc.fillna(False) | D.e2db, 'C2b', 'C3')))
    for c in ('pool', 'pc', 'e2db'):
        assert D[c].fillna(False).sum() > 0, f'{c} の所属が 0 件 (配線)'
    D.to_parquet(os.path.join(OUT, 'member.parquet'), index=False)
    S = dict(secs=round(time.time() - t0), rule_ctype=RULE_CTYPE, ppm=PPM,
             e2db_files=['candidate_db/coconut_2026-10.parquet', 'candidate_db/chebi_lm_v1.parquet', 'external/pubchemlite_cosmicbe/files/pubchemlite_filtered.csv'],
             note='engine 2 の DB は δ′ の自前 bank (o3/o7/o8 c10) の原典 (COCONUT 全体・ChEBI/LMSD・PCL 全体)。bank は train の key を除くだけなので train 外の所属は同じ',
             layers={p: g.layer.value_counts().to_dict() for p, g in D.groupby('panel')},
             flags={p: {c: int(g[c].fillna(False).sum()) for c in ('train', 'pool', 'pc', 'coco', 'chebi', 'pcl', 'e2db')} | dict(n=len(g)) for p, g in D.groupby('panel')},
             ctype={p: g.ctype.value_counts().to_dict() for p, g in D.groupby('panel')},
             mh={p: int(g.has_mh.sum()) for p, g in D.groupby('panel')},
             layer_ctype_mh={p: {f'{a}|{b}|{"MH" if c else "nonMH"}': int(n) for (a, b, c), n in g.groupby(['layer', 'ctype', 'has_mh']).size().items()} for p, g in D.groupby('panel')},
             n_pc_win_median=float(D.n_pc_win.median()))
    E = D[D.panel.isin(['e180_400', 'rest1172'])]
    reach = E[E.layer.isin(['C2a', 'C2b'])]
    S['r_center'] = dict(value=round(float((reach.layer == 'C2a').mean()), 4), n_reach=int(len(reach)), n_c2a=int((reach.layer == 'C2a').sum()),
                         defn='E180 400 + rest1172 の正解が届く分子 (C2a ∪ C2b) のうち pool_v1 にある割合')
    json.dump(S, open(os.path.join(EV, 'member.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(dict(layers=S['layers'], r_center=S['r_center'], secs=S['secs']), ensure_ascii=False), flush=True)


# ------------------------------------------------------------------ auc
def _auc(y, x):
    """y: 0/1、x: 点 (同点は平均順位)。rank-sum の AUC"""
    from scipy.stats import rankdata
    y = np.asarray(y, bool); n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(x)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def v5_e1(lanes):
    """lane → {mid: dict(top_smi, top_key_engine, best_tan, lib_max, s1, s2)}"""
    sys.path.insert(0, HERE)
    import pickle
    from p111_score import ranker, predict, pop_v1
    from p100_score import order_list
    rk = ranker(os.path.join(PR, 'p112/own_9c/p103_p2nodv_s11.pkl')); pop = pop_v1()
    out = {}
    for ln in lanes:
        d = pickle.load(open(os.path.join(PR, 'p112/e1/dprime', ln, 'kroot/kaggle/working/p111_feats.pkl'), 'rb'))
        assert d['sha']['p103_p2nodv_s11.pkl'][1].startswith('aa48ddfb'), ln
        it = d['cols'].index('best_tan')
        for m, r in d['mol'].items():
            s = predict(r['M'], d['cols'], rk)
            idx, scs, forms = order_list(s, r, pop)
            if not idx:
                continue
            i0 = idx[0]
            out[(ln, str(m))] = dict(top_smi=r['smiles'][i0], best_tan=float(r['M'][i0, it]), lib_max=float(d['BASE'][m]['lib_max']),
                                     s1=scs[0], s2=scs[1] if len(scs) > 1 else np.nan)
        print(f'[auc] v5 e1 {ln}: {len(d["mol"])} 分子', flush=True)
    return out


def stage_auc():
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    from sklearn.linear_model import LogisticRegression
    sys.path.insert(0, HERE)
    from p110_panel import clusters
    kc = {}
    def mk(x):
        if x not in kc:
            try:
                kc[x] = metric_key(x)
            except Exception:
                kc[x] = None
        return kc[x]
    D = pd.read_parquet(os.path.join(OUT, 'member.parquet'))
    D = D[D.panel.isin(['e180_400', 'rest1172'])].reset_index(drop=True)
    assert len(D) == 1572
    lanes = ['e180_400', 'rest_0', 'rest_1', 'rest_2']
    E1 = v5_e1(lanes)
    comp = {'e180_400': os.path.join(PR, 'p033/panels/e180_400'), **{f'rest_{k}': os.path.join(PR, 'p105/s1/comp', f'rest_{k}') for k in range(3)}}
    rows = []
    for ln in lanes:
        kw = os.path.join(PR, 'p112/runs/9c', ln, 'kroot/kaggle/working')
        PC = json.load(open(os.path.join(kw, 'pc_lists.json'))); ENG = json.load(open(os.path.join(kw, 'eng_lists.json')))
        te = pd.read_parquet(os.path.join(comp[ln], 'test.parquet'), columns=['molecule_id', 'adduct', 'precursor_mz'])
        te['molecule_id'] = te.molecule_id.astype(str)
        g = te.groupby('molecule_id')
        q = pd.DataFrame(dict(n_spec=g.size(), pmz=g.precursor_mz.median(), mh_frac=g.adduct.apply(lambda a: float((a == '[M+H]+').mean()))))
        for m in D[D.lane == ln].molecule_id:
            e = E1.get((ln, m)); p = PC.get(m) or {}; en = ENG.get(m) or {}
            r = dict(lane=ln, molecule_id=m, n_spec=int(q.loc[m, 'n_spec']), pmz=float(q.loc[m, 'pmz']), mh_frac=float(q.loc[m, 'mh_frac']), has_e1=e is not None)
            if p.get('pc'):
                r['rel'] = ((p['fz_top'] if p.get('fz_top') is not None else p['pc_fz'][0]) - p['best_pool_fz']) if np.isfinite(p['best_pool_fz']) else 1e9
            else:
                r['rel'] = -1e9
            r['lib_max'] = e['lib_max'] if e else 0.0
            r['tan_lib'] = e['best_tan'] if e else 0.0
            rank = 201
            if e and en.get('smiles'):
                k1 = mk(e['top_smi']); seen = []
                for x in en['smiles']:
                    k = mk(x)
                    if k is None or k in seen:
                        continue
                    seen.append(k)
                    if k == k1:
                        rank = len(seen); break
                    if len(seen) >= 200:
                        break
            r['e2rank'] = rank
            r['agree'] = float(rank == 1); r['g107'] = float(rank <= 8)
            rows.append(r)
    F = pd.DataFrame(rows)
    D = D.merge(F, on=['lane', 'molecule_id'], how='left', validate='1:1')
    assert D.has_e1.mean() > 0.95, D.has_e1.mean()
    for c in ('lib_max', 'tan_lib', 'rel', 'g107'):
        assert D[c].nunique() > 1, f'{c} が定数 (配線)'
    root, n_edge = clusters(D.tk.tolist(), D.smiles.tolist(), D.tk.tolist())
    D['cluster'] = root
    D['e2rank_neg'] = -D.e2rank
    PROX = ['lib_max', 'tan_lib', 'rel', 'agree', 'g107', 'e2rank_neg', 'quirk']
    NB, rng = 10000, np.random.default_rng(20261031)
    res = dict(n=len(D), n_cluster=int(D.cluster.nunique()), n_edge=int(n_edge), layers=D.layer.value_counts().to_dict(),
               has_e1=float(D.has_e1.mean()), no_pc=int((D.rel == -1e9).sum()), contrasts={})
    for a, b in (('C2a', 'C2b'), ('C2a', 'C3'), ('C2b', 'C3')):
        S = D[D.layer.isin([a, b])].reset_index(drop=True)
        y = (S.layer == a).values
        if y.sum() == 0 or (~y).sum() == 0:
            res['contrasts'][f'{a}|{b}'] = dict(n=[int(y.sum()), int((~y).sum())], readable=False, note='片方の層が 0 分子 (記述もできない)', reach_ii=[])
            print(f'[auc] {a}|{b} 片方が 0 分子 → 飛ばす', flush=True); continue
        X = np.c_[S.pmz.values, np.log(S.n_spec.values), S.mh_frac.values]
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        uc = S.cluster.unique(); fold = dict(zip(uc, np.random.default_rng(7).integers(0, 5, len(uc))))
        fo = S.cluster.map(fold).values; qz = np.zeros(len(S))
        for k in range(5):
            tr, ts = fo != k, fo == k
            if ts.sum() == 0 or len(set(y[tr])) < 2:
                continue
            qz[ts] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[ts])[:, 1]
        S['quirk'] = qz
        n_a, n_b = int(y.sum()), int((~y).sum())
        pt = {c: _auc(y, S[c].values) for c in PROX}
        sg = {c: (1 if pt[c] >= 0.5 else -1) for c in PROX}
        fold_ = lambda v, c: v if sg[c] > 0 else 1 - v
        u, inv = np.unique(S.cluster.values, return_inverse=True)
        members = [np.where(inv == i)[0] for i in range(len(u))]
        B = {c: [] for c in PROX}
        for _ in range(NB):
            ii = np.concatenate([members[j] for j in rng.integers(0, len(u), len(u))])
            for c in PROX:
                B[c].append(fold_(_auc(y[ii], S[c].values[ii]), c))
        B = {c: np.asarray(v) for c, v in B.items()}
        q = lambda v: [round(float(np.nanquantile(v, .025)), 4), round(float(np.nanquantile(v, .975)), 4)]
        a107 = fold_(pt['g107'], 'g107')
        rr = {}
        for c in PROX:
            af = fold_(pt[c], c)
            rr[c] = dict(auc_raw=round(pt[c], 4), auc=round(af, 4), ci=q(B[c]), dir=sg[c],
                         minus107=round(af - a107, 4), minus107_ci=q(B[c] - B['g107']),
                         bar=bool(af >= max(0.70, a107 + 0.05) and np.nanquantile(B[c] - B['g107'], .025) > 0) if c not in ('g107', 'quirk') else None)
        readable = bool(n_a >= 30 and n_b >= 30)
        res['contrasts'][f'{a}|{b}'] = dict(n=[n_a, n_b], readable=readable, auc107=round(a107, 4), proxies=rr,
                                            reach_ii=[c for c, v in rr.items() if v['bar'] and readable])
        print(f'[auc] {a}|{b} n={n_a},{n_b} readable={readable}', json.dumps({c: (v['auc'], v['ci']) for c, v in rr.items()}), flush=True)
    any_ii = [k for k, v in res['contrasts'].items() if v['reach_ii']]
    res['stop_2a'] = dict(any_reach_ii=any_ii, close_3H=not any_ii,
                          rule='読める対比 (各層 n ≥ 30) のどれでも (ii) (AUC ≥ max(0.70, AUC_107 + 0.05) かつ差の CI 下端 > 0) に届く推定の層が無ければ段 3H の枝を閉じる (3S は閉じない)')
    res['defn'] = dict(auc_orient='対の左の層を陽性にした AUC を auc_raw、比べる量は折り返し max(a, 1−a) (向きは全標本の点推定で固定、bootstrap も同じ向き)',
                       g107='engine 2 の list を metric_key で重複除去した順位で e1 (v5) の 1 位が ≤ 8 (2 値、棒)。e2rank_neg はその連続版 (200 位の外は 201)',
                       rel='c15 と同じ式 (fz_top か pc_fz[0]) − best_pool_fz、best_pool_fz が非有限なら 1e9、pc が無い分子は −1e9',
                       quirk='前駆体 m/z の中央値・log spectrum 数・MH の割合の標準化ロジスティック、塊 5 分割の交差予測',
                       cluster='正解の ECFP4 2048 Tc ≥ 0.85 の union-find (E180 400 + rest1172 を合わせて)', n_boot=NB, seed=20261031)
    D.drop(columns=['smiles']).to_parquet(os.path.join(OUT, 'auc_per_molecule.parquet'), index=False)
    json.dump(res, open(os.path.join(EV, 'auc.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(res['stop_2a'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['member', 'auc'])
    a = ap.parse_args()
    w = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    if a.stage == 'member':
        stage_member(w)
    else:
        stage_auc()
