"""PROP-146 起案の段の gate 0 (読むだけ、CPU 数分): 未使用の天然物 250 構造 (EV1.C1 の source == dev_np_c1) を C の学習に入れられるかを数える。
正解の順位・点は読まない (腕の値を見ずに設計を決めるため)。

  (1) 使える問い: p134/feat/ev1.parquet の 250 分子で、候補の行・正解の行 (lanes_ymk の ev1 = casmi.metric の key)・e1_ok の行がある数
      (137 の fit_x の prep と同じ定義 = 正解の行 ∧ e1_ok の行)
  (2) 封印: 250 の塊か Tc >= 0.85 の近傍に FC1 (role final) の構造が居る数 (居れば FinalTrain / CrossSplit の器が落とす = 学習から外す必要)
  (3) near: 250 (と 241 ∪ 250 の 491) を学ぶとき採点から外れる EV1 の分子の数 (層ごと)
  (4) 群: 491 を塊 ∪ Tc >= 0.85 の union-find でまとめた群の数と大きさ、5 割り (sha256(salt#群) % 5) の割りごとの構造の数の幅
  (5) H・hx の問いの key と 250 の key の重なり (0 のはず)
  (6) 250 の参照の本数の帯 (up1 の学習に残る行) と test 型のマス (c1_samelib == same=0) の数
出力: experiments/evidence/p146-gate0-pre/gate0_pre.json
起動: PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p146/gate0_pre.py
"""
import hashlib, json, os, pickle, sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from casmi import roles as RO  # noqa: E402

assert str(Path(RO.__file__).resolve()).startswith(str(ROOT / 'src')), RO.__file__
PR = Path(os.path.realpath(ROOT / 'data')) / 'processed'
EV = ROOT / 'experiments/evidence/p146-gate0-pre'
TC = RO.TC_SIB


def uf_groups(keys, smiles, clusters):
    fps = RO._fps(smiles)
    n = len(keys); par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    sim = np.array([DataStructs.BulkTanimotoSimilarity(fps[i], fps) for i in range(n)])
    for i in range(n):
        for j in range(i + 1, n):
            if (isinstance(clusters[i], str) and clusters[i] == clusters[j]) or sim[i, j] >= TC:
                a, b = f(i), f(j)
                if a != b:
                    par[a] = b
    root = [f(i) for i in range(n)]
    members = {}
    for i, r in enumerate(root):
        members.setdefault(r, []).append(keys[i])
    name = {r: min(v) for r, v in members.items()}
    return [name[r] for r in root]


def main():
    S = pd.read_parquet(RO.RV / 'structs.parquet', columns=['group_id', 'key', 'smiles_orig', 'cluster', 'role', 'holdout', 'source'])
    U = S[S.source == 'dev_np_c1'].reset_index(drop=True)
    N = S[S.source == 'np_examples'].reset_index(drop=True)
    assert len(U) == 250 and len(N) == 241 and U.key.is_unique, (len(U), len(N))
    assert (U.role == 'dev').all() and (U.holdout == 'query').all()
    rep = dict(prop='PROP-146', stage='起案の gate 0 (読むだけ)', n_unused=len(U), n_np=len(N))

    # (1) 使える問い
    M = pd.read_parquet(PR / 'p134/panels/ev1/meta.parquet', columns=['molecule_id', 'group_id', 'key', 'source'])
    M['molecule_id'] = M.molecule_id.astype(str)
    Mu = M[M.source == 'dev_np_c1']
    assert len(Mu) == 250 and set(Mu.key) == set(U.key), ('EV1 の meta の未使用 250 と台帳が違う', len(Mu))
    LY = pickle.load(open(PR / 'p133/fit/lanes_ymk.pkl', 'rb'))
    F = pd.read_parquet(PR / 'p134/feat/ev1.parquet', columns=['molecule_id', 'key', 'y', 'e1_ok'])
    F['molecule_id'] = F.molecule_id.astype(str)
    assert len(LY['ev1']) == len(F)
    F['y_mk'] = np.asarray(LY['ev1']).astype(bool)
    Fu = F[F.molecule_id.isin(set(Mu.molecule_id))]
    g = Fu.groupby('molecule_id').agg(n=('key', 'size'), pos=('y_mk', 'any'), e1=('e1_ok', 'any'))
    g = g.reindex(sorted(Mu.molecule_id)).fillna({'n': 0, 'pos': False, 'e1': False})
    usable = g.index[g.pos.astype(bool) & g.e1.astype(bool)]
    rep['usable'] = dict(n_mol_in_table=int(Fu.molecule_id.nunique()), no_cand=int((g.n == 0).sum()), no_truth=int((~g.pos.astype(bool)).sum()),
                         no_e1=int((~g.e1.astype(bool)).sum()), usable=int(len(usable)), rows=int(len(Fu)),
                         cand_per_q_median=float(g.n.median()))
    Fn = F[F.molecule_id.isin(set(M.molecule_id[M.source == 'np_examples']))]
    gn = Fn.groupby('molecule_id').agg(pos=('y_mk', 'any'), e1=('e1_ok', 'any'))
    rep['usable_np241_ref'] = int((gn.pos & gn.e1).sum())

    # (2)(3) 封印と near (250 だけ / 491)
    others = S[S.role.isin(('final', 'dev'))]
    ofp = RO._fps(others.smiles_orig.tolist())
    okeys = others.key.tolist(); orole = others.role.tolist(); osrc = others.source.tolist()
    lay = dict(zip(M.key, M.source))

    def near_of(learn):
        cl = set(learn.cluster.dropna())
        rest = others[~others.key.isin(set(learn.key))]
        hit = rest[rest.cluster.isin(cl)]
        fc1_cl = int((hit.role == 'final').sum())
        near = set(hit.key[hit.role == 'dev'])
        fc1_tc = set()
        lk = set(learn.key)
        for fp in RO._fps(learn.smiles_orig.tolist()):
            sim = DataStructs.BulkTanimotoSimilarity(fp, ofp)
            for j, v in enumerate(sim):
                if v >= TC and okeys[j] not in lk:
                    (fc1_tc.add(okeys[j]) if orole[j] == 'final' else near.add(okeys[j]))
        by = pd.Series([lay.get(k, '?') for k in near]).value_counts().to_dict() if near else {}
        return dict(fc1_same_cluster=fc1_cl, fc1_tc_ge_085=len(fc1_tc), fc1_tc_keys=sorted(fc1_tc)[:20], n_near_ev1=len(near), near_by_source=by), near
    rep['seal_250'], near250 = near_of(U)
    rep['seal_491'], near491 = near_of(pd.concat([U, N], ignore_index=True))
    # 250 の塊ごと FC1 に触れる構造 (学習から外す候補) を数える
    fc1 = S[S.role == 'final']
    rep['u_in_fc1_cluster'] = int(U.cluster.isin(set(fc1.cluster.dropna())).sum())

    # (4) 491 の群と 5 割り
    A = pd.concat([N.assign(src='np'), U.assign(src='unused')], ignore_index=True)
    A['grp'] = uf_groups(A.key.tolist(), A.smiles_orig.tolist(), A.cluster.tolist())
    gsz = A.grp.value_counts()
    mixed = A.groupby('grp').src.nunique()
    rep['groups_491'] = dict(n_grp=int(A.grp.nunique()), size_hist=gsz.value_counts().sort_index().to_dict(),
                             max_size=int(gsz.max()), n_grp_mixed_np_unused=int((mixed > 1).sum()),
                             n_grp_unused_only=int(A[A.src == 'unused'].grp.nunique() - (mixed > 1).sum()))
    folds = {}
    for r in range(1, 6):
        salt = f'p146-u5-r{r}'
        fo = A.grp.map(lambda x: int.from_bytes(hashlib.sha256(f'{salt}#{x}'.encode()).digest()[:8], 'big') % 5)
        ct = pd.crosstab(fo, A.src)
        folds[salt] = dict(np=ct['np'].tolist(), unused=ct['unused'].tolist())
    rep['folds5_try'] = folds

    # (5) H・hx と 250 の key の重なり
    trh = pd.read_parquet(PR / 'p096/panels/h/truth.parquet', columns=['key'])
    trx = pd.read_parquet(PR / 'p133/hx/panel/truth.parquet', columns=['key'])
    rep['h_overlap'] = dict(h=len(set(trh.key) & set(U.key)), hx=len(set(trx.key) & set(U.key)))

    # (6) 参照の本数の帯と test 型のマス
    SP = pd.read_parquet(RO.RV / 'spectra.parquet', columns=['row', 'group_id', 'excl'])
    SP = SP[SP.group_id.isin(set(U.group_id))]
    nref = SP[SP.excl == ''].groupby('group_id').size()
    U['nref'] = U.group_id.map(nref).fillna(0).astype(int)
    rep['nref_250'] = dict(median=float(U.nref.median()), le10=int((U.nref <= 10).sum()), b11_100=int(((U.nref > 10) & (U.nref <= 100)).sum()),
                           gt100=int((U.nref > 100).sum()))
    res = pickle.load(open(PR / 'p137/fit/s1/res.pkl', 'rb'))
    E = res['E']
    eu = E[E.source == 'dev_np_c1']
    rep['testcell_250'] = eu.c1_samelib.value_counts().to_dict()
    rep['testcell_usable'] = eu[eu.molecule_id.astype(str).isin(set(usable))].c1_samelib.value_counts().to_dict()
    # (7) 正解の行の特徴の水準 (memory train-sim-feature-level-becomes-class-cue): 学ぶ問いの型が判定の lane と並ぶか (記述)
    cols = ['lib', 'ctx_libmax', 'e1__lib_nspec', 'fz', 'fz_gap']
    F7 = pd.read_parquet(PR / 'p134/feat/ev1.parquet', columns=['molecule_id'] + cols)
    F7['molecule_id'] = F7.molecule_id.astype(str)
    F7['y_mk'] = np.asarray(LY['ev1']).astype(bool)
    F7 = F7[F7.y_mk]
    sl = dict(zip(E.molecule_id.astype(str), E.c1_samelib))
    src = dict(zip(M.molecule_id, M.source))
    F7['grp'] = [('np' if src.get(m) == 'np_examples' else ('unused_' + ('test' if sl.get(m) == 'same=0' else 'nontest')) if src.get(m) == 'dev_np_c1' else None)
                 for m in F7.molecule_id]
    TT = pd.read_parquet(PR / 'p133/fit/train.parquet', columns=['qid', 'kind', 'layer', 'y_mk'] + cols)
    TH = TT[(TT.kind == 'H') & (TT.layer == 'C1') & TT.y_mk.astype(bool)].assign(grp='H_C1')
    L = pd.concat([F7[F7.grp.notna()][['grp'] + cols], TH[['grp'] + cols]], ignore_index=True)
    rep['truth_feat_median'] = {g: {c: round(float(v), 4) for c, v in d[cols].median().items()} | dict(n=int(len(d)))
                                for g, d in L.groupby('grp')}
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(EV / 'gate0_pre.json', 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    main()
