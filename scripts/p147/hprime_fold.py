"""PROP-147 段 0 (K-θ の続き、§2.1 の H′ の行): hx の H の兄弟の行の A の頭の列 (A_a・A_a_rank・A_a_gap) を、兄弟を学んでいない H′ の点に替える (.venv・CPU 16)。

K-θ (fit_b.py --stage sib) で hx の正解の行の A_a の SMD (H の兄弟あり − なし) が線 0.2 を越えた (C1 0.37・C2a 0.55・C2b 0.48) → §2.1 の規則:
「その行を割りごとの H′ の点 (兄弟を学んでいない割り) に替える。割りごとの H′ が無ければ兄弟を外して学び直す」。
  兄弟の定義: H′ の学習の問い (p117_score.h_queries の use、h・h_c1) の正解の構造と、hx の正解の構造が key・roles の塊・ECFP4 Tc ≥ 0.85 で当たる
             (fit_b.stage_sib と同じ式。stage_sib は C の H の 1,137 分子に対して数えたが、H′ はもっと広い問いで学ぶので、ここは H′ の問いに対して数え直す)
  1 つの割りだけの兄弟 → 割り k の H′ (hprime.py の H の OOF と同じ器: fold_Q(Q, k)、木の数は T 組の n_a、4 seed の平均)
  複数の割りの兄弟     → 割りごとの H′ ではどれも学んでいる → 兄弟の塊 (cid) を外した Q で学び直す (兄弟の割りの組ごとに 1 本、4 seed)
  集合 (表に入る候補 = A_a_inB) は替えない (行は p133/fit/train.parquet のまま)。A_a_rank は全部の候補の中の順位 (hprime.ranks と同じ)、
  A_a_gap = A_a − 集合の行の最大 (p120_feat.load_set と同じ式)。集合から出入りする候補の数は記述として数える
identity: (1) 割り k の H′ を H の割り k の分子に当てた点 = p134/a_out/h.parquet の A_a (|差| < 1e-6)
          (2) 列の式: 保存の hx の a_out (p133/a_out/hx.parquet) から A_a_rank・A_a_gap を作り直すと train.parquet の hx の行と全行一致
出力: data/processed/p147/fit_b/hprime_fold.parquet (替えた行: qid・molecule_id・key・A_a・A_a_rank・A_a_gap・inB_new)、
      experiments/evidence/p147-s0/hprime_fold.json (替えた後の SMD)
usage: PYTHONPATH=<wt>/src CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/hprime_fold.py
"""
import json, os, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.dirname(HERE); ROOT = os.path.dirname(SC)
sys.path.insert(0, os.path.join(SC, 'p134')); sys.path.insert(0, SC); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import hprime as HP  # noqa: E402

M, S, PR, P134 = HP.M, HP.S, HP.PR, HP.P134
P133 = os.path.join(PR, 'p133')
P133T = os.path.join(P133, 'fit/train.parquet')
HXP = os.path.join(P133, 'hx/panel')
OUTB = os.path.join(PR, 'p147/fit_b')
OUT = os.path.join(OUTB, 'hprime_fold.parquet')
EV0 = os.path.join(ROOT, 'experiments/evidence/p147-s0')
HXK = ('c1q', 'c1s', 'c2a', 'c2b', 'e180c1', 'e180c2b')
T0 = time.time()


def log(*a):
    print(f'[p147 hprime_fold {time.time() - T0:.0f}s]', *a, flush=True)


def smd_tab(pos, col, sibset):
    out = {}
    pos = pos.assign(sibH=pos.molecule_id.isin(sibset))
    for lay, g in [('all', pos)] + list(pos.groupby('layer')):
        a, b = g[col][g.sibH].astype(float), g[col][~g.sibH].astype(float)
        sp = np.sqrt((a.var() + b.var()) / 2) if len(a) > 1 and len(b) > 1 else np.nan
        out[lay] = dict(n_sib=int(len(a)), n_nosib=int(len(b)), mean_sib=float(a.mean()) if len(a) else None, mean_nosib=float(b.mean()),
                        smd=float((a.mean() - b.mean()) / sp) if sp and np.isfinite(sp) else None)
    return out


def main():
    import lightgbm as lgb
    from rdkit import DataStructs
    from casmi import metric, roles as RO
    assert metric.rdkit_version_ok()
    HP.set_dirs({'h': os.path.join(P134, 'feat117'), 'h_c1': os.path.join(P134, 'feat117_hc1raw'),
                 'ev1': os.path.join(P134, 'feat117'), 'hx': (os.path.join(P133, 'feat117'), 'hx')})
    HP.prefill_lay()
    te = pd.read_parquet(os.path.join(HXP, 'test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    S._LAY['hx'] = S.lay_from_test(te)
    S.H3_UP1 = True
    Q, rep = S.h_queries()
    assert set(Q.lane) == {'h', 'h_c1'}
    ref = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-feat/hprime.json')))
    NA = {int(k): int(v) for k, v in ref['n_a'].items()}
    assert sorted(NA) == sorted(M.SEEDS4)
    res = dict(prop='PROP-147', id='p147-s0 H′ の兄弟の差し替え', n_a=NA, queries=rep)
    fq, _ = M.folds(Q)
    Q = Q.assign(fold=fq)
    Qu = Q[Q.use].copy(); Qu['molecule_id'] = Qu.molecule_id.astype(str)
    tr_h = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet')); tr_h['molecule_id'] = tr_h.molecule_id.astype(str)
    tk, ts = dict(zip(tr_h.molecule_id, tr_h.key)), dict(zip(tr_h.molecule_id, tr_h.smiles))
    assert Qu.molecule_id.isin(tk).all(), 'H′ の問いの正解が h の truth に無い'
    Qu['key'] = Qu.molecule_id.map(tk)
    # C の H の割り (train.parquet の f) と H′ の割りが同じ式か
    TT = pd.read_parquet(P133T, columns=['qid', 'molecule_id', 'kind', 'layer', 'key', 'y_mk', 'A_a', 'A_a_rank', 'A_a_gap', 'cluster', 'f'])
    TT['molecule_id'] = TT.molecule_id.astype(str)
    fh = TT[TT.kind == 'H'].groupby('molecule_id').f.first()
    qf = dict(zip(Q.molecule_id.astype(str), Q.fold))
    ne = int(sum(qf.get(m, -9) != f for m, f in fh.items()))
    res['h_fold_mismatch_vs_C'] = ne
    assert ne == 0, ('C の H の割りと H′ の割りが違う', ne)
    res['n_hprime_use'] = int(len(Qu)); res['n_C_H_not_in_hprime_use'] = int(len(set(fh.index) - set(Qu.molecule_id)))
    # ---------------- 兄弟 (H′ の問いに対して)
    R = RO          # fit_b の R (= fit_x の casmi.roles) と同じ
    st = R._all_structs()
    cl_of = dict(zip(st.key, st.cluster))
    hx = TT[TT.kind.isin(HXK)].copy()
    trx = pd.read_parquet(os.path.join(HXP, 'truth.parquet')); trx['molecule_id'] = trx.molecule_id.astype(str)
    trx = trx[trx.molecule_id.isin(set(hx.molecule_id))]
    mol_key = trx.groupby('molecule_id').key.apply(set)
    ux = trx.drop_duplicates('key')
    fx = R._fps(ux.smiles.astype(str).tolist())
    fq_fp = R._fps([ts[m] for m in Qu.molecule_id])
    hcl = hx.drop_duplicates('molecule_id').set_index('molecule_id').cluster
    qkey, qcl, qcid = Qu.key.values, np.array([cl_of.get(k) for k in Qu.key]), Qu.cid.values
    qcl_set = {}
    for c, cid in zip(qcl, qcid):
        if isinstance(c, str):
            qcl_set.setdefault(c, set()).add(cid)
    key2idx = {}
    for i, k in enumerate(qkey):
        key2idx.setdefault(k, []).append(i)
    # hx の構造の key → 当たる H′ の問いの cid の集合
    hit_cid = {}
    for key, f in zip(ux.key, fx):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(f, fq_fp))
        idx = set(np.flatnonzero(sims >= R.TC_SIB)) | set(key2idx.get(key, []))
        c = cl_of.get(key)
        cids = {qcid[i] for i in idx}
        if isinstance(c, str):
            cids |= qcl_set.get(c, set())
        if cids:
            hit_cid[key] = cids
    cid_fold = dict(zip(Q.cid, Q.fold))
    sib_cid = {}
    for m in hcl.index:
        cids = set().union(*[hit_cid.get(k, set()) for k in mol_key.get(m, set())]) | qcl_set.get(hcl[m], set())
        if cids:
            sib_cid[m] = cids
    sib_f = {m: tuple(sorted({int(cid_fold[c]) for c in cs})) for m, cs in sib_cid.items()}
    sbC = json.load(open(os.path.join(OUTB, 'sib.json')))['sib']
    anyC = set().union(*map(set, sbC.values()))
    res['sib_hprime'] = dict(n_mols=len(sib_f), n_by_nfold={str(n): int(sum(len(v) == n for v in sib_f.values())) for n in range(1, 6)},
                             n_C_sib_not_in=len(anyC - set(sib_f)), n_extra_vs_C=len(set(sib_f) - anyC))
    log('兄弟 (H′ の問い)', res['sib_hprime'])
    # ---------------- 模型: 割り k (単独) と兄弟の塊を外した組
    groups = {}
    for m, fs in sib_f.items():
        groups.setdefault(fs if len(fs) == 1 else ('x',) + fs, []).append(m)

    def fit4(Qk):
        Xk, _ = M.train_table(Qk)
        tr = Xk[~Xk.valid]
        bs = {}
        for sd in M.SEEDS4:
            p = M.prm('binary', sd); p.pop('eval_at', None); p['metric'] = 'binary_logloss'
            bst = lgb.train(p, lgb.Dataset(tr[M.FEATS], tr.y.astype(int), weight=tr['w']), num_boost_round=NA[sd])
            assert bst.current_iteration() == NA[sd]
            bs[sd] = bst
        return bs, int(len(tr)), set(tr.molecule_id.astype(str))

    def pred4(bs, X):
        return np.mean([bs[sd].predict(X[M.FEATS]) for sd in M.SEEDS4], 0).astype(np.float32)
    TH, _ = HP.load('h')
    aoh = pd.read_parquet(os.path.join(P134, 'a_out/h.parquet'))
    assert (aoh.key.values == TH.key.values).all()
    THx, Mx = HP.load('hx')
    THx['molecule_id'] = THx.molecule_id.astype(str)
    newA = np.full(len(THx), np.nan, np.float32)
    res['models'] = {}
    for g, mols in sorted(groups.items(), key=lambda x: str(x[0])):
        if g[0] != 'x':
            k = g[0]
            Qk, evq = M.fold_Q(Q, k)
            excl_cids = set(evq.cid)
        else:
            excl_cids = set().union(*[sib_cid[m] for m in mols])
            Qk = Q[~Q.cid.isin(excl_cids)].copy()
            _, es = M.folds(Qk); Qk['valid'] = es
        bs, ntr, trm = fit4(Qk)
        leak = sum(bool(sib_cid[m] & set(Qu[Qu.molecule_id.isin(trm)].cid)) for m in mols)
        assert leak == 0, ('兄弟の塊が学習に残った', g, leak)
        info = dict(n_mols=len(mols), n_excl_cid=len(excl_cids), n_train_rows=ntr)
        if g[0] != 'x':     # identity (1): H の割り k の分子に当てる = 保存の H の OOF
            rk = np.where(TH.molecule_id.astype(str).isin(set(evq.molecule_id.astype(str))).values)[0]
            info['ident_h_oof_max_abs'] = float(np.max(np.abs(pred4(bs, TH.iloc[rk]) - aoh.A_a.values[rk])))
            assert info['ident_h_oof_max_abs'] < 1e-6, ('identity: 割り k の H′ が保存の H の OOF と違う', g, info)
        rx = np.where(THx.molecule_id.isin(set(mols)).values)[0]
        newA[rx] = pred4(bs, THx.iloc[rx])
        res['models'][str(g)] = info
        log('模型', g, info)
    # ---------------- 列の作り直し (identity (2) を先に)
    aox = pd.read_parquet(os.path.join(P133, 'a_out/hx.parquet')); aox['molecule_id'] = aox.molecule_id.astype(str)
    assert (aox.key.values == THx.key.values).all() and (aox.molecule_id.values == THx.molecule_id.values).all()
    br = M.bnd(THx)
    assert (HP.ranks(aox.A_a.values, br) == aox.A_a_rank.values).all(), 'identity (2): A_a_rank の式'
    h = hx[['qid', 'molecule_id', 'key', 'A_a', 'A_a_rank', 'A_a_gap']].merge(
        aox[['molecule_id', 'key', 'A_a', 'A_a_rank']].rename(columns={'A_a': 'A0', 'A_a_rank': 'R0'}), on=['molecule_id', 'key'], how='left', validate='m:1')
    assert h.A0.notna().all() and (h.A0.values == h.A_a.values).all() and (h.R0.values == h.A_a_rank.values).all(), 'identity (2): train の hx の行 ≠ a_out'
    gap0 = h.A_a - h.groupby('qid').A_a.transform('max')
    res['ident_gap_max_abs'] = float(np.max(np.abs(gap0.values - h.A_a_gap.values)))
    assert res['ident_gap_max_abs'] < 1e-6, ('identity (2): A_a_gap の式', res['ident_gap_max_abs'])
    rep_m = set(sib_f)
    a2 = aox.copy()
    msk = a2.molecule_id.isin(rep_m).values
    assert not np.isnan(newA[msk]).any() and np.isnan(newA[~msk]).all()
    a2.loc[msk, 'A_a'] = newA[msk]
    a2['A_a_rank'] = HP.ranks(a2.A_a.values, br)
    a2['inB_new'] = a2.A_a_rank.values <= a2.n_B.values
    o = h[h.molecule_id.isin(rep_m)][['qid', 'molecule_id', 'key', 'A_a']].rename(columns={'A_a': 'A_a_old'}).merge(
        a2[['molecule_id', 'key', 'A_a', 'A_a_rank', 'inB_new']], on=['molecule_id', 'key'], how='left', validate='m:1')
    o['A_a_gap'] = (o.A_a - o.groupby('qid').A_a.transform('max')).astype(np.float32)
    sub = a2[msk]
    res['set_change'] = dict(n_mols=len(rep_m), rows_in_set=int(len(o)), rows_leave=int((~o.inB_new).sum()),
                             rows_enter=int((sub.inB_new & ~aox.A_a_inB[msk]).sum()),
                             mols_truth_in_set_old=int(aox[msk & aox.y.values & aox.A_a_inB.values].molecule_id.nunique()),
                             mols_truth_in_set_new=int(a2[msk & a2.y.values & a2.inB_new.values].molecule_id.nunique()))
    log('集合の出入り (記述、集合は替えない)', res['set_change'])
    os.makedirs(OUTB, exist_ok=True)
    o[['qid', 'molecule_id', 'key', 'A_a', 'A_a_rank', 'A_a_gap', 'inB_new', 'A_a_old']].to_parquet(OUT, index=False)
    # ---------------- SMD (替える前・後、兄弟は C の H の兄弟 (sib.json) と H′ の兄弟の 2 通り)
    pos = hx[hx.y_mk.astype(bool)][['qid', 'molecule_id', 'key', 'layer', 'A_a']].copy()
    pos = pos.merge(o[['qid', 'key', 'A_a']].rename(columns={'A_a': 'A_new'}), on=['qid', 'key'], how='left')
    pos['A_new'] = pos.A_new.fillna(pos.A_a)
    res['smd'] = {'before_sibC': smd_tab(pos, 'A_a', anyC), 'after_sibC': smd_tab(pos, 'A_new', anyC),
                  'before_sibHp': smd_tab(pos, 'A_a', set(sib_f)), 'after_sibHp': smd_tab(pos, 'A_new', set(sib_f))}
    res['smd_line'] = 0.2
    res['smd_after_hit'] = any(v['smd'] is not None and abs(v['smd']) >= 0.2 and v['n_sib'] >= 20
                               for k in ('after_sibC', 'after_sibHp') for v in res['smd'][k].values())
    for k, v in res['smd'].items():
        log('SMD', k, {l: (x['n_sib'], None if x['smd'] is None else round(x['smd'], 3)) for l, x in v.items()})
    res['out'] = os.path.relpath(OUT, PR); res['secs'] = round(time.time() - T0, 1)
    os.makedirs(EV0, exist_ok=True)
    json.dump(res, open(os.path.join(EV0, 'hprime_fold.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('done')


if __name__ == '__main__':
    main()
