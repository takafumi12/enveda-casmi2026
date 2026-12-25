"""PROP-130 段 1 の J (c2) 3 set (j_alt・j_e180・j_np) の器 (.venv、CPU)。panel の点 (順位・RR) は見ない。

--stage aout  : p118/a_out/<set> を「集合に正解の分子」(p130/q/questions.parquet の inset) だけに絞る → data/processed/p130/a_out/<set>.parquet
                (p130_redirect.env で p120_smi・p120_feat が読む。行の順・列は元のまま)
--stage cands : 注入 (p130_h.py) の候補の表 → data/processed/p130/cands/<set>.parquet (molecule_id = 分子の id、key・smiles)。
                行の順は p120_feat.load_set と同じ (A_a_inB の行 → SMILES の表と (molecule_id, key) で left merge → (molecule_id, A_a_rank) の安定ソート)。
                mkey は付けない (table で p120_feat の表の mkey を使う。行の順の一致は table で assert)
--stage table : p128_table.stage_table の型で δ の 150 列の表 → data/processed/p130/feat/<set>.parquet (git 外)
                = 共通 23 列 (p130/feat120 = p120_feat の redirect の出力) + e1__ 129 列 (p130/hfeat の rec を ok の印で揃える) + 分子全体 6 列 (M6)
                assert: 候補の表と p120_feat の表の (molecule_id, key) が同じ順 / 注入の部品が H・J 抜き (own_d_sha d958e250) / analog_leak 0 /
                class 2 の J の正解の行の lib・e1__lib_{max,mean,top3,nspec,cos,hit,same_adduct,x_fz} = 0 (自分の構造の library が隠れている) /
                δ の 150 列 (p128-rule arms.delta.feats) が全部在る / e1__ の全欠け・全ゼロの列 (H の表と同じ列だけ許す) / 無限の値 0
                noe1 (rec の無い問い・正解の行に e1 の無い問い) は数えて記す (学習から外すのは段 2)
→ experiments/evidence/p130-feat/table.json
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p130_s1.py --stage aout|cands|table [--sets j_alt,j_e180,j_np]
"""
import argparse, glob, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
P = os.path.join(PR, 'p130')
EV = os.path.join(ROOT, 'experiments/evidence/p130-feat')
SETS = ['j_alt', 'j_e180', 'j_np']
HJ_OWN_D_SHA = 'd958e2508d408a3f3680afbbb66cc4b1180a5fd21d355163428ece031ade62bc'
LIB0 = ['lib'] + ['e1__lib_' + c for c in ('max', 'mean', 'top3', 'nspec', 'cos', 'hit', 'same_adduct', 'x_fz')]


def log(*a):
    print('[p130 s1]', *a, flush=True)


def inset(s):
    Q = pd.read_parquet(os.path.join(P, 'q/questions.parquet'))
    q = Q[(Q.set == s) & Q.inset]
    assert len(q), s
    return set(q.molecule_id.astype(str))


def stage_aout(sets):
    os.makedirs(os.path.join(P, 'a_out'), exist_ok=True)
    rep = {}
    for s in sets:
        out = os.path.join(P, 'a_out', f'{s}.parquet')
        assert not os.path.exists(out), f'{out} が既にある'
        a = pd.read_parquet(os.path.join(PR, 'p118/a_out', f'{s}.parquet'))
        keep = inset(s)
        b = a[a.molecule_id.astype(str).isin(keep)]
        assert b.molecule_id.astype(str).nunique() == len(keep), (s, '集合に正解の分子が a_out に無い')
        # 集合に正解が居ることを a_out の側でも確かめる (A_a_inB ∧ y の行が分子ごとにある)
        hit = b[b.A_a_inB & b.y.astype(bool)].molecule_id.astype(str).nunique()
        assert hit == len(keep), (s, '集合に正解の無い分子', len(keep) - hit)
        b.to_parquet(out, index=False)
        rep[s] = dict(mols=len(keep), rows=int(len(b)), rows_inB=int(b.A_a_inB.sum()), mols_all=int(a.molecule_id.nunique()))
        log('aout', s, rep[s])
    return rep


def cands_of(s):
    a = pd.read_parquet(os.path.join(P, 'a_out', f'{s}.parquet'), columns=['molecule_id', 'key', 'A_a_rank', 'A_a_inB'])
    a = a[a.A_a_inB].drop(columns='A_a_inB')
    sm = pd.read_parquet(os.path.join(P, 'smi', f'{s}.parquet'))
    a['molecule_id'] = a.molecule_id.astype(str); sm['molecule_id'] = sm.molecule_id.astype(str)
    n0 = len(a)
    a = a.merge(sm[['molecule_id', 'key', 'smiles']], on=['molecule_id', 'key'], how='left')
    assert len(a) == n0 == len(sm), (s, len(a), len(sm))
    a = a.sort_values(['molecule_id', 'A_a_rank'], kind='stable').reset_index(drop=True)
    return a[['molecule_id', 'key', 'smiles']]


def stage_cands(sets):
    os.makedirs(os.path.join(P, 'cands'), exist_ok=True)
    for s in sets:
        F = cands_of(s)
        assert len(F) and F.smiles.notna().mean() > 0.999, (s, '候補の SMILES の欠け', int(F.smiles.isna().sum()))
        F['smiles'] = F.smiles.fillna('')
        F.to_parquet(os.path.join(P, 'cands', f'{s}.parquet'), index=False)
        log('cands', s, len(F), '行', F.molecule_id.nunique(), '分子', 'SMILES 欠け', int((F.smiles == '').sum()))


def recs(s):
    out, cols, rk, metas = {}, None, None, []
    fs = sorted(glob.glob(os.path.join(P, 'hfeat', s, 'c*of*.pkl')))
    assert fs, (s, '注入の出力が無い')
    n = int(os.path.basename(fs[0]).split('of')[1].split('.')[0])
    assert len(fs) == n, (s, 'chunk が揃っていない', fs)
    for f in fs:
        d = pickle.load(open(f, 'rb'))
        m = d['meta']
        assert m['parts'].get('own_d_sha') == HJ_OWN_D_SHA, (f, m['parts'])
        assert m['cnt']['analog_leak'] == 0, (f, m['cnt'])
        cols, rk = cols or m['cols'], rk or m['rk_feats']
        assert m['cols'] == cols and m['rk_feats'] == rk
        metas.append(dict(chunk=m['chunk'], cnt=m['cnt'], run_s=m['run_s']))
        for q, r in d['rec'].items():
            out[q] = (np.asarray(r['ok'], bool), list(r['key']), r['M'])
    return out, cols, rk, metas


def stage_table(sets):
    import p120_feat as PF
    import p128_table as T8
    COMMON = PF.A_FEATS + PF.F_HP + PF.F_GLICE
    assert len(COMMON) == 23
    FE = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-rule/rules.json')))['arms']['delta']['feats']
    assert len(FE) == 150
    H = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-k/table.json')))['sets']['h']
    os.makedirs(os.path.join(P, 'feat'), exist_ok=True); os.makedirs(EV, exist_ok=True)
    pj = os.path.join(EV, 'table.json')
    res = json.load(open(pj))['sets'] if os.path.exists(pj) else {}
    for s in sets:
        out = os.path.join(P, 'feat', f'{s}.parquet')
        assert not os.path.exists(out), f'{out} が既にある'
        T = pd.read_parquet(os.path.join(P, 'feat120', f'{s}.parquet')); T['molecule_id'] = T.molecule_id.astype(str)
        C = pd.read_parquet(os.path.join(P, 'cands', f'{s}.parquet')); C['molecule_id'] = C.molecule_id.astype(str)
        assert len(C) == len(T) and (C.molecule_id.values == T.molecule_id.values).all() and (C.key.values == T.key.values).all(), \
            (s, '候補の表と p120_feat の表の行が違う', len(C), len(T))
        R, cols, rk, metas = recs(s)
        E1 = T8.e1_cols(rk)
        ci = [cols.index(c) for c in E1]
        V = np.full((len(T), len(E1)), np.nan, np.float32)
        okall = np.zeros(len(T), bool)
        keyne = 0; miss = []
        for m, ii in T.groupby('molecule_id', sort=False).indices.items():
            if m not in R:
                miss.append(m); continue
            ok, ks, M = R[m]
            assert len(ok) == len(ii) and int(ok.sum()) == len(ks) == M.shape[0], (s, m, len(ok), len(ii), len(ks), M.shape)
            jj = ii[ok]
            keyne += int((T.key.values[jj] != np.asarray(ks)).sum())
            V[jj] = M[:, ci].astype(np.float32)
            okall[jj] = True
        D = pd.concat([T, pd.DataFrame(V, columns=['e1__' + c for c in E1], index=T.index)], axis=1)
        D['e1_ok'] = okall
        D['gl_mrank'], D['gl_mgap'] = T8.mol_rank_gap(D, 'gl')
        D['ice_mrank'], D['ice_mgap'] = T8.mol_rank_gap(D, 'ice')
        D['frag_mrank'], _ = T8.mol_rank_gap(D, 'frag')
        D['frag_mz'] = T8.mol_z(D, 'frag')
        D['qid'] = s + ':' + D.molecule_id
        lack = [c for c in FE if c not in D.columns]
        assert not lack, (s, 'δ の 150 列に無い列', lack)
        for c in T8.K6:
            assert c in D.columns, (s, 'K6', c)
        ec = ['e1__' + c for c in E1]
        X = D.loc[okall, ec]
        allnan = [c for c in ec if X[c].isna().all()]
        allzero = [c for c in ec if (X[c].fillna(0) == 0).all()]
        assert set(allnan) <= set(H['allnan_cols']) and set(allzero) <= set(H['allzero_cols']), (s, '全欠け・全ゼロの列が H と違う', allnan, allzero)
        nonfin = int((~np.isfinite(X.values) & ~np.isnan(X.values)).sum())
        assert nonfin == 0, (s, '無限の値', nonfin)
        y = D.y.astype(bool)
        Yok = D[y & D.e1_ok]
        lib0 = {c: float(np.nanmax(np.abs(Yok[c].values))) if len(Yok) else None for c in LIB0}
        assert all(v == 0 for v in lib0.values()), (s, 'class 2 の J の正解の行に library の点', lib0)
        tr = D[y].groupby('molecule_id').e1_ok.any()
        noe1 = sorted(set(miss) | set(tr[~tr].index))
        assert len(noe1) <= max(5, 0.02 * D.molecule_id.nunique()), (s, 'noe1 が多い (配線の誤り?)', len(noe1))
        D.to_parquet(out, index=False)
        res[s] = dict(rows=int(len(D)), mols=int(D.molecule_id.nunique()), e1_ok=int(okall.sum()), e1_not_ok=int((~okall).sum()),
                      truth_rows=int(y.sum()), truth_not_ok=int((y & ~D.e1_ok).sum()), no_rec_mols=len(miss), noe1_mols=noe1,
                      score_key_ne_table_key=keyne, allnan_cols=allnan, allzero_cols=allzero, lib0_truth_max=lib0,
                      common23_sha=T8.sha_cols(T, COMMON), common23_sha_delta=T8.sha_cols(D, COMMON),
                      m6_finite={c: float(D[c].notna().mean()) for c in T8.M6}, chunks=metas)
        assert res[s]['common23_sha'] == res[s]['common23_sha_delta']
        log('table', s, json.dumps({k: v for k, v in res[s].items() if k != 'chunks'}, ensure_ascii=False, default=float))
        json.dump(dict(prop='PROP-130', stage='p130 段 1 の J (c2) の δ の表', e1_cols=['e1__' + c for c in E1], sets=res),
                  open(pj, 'w'), indent=1, ensure_ascii=False, default=float)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['aout', 'cands', 'table'])
    ap.add_argument('--sets', default=','.join(SETS))
    a = ap.parse_args()
    ss = a.sets.split(',')
    assert set(ss) <= set(SETS), ss
    if a.stage == 'aout':
        r = stage_aout(ss)
        os.makedirs(EV, exist_ok=True)
        json.dump(dict(prop='PROP-130', stage='aout (集合に正解の分子に絞る)', sets=r), open(os.path.join(EV, 'aout.json'), 'w'), indent=1)
    else:
        dict(cands=stage_cands, table=stage_table)[a.stage](ss)
