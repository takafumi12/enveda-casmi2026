"""PROP-136 段 3 S3-3 (§2.6): δ_R の 155 列の表 (.venv、CPU)。scripts/p134/delta_tab.py --stage table の R 版。panel の点 (順位・RR) は見ない。

候補と共通の列は O と同じ (p134/feat120/<lane> の行・p134/cands/<set>)。e1__ の列だけ R_m の注入 (scripts/p136/hinj_m.py --mode set、
data/processed/p136/hfeat_m/<set>_up1_inj/c*of*.pkl) から、p136-rule-s3 の columns.json の 126 列 (121 + 元素 5 列 e1__el_*) を ok の印で揃える。
assert (delta_tab.py と同じ物 + R の分):
  候補の表と feat120 の (molecule_id, key) が同じ順 / 注入の部品の sha256 = p136-rule-s3 の e1_version の R_m / mode = set / analog_leak 0 /
  155 列が全部在る / e1__ の全欠け・全ゼロの列は O の同じ lane の表 (p134-feat/table.json) と H にある列だけ / 元素 5 列の分散 > 0 /
  無限の値 0 / C2 の正解の行の lib・e1__lib_* = 0 / noe1 ≤ max(5, 2%) / 共通 23 列の sha が O の表と同じ
→ data/processed/p136/feat_r/<lane>.parquet (git 外)、experiments/evidence/p136-s3/table_r.json
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p136/delta_tab_r.py [--lanes h,h_c1,ev1,...]
"""
import argparse, glob, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import delta_tab as DT  # noqa: E402  (scripts/p134/delta_tab.py、feat120・LANES・SET_OF・LIB0 だけ借りる)

assert DT.__file__.endswith('scripts/p134/delta_tab.py') and DT.P.endswith('processed/p134'), (DT.__file__, DT.P)
PR = DT.PR
HF = os.path.join(PR, 'p136/hfeat_m')
OUTD = os.path.join(PR, 'p136/feat_r')
EV = os.path.join(ROOT, 'experiments/evidence/p136-s3'); PJ = os.path.join(EV, 'table_r.json')
RS3 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-rule-s3/rules_s3.json')))
CJ = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-rule-s3/columns.json')))
FE = CJ['features']; assert len(FE) == 155
E1 = [c[4:] for c in FE if c.startswith('e1__')]; assert len(E1) == 126
EL = ['el_c', 'el_n', 'el_o', 'el_sum', 'el_rank']; assert set(EL) <= set(E1)
LANES = [l for l in DT.LANES if l != 'hx']
# --side s (S3-5 の特徴のずれの検査、24 人目): e1 の列を提出用の R_s の注入 (hinj_m.py --ident s --mode set、隠しなし) から。論点 4 により
# 出力は C の学習の器が読まない dir (p136/skew_s/feat/) と別の evidence (table_rs.json)。C2 の正解の行の lib = 0 は assert せず記録だけ
SIDE = dict(m=dict(hf=HF, stem='_up1_inj', name='R_m', outd=OUTD, pj=PJ),
            s=dict(hf=os.path.join(PR, 'p136/skew_s/hfeat'), stem='_inj_s', name='R_s_set', outd=os.path.join(PR, 'p136/skew_s/feat'),
                   pj=os.path.join(EV, 'table_rs.json')))
SD = SIDE['m']
OT = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-feat/table.json')))['sets']   # O の表 (比べる相手)


def log(*a):
    print('[p136 tab_r]', *a, flush=True)


def recs(l):
    s = DT.SET_OF[l]
    fz = RS3['e1_version']['R_m']
    out, cols, metas = {}, None, []
    fs = sorted(glob.glob(os.path.join(SD['hf'], f"{s}{SD['stem']}", 'c*of*.pkl')))
    assert fs, (s, '注入の出力が無い')
    n = int(os.path.basename(fs[0]).split('of')[1].split('.')[0])
    assert len(fs) == n, (s, 'chunk が揃っていない', fs)
    for f in fs:
        d = pickle.load(open(f, 'rb'))
        m = d['meta']
        assert m['mode'] == 'set' and m['parts']['name'] == SD['name'] and m['ident'] == (SD['name'] != 'R_m'), (f, m['mode'], m['parts'])
        if SD['name'] == 'R_m':
            assert all(m['parts']['sha'][r] == fz[r] for r in m['parts']['sha']), (f, '部品の sha256 が p136-rule-s3 と違う')
        else:
            assert not (set(m['parts']['sha'].values()) & {fz[r] for r in ('bank_A_m', 'view_B_m', 'view_D_m')}), (f, 'R_s の注入に R_m の重みがある')
        assert m['cnt']['analog_leak'] == 0 and m['rdkit'] == '2025.03.6', (f, m['cnt'], m['rdkit'])
        cols = cols or m['cols']
        assert m['cols'] == cols
        metas.append(dict(chunk=m['chunk'], cnt=m['cnt'], inj=m['inj_stats'], run_s=m['run_s']))
        for q, r in d['rec'].items():
            if s == 'h':
                ln, q = q.split(':', 1)
                if ln != l:
                    continue
            out[q] = (np.asarray(r['ok'], bool), list(r['key']), r['M'])
    return out, cols, metas


def main(lanes):
    import p120_feat as PF
    import p128_table as T8
    COMMON = PF.A_FEATS + PF.F_HP + PF.F_GLICE
    assert len(COMMON) == 23
    OUTD, PJ = SD['outd'], SD['pj']
    os.makedirs(OUTD, exist_ok=True); os.makedirs(EV, exist_ok=True)
    res = json.load(open(PJ))['sets'] if os.path.exists(PJ) else {}
    EVM = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet')); EVM['molecule_id'] = EVM.molecule_id.astype(str)
    ev_c2 = set(EVM.molecule_id[EVM.holdout == 'struct'])
    for l in lanes:
        out = os.path.join(OUTD, f'{l}.parquet')
        assert not os.path.exists(out), f'{out} が既にある'
        T = DT.feat120(l)
        C = pd.read_parquet(os.path.join(DT.P, 'cands', f'{DT.SET_OF[l]}.parquet')); C['molecule_id'] = C.molecule_id.astype(str)
        if DT.SET_OF[l] == 'h':
            C = C[C.molecule_id.str.startswith(l + ':')].copy(); C['molecule_id'] = C.molecule_id.str.split(':', n=1).str[1]
            C = C.reset_index(drop=True)
        assert len(C) == len(T) and (C.molecule_id.values == T.molecule_id.values).all() and (C.key.values == T.key.values).all(), \
            (l, '候補の表と feat120 の表の行が違う', len(C), len(T))
        R, cols, metas = recs(l)
        ci = [cols.index(c) for c in E1]
        V = np.full((len(T), len(E1)), np.nan, np.float32)
        okall = np.zeros(len(T), bool)
        keyne = 0; miss = []
        for m, ii in T.groupby('molecule_id', sort=False).indices.items():
            if m not in R:
                miss.append(m); continue
            ok, ks, M = R[m]
            assert len(ok) == len(ii) and int(ok.sum()) == len(ks) == M.shape[0], (l, m, len(ok), len(ii), len(ks), M.shape)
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
        D['qid'] = l + ':' + D.molecule_id
        lack = [c for c in FE if c not in D.columns]
        assert not lack, (l, 'δ_R の 155 列に無い列', lack)
        ec = ['e1__' + c for c in E1]
        X = D.loc[okall, ec]
        allnan = [c for c in ec if X[c].isna().all()]
        allzero = [c for c in ec if (X[c].fillna(0) == 0).all()]
        ref = [OT['h'], OT[l]]
        ok_nan = set().union(*[r['allnan_cols'] for r in ref]); ok_zero = set().union(*[r['allzero_cols'] for r in ref])
        assert set(allnan) <= ok_nan and set(allzero) <= ok_zero, (l, '全欠け・全ゼロの列が O の H・同じ lane と違う', allnan, allzero)
        elv = {c: float(np.nanvar(X['e1__' + c].values)) for c in EL}
        assert all(v > 0 for v in elv.values()), (l, '元素 5 列の分散が 0', elv)
        nonfin = int((~np.isfinite(X.values) & ~np.isnan(X.values)).sum())
        assert nonfin == 0, (l, '無限の値', nonfin)
        y = D.y.astype(bool)
        c2 = np.ones(len(D), bool) if l in DT.LIB0_ALL else (D.molecule_id.isin(ev_c2).values if l == 'ev1' else np.zeros(len(D), bool))
        Yok = D[y & D.e1_ok & c2]
        lib0 = {c: float(np.nanmax(np.abs(Yok[c].values))) if len(Yok) else None for c in DT.LIB0}
        assert SD['name'] != 'R_m' or all(v in (0, None) for v in lib0.values()), (l, 'C2 の正解の行に library の点', lib0)
        tr = D[y].groupby('molecule_id').e1_ok.any()
        noe1 = sorted(set(miss) | set(tr[~tr].index))
        assert len(noe1) <= max(5, 0.02 * D.molecule_id.nunique()), (l, 'noe1 が多い (配線の誤り?)', len(noe1))
        sh = T8.sha_cols(D, COMMON)
        assert sh == OT[l]['common23_sha'], (l, '共通 23 列が O の表と違う')
        D.to_parquet(out, index=False)
        res[l] = dict(rows=int(len(D)), mols=int(D.molecule_id.nunique()), e1_ok=int(okall.sum()), e1_not_ok=int((~okall).sum()),
                      e1_not_ok_O=OT[l]['e1_not_ok'], truth_rows=int(y.sum()), truth_not_ok=int((y & ~D.e1_ok).sum()), no_rec_mols=len(miss), noe1_mols=noe1,
                      noe1_mols_O=OT[l]['noe1_mols'], lib0_rows=int(len(Yok)), score_key_ne_table_key=keyne, allnan_cols=allnan, allzero_cols=allzero,
                      el_var=elv, lib0_truth_max=lib0, common23_sha=sh, m6_finite={c: float(D[c].notna().mean()) for c in T8.M6}, chunks=metas)
        log('table', l, json.dumps({k: v for k, v in res[l].items() if k != 'chunks'}, ensure_ascii=False, default=float))
        json.dump(dict(prop='PROP-136', id='p136-s3-tab' if SD['name'] == 'R_m' else 'p136-s3-5-skew',
                       stage='段 3 S3-3 δ_R の 155 列の表 (e1 = R_m の注入)' if SD['name'] == 'R_m' else '段 3 S3-5 特徴のずれの検査の表 (e1 = 提出用の R_s の注入、隠しなし)', e1_cols=['e1__' + c for c in E1],
                       columns='experiments/evidence/p136-rule-s3/columns.json', sets=res),
                  open(PJ, 'w'), indent=1, ensure_ascii=False, default=float)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', default=','.join(LANES))
    ap.add_argument('--side', default='m', choices=['m', 's'])
    a = ap.parse_args()
    SD = SIDE[a.side]
    ls = a.lanes.split(',')
    assert set(ls) <= set(LANES), ls
    main(ls)
