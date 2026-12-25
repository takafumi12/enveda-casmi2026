"""PROP-134 段 2 (f): δ の 150 列の表を up1 で (.venv、CPU)。panel の点 (順位・RR) は見ない。p130_s1 の cands・table の型。

--stage cands : 注入 (scripts/p134/hinj.py) の候補の表 → data/processed/p134/cands/<set>.parquet (molecule_id = 問いの id、key・mkey・smiles)。
                行は p134/feat120/<lane> (p120_feat の redirect の出力 = A_a_inB の行) そのままの順。set h = h ('h:' + id) と h_c1 ('h_c1:' + id) を
                縦に並べる (p128/cands/h と同じ形)。SMILES の欠け ≤ 0.1% を assert
--stage table : → data/processed/p134/feat/<lane>.parquet (git 外) = 共通 23 列 (feat120) + e1__ 129 列 (p134/hfeat/<set>_up1 の rec を ok の印で揃える)
                + 分子全体 6 列 (M6)。assert: 候補の表と feat120 の (molecule_id, key) が同じ順 / 注入の部品が up1 (own D の sha・Q の sha は
                hinj の hj_check 済み、ここでは own_d_sha) / analog_leak 0 / δ の 150 列 (p128-rule arms.delta.feats) が全部在る /
                e1__ の全欠け・全ゼロの列は H・旧の同じ組 (p128-k) にある列だけ / 無限の値 0 / **C2 の正解の行の lib・e1__lib_* = 0** (h・ev1 の C2 (holdout =
                struct)・mb32・e180_400・e180_rest1172 = 正解の構造が library に居ない。h_c1・ev1 の C1・mm2a は C1 のマスなので外す) / noe1 ≤ max(5, 2%)
→ experiments/evidence/p134-feat/table.json
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p134/delta_tab.py --stage cands|table [--lanes h,h_c1,ev1,...]
"""
import argparse, glob, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
# PROP-133: env P134T_DIR (PR からの相対) と P134T_EV で置き場を差し替える (scripts/p133/redirect.env、既定は p134 のまま)。lane hx = 試す問い
P = os.path.join(PR, os.environ.get('P134T_DIR', 'p134'))
EV = os.path.join(ROOT, os.environ.get('P134T_EV', 'experiments/evidence/p134-feat'))
LANES = ['h', 'h_c1', 'ev1', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172', 'hx', 'rm']   # rm = PROP-147 段 3 (--stage cands だけ、表は scripts/p147/tab_r_rm.py)
SET_OF = {l: ('h' if l in ('h', 'h_c1') else l) for l in LANES}
LIB0_ALL = ('h', 'mb32', 'e180_400', 'e180_rest1172')          # 正解の行は全部 C2 (library に正解の構造が居ない)
OLD_SETS = {'e180_rest1172': ['rest_0', 'rest_1', 'rest_2']}   # up1 の lane → 旧 (p128-k) の組
LIB0 = ['lib'] + ['e1__lib_' + c for c in ('max', 'mean', 'top3', 'nspec', 'cos', 'hit', 'same_adduct', 'x_fz')]
UP1_SHA = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-up/up1_outputs.json')))
OWN_D_SHA = UP1_SHA['p134/dft_up1/own_d_s11/dft_ema.pt']


def log(*a):
    print('[p134 tab]', *a, flush=True)


def feat120(l):
    T = pd.read_parquet(os.path.join(P, 'feat120', f'{l}.parquet')); T['molecule_id'] = T.molecule_id.astype(str)
    return T


def stage_cands(lanes):
    os.makedirs(os.path.join(P, 'cands'), exist_ok=True)
    sets = list(dict.fromkeys(SET_OF[l] for l in lanes))
    for s in sets:
        out = os.path.join(P, 'cands', f'{s}.parquet')
        assert not os.path.exists(out), f'{out} が既にある'
        parts = []
        for l in ([x for x in ('h', 'h_c1')] if s == 'h' else [s]):
            T = feat120(l)[['molecule_id', 'key', 'mkey', 'smiles']].copy()
            if s == 'h':
                T['molecule_id'] = l + ':' + T.molecule_id
            parts.append(T)
        F = pd.concat(parts, ignore_index=True)
        assert len(F) and F.smiles.notna().mean() > 0.999, (s, '候補の SMILES の欠け', int(F.smiles.isna().sum()))
        F['smiles'] = F.smiles.fillna('')
        F.to_parquet(out, index=False)
        log('cands', s, len(F), '行', F.molecule_id.nunique(), '分子', 'SMILES 欠け', int((F.smiles == '').sum()))


def recs(l):
    s = SET_OF[l]
    out, cols, rk, metas = {}, None, None, []
    fs = sorted(glob.glob(os.path.join(P, 'hfeat', f'{s}_up1', 'c*of*.pkl')))
    assert fs, (s, '注入の出力が無い')
    n = int(os.path.basename(fs[0]).split('of')[1].split('.')[0])
    assert len(fs) == n, (s, 'chunk が揃っていない', fs)
    for f in fs:
        d = pickle.load(open(f, 'rb'))
        m = d['meta']
        assert m['parts'].get('own_d_sha') == OWN_D_SHA and m['parts'].get('name') == 'up1', (f, m['parts'])
        assert m['cnt']['analog_leak'] == 0, (f, m['cnt'])
        cols, rk = cols or m['cols'], rk or m['rk_feats']
        assert m['cols'] == cols and m['rk_feats'] == rk
        metas.append(dict(chunk=m['chunk'], cnt=m['cnt'], run_s=m['run_s']))
        for q, r in d['rec'].items():
            if s == 'h':
                ln, q = q.split(':', 1)
                if ln != l:
                    continue
            out[q] = (np.asarray(r['ok'], bool), list(r['key']), r['M'])
    return out, cols, rk, metas


def stage_table(lanes):
    assert 'rm' not in lanes, 'lane rm の表は scripts/p147/tab_r_rm.py (O の注入を使わない、p147-s3/e1_ident.json)'
    import p120_feat as PF
    import p128_table as T8
    COMMON = PF.A_FEATS + PF.F_HP + PF.F_GLICE
    assert len(COMMON) == 23
    FE = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-rule/rules.json')))['arms']['delta']['feats']
    assert len(FE) == 150
    K8 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-k/table.json')))['sets']
    H = K8['h']
    os.makedirs(os.path.join(P, 'feat'), exist_ok=True); os.makedirs(EV, exist_ok=True)
    pj = os.path.join(EV, 'table.json')
    res = json.load(open(pj))['sets'] if os.path.exists(pj) else {}
    EVM = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet')); EVM['molecule_id'] = EVM.molecule_id.astype(str)
    ev_c2 = set(EVM.molecule_id[EVM.holdout == 'struct'])
    hx_c2 = set()
    if 'hx' in lanes:      # hx の C2 (c2a・c2b・e180c2b) = hide == 'h' (構造ごとに外した、正解の構造が library に居ない)
        HXM = pd.read_parquet(os.path.join(PR, 'p133/hx/panel/meta.parquet'), columns=['molecule_id', 'hide'])
        hx_c2 = set(HXM.molecule_id[HXM.hide == 'h'].astype(str))
        assert len(hx_c2) > 1000, len(hx_c2)
    for l in lanes:
        out = os.path.join(P, 'feat', f'{l}.parquet')
        assert not os.path.exists(out), f'{out} が既にある'
        T = feat120(l)
        C = pd.read_parquet(os.path.join(P, 'cands', f'{SET_OF[l]}.parquet')); C['molecule_id'] = C.molecule_id.astype(str)
        if SET_OF[l] == 'h':
            C = C[C.molecule_id.str.startswith(l + ':')].copy(); C['molecule_id'] = C.molecule_id.str.split(':', n=1).str[1]
            C = C.reset_index(drop=True)
        assert len(C) == len(T) and (C.molecule_id.values == T.molecule_id.values).all() and (C.key.values == T.key.values).all(), \
            (l, '候補の表と feat120 の表の行が違う', len(C), len(T))
        R, cols, rk, metas = recs(l)
        E1 = T8.e1_cols(rk)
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
        assert not lack, (l, 'δ の 150 列に無い列', lack)
        for c in T8.K6:
            assert c in D.columns, (l, 'K6', c)
        ec = ['e1__' + c for c in E1]
        X = D.loc[okall, ec]
        allnan = [c for c in ec if X[c].isna().all()]
        allzero = [c for c in ec if (X[c].fillna(0) == 0).all()]
        # 比べる相手 = H と、同じ組の旧の表 (p128-k)。mb32 (32 分子) は旧でも e1__analog_struct__subf_ac_max が全ゼロ (11-08、hinj の 1 回目で H だけと比べて落ちた)
        ref = [H] + [K8[o] for o in OLD_SETS.get(l, [l]) if o in K8]
        ok_nan = set().union(*[r['allnan_cols'] for r in ref]); ok_zero = set().union(*[r['allzero_cols'] for r in ref])
        assert set(allnan) <= ok_nan and set(allzero) <= ok_zero, (l, '全欠け・全ゼロの列が H・旧の同じ組と違う', allnan, allzero)
        nonfin = int((~np.isfinite(X.values) & ~np.isnan(X.values)).sum())
        assert nonfin == 0, (l, '無限の値', nonfin)
        y = D.y.astype(bool)
        c2 = np.ones(len(D), bool) if l in LIB0_ALL else (D.molecule_id.isin(ev_c2).values if l == 'ev1' else
                                                          (D.molecule_id.isin(hx_c2).values if l == 'hx' else np.zeros(len(D), bool)))
        lib0_drop = []
        if l == 'hx':
            # PROP-133 (11-09): engine 1 の key (互変異性の扱いが casmi.metric と違う) で正解と同じ化合物になる別の構造 (metric の key は別) が
            # library に残ると、C2 の問いでも正解の行に library の点が付く (Xc2a_157718_0: 正解 DDQXWGZCOZQXKT ↔ upstream の AGDYAXVVGWSTRN、
            # scripts/p133/z_keyne.py)。C2 の旗で C1 の目印を学ばせないよう、その問いを表から落として記録する (≤ 5 問いを assert)
            hit = (y & D.e1_ok).values & c2 & (np.abs(D[LIB0].fillna(0).values) > 0).any(1)
            lib0_drop = sorted(set(D.molecule_id.values[hit]))
            assert len(lib0_drop) <= 5, (l, 'C2 の正解の行に library の点がある問いが多い (配線の誤り?)', len(lib0_drop))
            if lib0_drop:
                keep_ = ~D.molecule_id.isin(lib0_drop).values
                D, T = D[keep_].reset_index(drop=True), T[keep_].reset_index(drop=True)
                okall, c2, y = okall[keep_], c2[keep_], D.y.astype(bool)
                miss = [m for m in miss if m not in lib0_drop]
                log('table', l, 'C2 の正解の行に library の点 → 落とす問い', lib0_drop)
        Yok = D[y & D.e1_ok & c2]
        lib0 = {c: float(np.nanmax(np.abs(Yok[c].values))) if len(Yok) else None for c in LIB0}
        assert all(v in (0, None) for v in lib0.values()), (l, 'C2 の正解の行に library の点', lib0)
        tr = D[y].groupby('molecule_id').e1_ok.any()
        noe1 = sorted(set(miss) | set(tr[~tr].index))
        assert len(noe1) <= max(5, 0.02 * D.molecule_id.nunique()), (l, 'noe1 が多い (配線の誤り?)', len(noe1))
        D.to_parquet(out, index=False)
        res[l] = dict(rows=int(len(D)), mols=int(D.molecule_id.nunique()), e1_ok=int(okall.sum()), e1_not_ok=int((~okall).sum()),
                      truth_rows=int(y.sum()), truth_not_ok=int((y & ~D.e1_ok).sum()), no_rec_mols=len(miss), noe1_mols=noe1,
                      lib0_rows=int(len(Yok)), lib0_drop_mols=lib0_drop, score_key_ne_table_key=keyne, allnan_cols=allnan, allzero_cols=allzero, lib0_truth_max=lib0,
                      common23_sha=T8.sha_cols(T, COMMON), common23_sha_delta=T8.sha_cols(D, COMMON),
                      m6_finite={c: float(D[c].notna().mean()) for c in T8.M6}, chunks=metas)
        assert res[l]['common23_sha'] == res[l]['common23_sha_delta']
        log('table', l, json.dumps({k: v for k, v in res[l].items() if k != 'chunks'}, ensure_ascii=False, default=float))
        json.dump(dict(prop=os.environ.get('P134T_PROP', 'PROP-134'), stage='段 2 (f) δ の 150 列の表 (up1)', e1_cols=['e1__' + c for c in E1], sets=res),
                  open(pj, 'w'), indent=1, ensure_ascii=False, default=float)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['cands', 'table'])
    ap.add_argument('--lanes', default=','.join(LANES))
    a = ap.parse_args()
    ls = a.lanes.split(',')
    assert set(ls) <= set(LANES), ls
    dict(cands=stage_cands, table=stage_table)[a.stage](ls)
