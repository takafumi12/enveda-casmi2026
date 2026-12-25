"""PROP-147 段 3: lane rm (R_m の模擬の群) の δ_R の 155 列の表 (.venv、CPU)。O の注入 (scripts/p134/hinj.py) を使わない。
表 = <根>/feat120/rm (共通 23 列・層の列) + R_m の注入 (scripts/p136/hinj_m.py --set rm --mode set → <根>/hfeat_m/rm_up1_inj/c*of*.pkl) の
126 列 (p136-rule-s3 の columns.json) + e1_ok + 分子全体 6 列 (M6、scripts/p134/delta_tab.py と同じ式) + qid。<根> = env P147_RM_ROOT (既定 p147/rm)。

O の注入を省いてよい根拠 (--ident、p147-s3/e1_ident.json): hx の 6 問い (kind ごと) で、この経路 (feat120 + R_m の注入) の表と
tab_r_hx の経路 (O の表 p133/feat/hx から e1__ を外し R_m の注入に替える) の表が全列 max abs ≤ 1e-6・行と (molecule_id, key) が同じ。
O の表が e1 以外に持ち込むのは「C2 の正解の行に library の点がある問いを落とす」だけで、それはここで R_m の e1__lib_* で行う。

assert (tab_r_hx と同じ物): 候補の表と feat120 の (molecule_id, key) が同じ順 / 注入の部品の sha256 = p136-rule-s3 の R_m / mode set /
  analog_leak 0 / rdkit 2025.03.6 / 155 列が全部在る / e1__ の全欠け・全ゼロの列は δ_R の H・EV1 の表にある列だけ / 元素 5 列の分散 > 0 /
  無限 0 / C2 (hide == 'h') の正解の行の lib・e1__lib_* = 0 (落とした後) / e1_ok ≥ 98% / noe1 ≤ max(5, 2%) / 共通 23 列の sha が feat120 と同じ
落とす問いの線 (rm の 11,101 問い): 構造 (key) で ≤ 5 かつ問いで ≤ 0.2% (C2 の問い)。hx の線 (≤ 5 問い) は落ちる原因 (engine 1 の key と
  casmi.metric の key の違い) が構造の単位で、hx は 1 構造 ≈ 1 問いだった。rm は 1 構造に平均 2.7 問い (11,101 / 4,090) なので構造で数え直す
→ <根>/feat_r/rm.parquet (git 外)、<EV>/table_r_rm.json (EV = env P134T_EV、既定 experiments/evidence/p147-s3)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/tab_r_rm.py [--ident]
"""
import argparse, glob, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
RMR = os.path.join(PR, os.environ.get('P147_RM_ROOT', 'p147/rm'))
assert RMR.startswith(os.path.join(PR, 'p147/rm')), RMR
EV = os.path.join(ROOT, os.environ.get('P134T_EV', 'experiments/evidence/p147-s3'))
RS3 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-rule-s3/rules_s3.json')))
CJ = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-rule-s3/columns.json')))
FE = CJ['features']; assert len(FE) == 155
E1 = [c[4:] for c in FE if c.startswith('e1__')]; assert len(E1) == 126
EL = ['el_c', 'el_n', 'el_o', 'el_sum', 'el_rank']
LIB0 = ['lib'] + ['e1__lib_' + c for c in ('max', 'mean', 'top3', 'nspec', 'cos', 'hit', 'same_adduct', 'x_fz')]
TR = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/table_r.json')))['sets']
DROP_KEYS, DROP_FRAC = 5, 0.002
KEYNE_FRAC = 0.005      # p128 の NB の R4 の線 (注入の score_key と C の表の key の食い違い ≤ 0.5%)。手元 hx 428 / 744,623・H 96 / 147,600


def keyne_check(keyne):
    """keyne の行の表の SMILES と注入の SMILES が同じ構造か (casmi.metric の key で)。返り値 = (別の構造の行の数、例、型の数)"""
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi import metric as MT

    def mk(s, std):
        if s is None:
            return None
        if std:
            s = MT.standardize_candidate(s)
        return MT.metric_key(s) if s else None
    bad, ex, kind = 0, [], dict(same_smiles=0, same_metric_key=0, same_after_standardize=0)
    for m, tk, ik, ts, is_ in keyne:
        if ts is not None and ts == is_:
            kind['same_smiles'] += 1
        elif mk(ts, False) is not None and mk(ts, False) == mk(is_, False):
            kind['same_metric_key'] += 1
        elif mk(ts, True) is not None and mk(ts, True) == mk(is_, True):
            kind['same_after_standardize'] += 1
        else:
            bad += 1
            if len(ex) < 10:
                ex.append([m, tk, ik, ts, is_])
    return bad, ex, kind


def log(*a):
    print('[p147 tab_r_rm]', *a, flush=True)


def load_recs(hf, nchunk=None):
    fz = RS3['e1_version']['R_m']
    fs = sorted(glob.glob(os.path.join(hf, 'c*of*.pkl')))
    assert fs, (hf, '注入の出力が無い')
    n = int(os.path.basename(fs[0]).split('of')[1].split('.')[0])
    if nchunk is None:
        assert len(fs) == n, ('chunk が揃っていない', len(fs), n)
    R, cols, metas = {}, None, []
    for f in fs[:nchunk] if nchunk else fs:
        d = pickle.load(open(f, 'rb')); m = d['meta']
        assert m['mode'] == 'set' and m['parts']['name'] == 'R_m' and not m['ident'], (f, m['mode'], m['parts'])
        assert all(m['parts']['sha'][r] == fz[r] for r in m['parts']['sha']), (f, '部品の sha256 が p136-rule-s3 と違う')
        assert m['cnt']['analog_leak'] == 0 and m['rdkit'] == '2025.03.6', (f, m['cnt'], m['rdkit'])
        cols = cols or m['cols']; assert m['cols'] == cols
        metas.append(dict(chunk=m['chunk'], cnt=m['cnt'], inj=m['inj_stats'], run_s=m['run_s']))
        for q, r in d['rec'].items():
            R[q] = (np.asarray(r['ok'], bool), list(r['key']), r['M'], list(r['smiles']))
    return R, cols, metas


def put_e1(T, R, cols):
    ci = [cols.index(c) for c in E1]
    V = np.full((len(T), len(E1)), np.nan, np.float32); okall = np.zeros(len(T), bool)
    keyne, miss = [], []          # keyne = 注入の key と表の key が違う行 (molecule_id, 表の key, 注入の key, 表の SMILES, 注入の SMILES)
    tsm = T.smiles.values if 'smiles' in T.columns else None
    for m, ii in T.groupby('molecule_id', sort=False).indices.items():
        if m not in R:
            miss.append(m); continue
        ok, ks, M, ss = R[m]
        assert len(ok) == len(ii) and int(ok.sum()) == len(ks) == M.shape[0] == len(ss), (m, len(ok), len(ii), len(ks), M.shape)
        jj = ii[ok]
        for e in np.where(T.key.values[jj] != np.asarray(ks))[0]:
            keyne.append((m, T.key.values[jj[e]], ks[e], None if tsm is None else tsm[jj[e]], ss[e]))
        V[jj] = M[:, ci]; okall[jj] = True
    D = pd.concat([T, pd.DataFrame(V, columns=['e1__' + c for c in E1], index=T.index)], axis=1)
    D['e1_ok'] = okall
    return D, okall, keyne, miss


def direct(T, R, cols, lane):
    """feat120 + R_m の e1 + delta_tab の分子全体 6 列・qid (delta_tab.stage_table の式そのまま)"""
    import p128_table as T8
    D, okall, keyne, miss = put_e1(T.reset_index(drop=True), R, cols)
    D['gl_mrank'], D['gl_mgap'] = T8.mol_rank_gap(D, 'gl')
    D['ice_mrank'], D['ice_mgap'] = T8.mol_rank_gap(D, 'ice')
    D['frag_mrank'], _ = T8.mol_rank_gap(D, 'frag')
    D['frag_mz'] = T8.mol_z(D, 'frag')
    D['qid'] = lane + ':' + D.molecule_id
    return D, okall, keyne, miss


def feat120(p):
    T = pd.read_parquet(p); T['molecule_id'] = T.molecule_id.astype(str)
    return T


def ident(nq_per_kind=1):
    """hx の 6 問い (kind ごとに 1) で direct の表 = tab_r_hx の経路の表"""
    R, cols, _ = load_recs(os.path.join(PR, 'p147/hfeat_m/hx_up1_inj'), nchunk=1)
    HXM = pd.read_parquet(os.path.join(PR, 'p133/hx/panel/meta.parquet'), columns=['molecule_id', 'kind']); HXM['molecule_id'] = HXM.molecule_id.astype(str)
    HXM = HXM[HXM.molecule_id.isin(set(R))]
    pick = HXM.groupby('kind').molecule_id.apply(lambda x: sorted(x)[:nq_per_kind]).explode().tolist()
    assert len(pick) == 6 * nq_per_kind, (pick, '6 kind が chunk 0 に揃わない')
    F = feat120(os.path.join(PR, 'p133/feat120/hx.parquet')); F = F[F.molecule_id.isin(pick)]
    C = pd.read_parquet(os.path.join(PR, 'p133/cands/hx.parquet')); C['molecule_id'] = C.molecule_id.astype(str); C = C[C.molecule_id.isin(pick)]
    assert (C.molecule_id.values == F.molecule_id.values).all() and (C.key.values == F.key.values).all()
    Dd, _, _, _ = direct(F, R, cols, 'hx')
    O = feat120(os.path.join(PR, 'p133/feat/hx.parquet')); O = O[O.molecule_id.isin(pick)].reset_index(drop=True)
    To = O.drop(columns=[c for c in O.columns if c.startswith('e1__')] + ['e1_ok'])
    Do, _, _, _ = put_e1(To, R, cols)                                   # tab_r_hx の経路
    rows_eq = len(Dd) == len(Do) and (Dd.molecule_id.values == Do.molecule_id.values).all() and (Dd.key.values == Do.key.values).all()
    cols_eq = set(Dd.columns) == set(Do.columns)
    diff, nonnum = {}, []
    for c in sorted(set(Dd.columns) & set(Do.columns)):
        a, b = Dd[c].values, Do[c].values
        if np.issubdtype(np.asarray(a).dtype, np.number) or a.dtype == bool:
            a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
            both = np.isnan(a) & np.isnan(b)
            d = np.where(both, 0.0, np.abs(a - b)); d = np.where(np.isnan(d), np.inf, d)
            diff[c] = float(d.max()) if len(d) else 0.0
        else:
            diff[c] = 0.0 if all((x == y) or (x is None and y is None) or (isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y))
                                 for x, y in zip(a, b)) else float('inf')
            nonnum.append(c)
    mx = max(diff.values())
    fe_mx = max(diff[c] for c in FE)
    pass_ = bool(rows_eq and cols_eq and mx <= 1e-6)
    res = dict(prop='PROP-147', id='p147-s3', stage='段 3 lane rm: O の注入を省く identity (hx の 6 問い、direct vs tab_r_hx の経路)',
               queries=pick, rows=int(len(Dd)), rows_eq=bool(rows_eq), cols_eq=bool(cols_eq), only_direct=sorted(set(Dd.columns) - set(Do.columns)),
               only_O=sorted(set(Do.columns) - set(Dd.columns)), max_abs_all=mx, max_abs_155=fe_mx, n_cols=len(diff), nonnum_cols=nonnum,
               worst=sorted(diff.items(), key=lambda x: -x[1])[:5], line=1e-6, pass_=pass_,
               note='O の表の行の落とし (lib0_drop: Xc2a_157718_0) はこの 6 問いに居ない。rm では direct の中で R_m の e1__lib_* で同じ規則を当てる')
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'e1_ident.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('IDENT', json.dumps({k: v for k, v in res.items() if k != 'worst'}, ensure_ascii=False, default=float), res['worst'])
    assert pass_, 'identity 不成立 → O の注入を chain に含める'


def main():
    import p120_feat as PF
    import p128_table as T8
    COMMON = PF.A_FEATS + PF.F_HP + PF.F_GLICE
    smoke = RMR.rstrip('/').endswith('/smoke')
    out = os.path.join(RMR, 'feat_r/rm.parquet'); evj = os.path.join(EV, 'table_r_rm.json')
    assert not os.path.exists(out), f'{out} が既にある'
    os.makedirs(os.path.dirname(out), exist_ok=True); os.makedirs(EV, exist_ok=True)
    R, cols, metas = load_recs(os.path.join(RMR, 'hfeat_m/rm_up1_inj'))
    T = feat120(os.path.join(RMR, 'feat120/rm.parquet'))
    C = pd.read_parquet(os.path.join(RMR, 'cands/rm.parquet')); C['molecule_id'] = C.molecule_id.astype(str)
    assert len(C) == len(T) and (C.molecule_id.values == T.molecule_id.values).all() and (C.key.values == T.key.values).all(), \
        ('候補の表と feat120 の表の行が違う', len(C), len(T))
    sh0 = T8.sha_cols(T, COMMON)
    D, okall, keyne, miss = direct(T, R, cols, 'rm')
    kn_bad, kn_ex, kn_kind = keyne_check(keyne)
    lack = [c for c in FE if c not in D.columns]
    assert not lack, ('δ_R の 155 列に無い列', lack)
    M = pd.read_parquet(os.path.join(RMR, 'panel/meta.parquet'), columns=['molecule_id', 'hide', 'key']); M['molecule_id'] = M.molecule_id.astype(str)
    c2set = set(M.molecule_id[M.hide == 'h'])
    c2 = D.molecule_id.isin(c2set).values
    y = D.y.astype(bool).values
    hit = y & okall & c2 & (np.abs(D[LIB0].fillna(0).values) > 0).any(1)
    drop = sorted(set(D.molecule_id.values[hit]))
    dkeys = sorted(set(M.set_index('molecule_id').loc[drop, 'key'])) if drop else []
    assert len(dkeys) <= DROP_KEYS and len(drop) <= max(DROP_KEYS, DROP_FRAC * len(c2set)), \
        ('C2 の正解の行に library の点がある問いが多い (配線の誤り?)', len(drop), len(dkeys))
    if drop:
        keep = ~D.molecule_id.isin(drop).values
        D = D[keep].reset_index(drop=True); okall, c2, y = okall[keep], c2[keep], y[keep]
        miss = [m for m in miss if m not in drop]
        log('C2 の正解の行に library の点 → 落とす問い', len(drop), '構造', dkeys)
    ec = ['e1__' + c for c in E1]
    X = D.loc[okall, ec]
    allnan = [c for c in ec if X[c].isna().all()]
    allzero = [c for c in ec if (X[c].fillna(0) == 0).all()]
    ok_nan = set().union(*[TR[l]['allnan_cols'] for l in ('h', 'ev1')]); ok_zero = set().union(*[TR[l]['allzero_cols'] for l in ('h', 'ev1')])
    elv = {c: float(np.nanvar(X['e1__' + c].values)) for c in EL}
    nonfin = int((~np.isfinite(X.values) & ~np.isnan(X.values)).sum())
    Yok = D[y & okall & c2]
    lib0 = {c: float(np.nanmax(np.abs(Yok[c].values))) if len(Yok) else None for c in LIB0}
    tr = D[y].groupby('molecule_id').e1_ok.any()
    noe1 = sorted(set(miss) | set(tr[~tr].index))
    sh = T8.sha_cols(D, COMMON)
    res = dict(prop='PROP-147', id='p147-s3', stage='段 3 lane rm の δ_R の 155 列の表 (e1 = R_m の注入、O の注入なし)', root=os.path.relpath(RMR, PR),
               rows=int(len(D)), mols=int(D.molecule_id.nunique()), e1_ok=int(okall.sum()), e1_not_ok=int((~okall).sum()), truth_rows=int(y.sum()),
               truth_not_ok=int((y & ~okall).sum()), no_rec_mols=len(miss), noe1_mols=noe1, lib0_rows=int(len(Yok)), lib0_drop_mols=drop,
               lib0_drop_keys=dkeys, drop_line=dict(keys=DROP_KEYS, frac=DROP_FRAC, n_c2=len(c2set)), score_key_ne_table_key=len(keyne),
               keyne_rule=dict(id='p147-rule-rmkeyne', frac_line=KEYNE_FRAC, frac=len(keyne) / max(int(okall.sum()), 1), kind=kn_kind, bad=kn_bad, bad_ex=kn_ex),
               allnan_cols=allnan, allzero_cols=allzero, el_var=elv, lib0_truth_max=lib0, nonfinite=nonfin, common23_sha=sh,
               common23_sha_feat120=sh0 if not drop else None, chunks=metas)
    json.dump(res, open(evj, 'w'), indent=1, ensure_ascii=False, default=float)
    log('検査', json.dumps({k: v for k, v in res.items() if k != 'chunks'}, ensure_ascii=False, default=float))
    if not smoke:          # smoke (6 問い) は列の全ゼロ・分散が問いの数で決まるので記録だけ
        assert set(allnan) <= ok_nan and set(allzero) <= ok_zero, ('全欠け・全ゼロの列が δ_R の H・EV1 と違う', allnan, allzero)
        assert all(v > 0 for v in elv.values()), ('元素 5 列の分散が 0', elv)
        assert len(noe1) <= max(5, 0.02 * D.molecule_id.nunique()), ('noe1 が多い', len(noe1))
        assert okall.mean() >= 0.98, ('e1_ok < 98%', okall.mean())
    assert nonfin == 0, ('無限の値', nonfin)
    assert all(v in (0, None) for v in lib0.values()), ('C2 の正解の行に library の点', lib0)
    # keyne の規則 (rule.json の addenda p147-rule-rmkeyne、11-15): 行は位置で付ける (delta_tab_r・tab_r_hx と同じ)。key の違いは engine 1 の key と
    # casmi.metric の key の違い (互変異性・電荷の書き方) だけであることを全行で確かめる = 表の SMILES と注入の SMILES が同じ構造
    # (metric_key が一致、または standardize_candidate の後の metric_key が一致)。率は p128 の NB の R4 の線 (0.5%) 以下
    assert kn_bad == 0, ('注入の key と表の key が違い、SMILES も別の構造の行 (配線の誤り)', kn_bad, kn_ex)
    assert len(keyne) <= KEYNE_FRAC * okall.sum(), ('注入の key と表の key が違う行が多い', len(keyne), int(okall.sum()))
    if not drop:
        assert sh == sh0, ('共通 23 列が feat120 と違う', sh, sh0)
    D.to_parquet(out, index=False)
    log('DONE', out, len(D), '行', D.molecule_id.nunique(), '問い')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ident', action='store_true')
    a = ap.parse_args()
    ident() if a.ident else main()
