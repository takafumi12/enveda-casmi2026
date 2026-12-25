"""PROP-147 段 4 の「今の C + pop」の欄 (p147ap) の §2.6 の条件 (d) の nb_assert (addenda のレビュー p147-rule-smk-a の R1)。
線は rule.json の addendum **p147-rule-apnb** (11-17 登録、レビュー 1 巡目 changes の C1〜C3・R1〜R3 を反映した 2 版、値の前)。
**未実行**: addendum のレビュー ok の後に回す。この file の sha256 は addendum の script_sha256 と照合し、違えば計算の前に止まる
(器を直すときは addendum の原因・直し・script_sha256 を書き直して再レビュー = p147-rule-apnb の if_fail)。

同じ入力 = p147ap の smoke の区画 (mm2a_0・mm2a_1) の NB 自身の z (working/p096_qz.npz) と同じ区画の spectrum。
  NB の経路   = smoke の A の表 (working/p121/A.parquet、a121.feat.probe → a121.head、NB が実際に書いた物) の pop
                と、その先の C の表 (working/p128/ctab.parquet の pop0 = A の pop の欠けを 0 にした値、cell 51)
  手元の経路 = scripts/p117_feat.probe (feat_r の pop の源 = p117 の候補の表の pop → p134/hprime.a_out_df → feat_r) に同じ z を渡す
                (up1 の隠しは使わない: NB は library・pool を隠さないので key の集合も揃う。pop は PC の entry だけで決まり up1 に依らない)
比べ (名前は addendum の lines のまま):
  pre_same_z  共有の (molecule_id, key) の行で fz の差 < 1e-4 (両方欠けも一致) の割合 = 1.0 (同じ z を通した前提の確かめ、R2)
  pre_full    --max 0 かつ n_tasks = 区画の分子数 (mm2a_0 394・mm2a_1 393) (R1)
  i_wire      全分子で (a) 共有の行の pop が float32 で完全一致 (両方欠けも一致) (b) NB の A の表にだけ在る行が 0
              (c) ctab の pop0 = A の pop (A_a_inB の行、欠け → 0) が全行で差 0。adduct が同点の分子の行は除かず、数と不一致の数を記録だけ (C1)
  ii_coverage ctab の全行で、NB 側 (A の pop) と手元側 (手元の表の pop、無い行は欠け) が行ごとに float32 で一致 (両方欠けも一致) = 不一致 0。
              欠けの率・有限の分位の差も 0 (期待値 0 の重ねの確かめ。床 nb_floor.json は記述のみ、C2)
  e2e         ctab から答えを作り直して NB の list・submission と比べる (R3): (1) 8 本の重み (Dataset casmi26-p136d-c) の raw を ctab の特徴で出し、
              + w·pop0 が ctab の raw_<seed> と 8 ULP 以内 (2) s̄・r̄ を作り直して ctab の s・r と 8 ULP 以内 (3) ctab の s・r・A_a_rank・key から
              c127 の ranked_table → guard (θ) → cut で list を作り、C から作られた分子 (capped・e1_err でない) で lists.json[sub] の先頭と全分子一致
              (4) lists.json[sub] に cell 52 と同じ stereo 除去を掛けた答えが submission.csv と全分子で文字列一致
出力: data/processed/p147/nbassert/<区画>_<run>_p117_nbz.parquet (git 外)、
      experiments/evidence/p147-smoke/p147ap/nb_assert_wire_<区画>_<run>.json (<run> = full<k> か max<N>_<k>、上書きしない。判定は full1)
使い方 (rdkit 2025.03.6・lightgbm 4.7.0 = .venv_fwd = smoke の NB と同じ venv、PYTHONHASHSEED=0 を必須にする):
  PYTHONHASHSEED=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p147/ap_nbassert.py --lane mm2a_0
"""
import argparse, collections, glob, hashlib, json, os, re, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.dirname(HERE); ROOT = os.path.dirname(SC)
sys.path.insert(0, SC); sys.path.insert(0, os.path.join(ROOT, 'src'))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p147-smoke/p147ap')
RULE = os.path.join(ROOT, 'experiments/evidence/p147-rule/rule.json')
ADD_ID = 'p147-rule-apnb'
Q = [0.1, 0.25, 0.5, 0.75, 0.9]
N_MOL = {'mm2a_0': 394, 'mm2a_1': 393}           # 区画の分子数 (p145_health.json の mols、pre_full)
W_POP, THETA_ON = 0.15, 2.2916126871112814        # cell 21 の P145_W・P145_THETA (登録値、NB の health と照合する)
TEST_REL = 'kroot/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
DS_REL = 'kroot/kaggle/input/casmi26-p136d-c'


def adduct_ties(test_path):
    """scripts/p147/smoke_cause.py の adduct_ties と同じ定義 (同じ極性で最多の adduct が同点の分子)。記録だけに使う (C1)"""
    import pandas as pd
    te = pd.read_parquet(test_path, columns=['molecule_id', 'ionization_mode', 'adduct'])
    out = set()
    for m, g in te.groupby('molecule_id', sort=False):
        for _, h in g.groupby('ionization_mode'):
            v = collections.Counter(h.adduct).most_common()
            if len(v) > 1 and v[0][1] == v[1][1]:
                out.add(str(m))
    return out


def eq32(x, y):
    """float32 に揃えた一致 (両方欠けも一致) の bool 配列"""
    a, b = np.asarray(x, np.float64).astype(np.float32), np.asarray(y, np.float64).astype(np.float32)
    na, nb_ = np.isnan(a), np.isnan(b)
    return (na & nb_) | (~na & ~nb_ & (a == b))


def ulp8(x, y):
    """8 × (ULP(x) + ULP(y)) (float64、c127.gap_tol と同じ形)"""
    return 8.0 * (np.spacing(np.abs(np.asarray(x, float))) + np.spacing(np.abs(np.asarray(y, float))))


def check_script_sha():
    """この file の sha256 が addendum の script_sha256 と同じか (C3: 器の直しは addendum に足して再レビュー)"""
    sha = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
    adds = [x for x in json.load(open(RULE)).get('addenda', []) if x.get('id') == ADD_ID]
    assert len(adds) == 1, (f'rule.json に {ADD_ID} が 1 つでない', len(adds))
    reg = adds[0].get('script_sha256')
    assert reg == sha, (f'ap_nbassert.py の sha256 が addendum {ADD_ID} の script_sha256 と違う (器を直したら addendum を書き直して再レビュー)', sha, reg)
    return sha


def claim_out(lane, mx):
    """出力の名前を取る (上書きしない、C3)。full<k> / max<N>_<k>、k は 1 から。取った時点で status started を書く (落ちても回数が残る)"""
    kind = 'full' if mx == 0 else f'max{mx}_'
    pat = re.compile(rf'nb_assert_wire_{lane}_{re.escape(kind)}(\d+)\.json$')
    ks = [int(m.group(1)) for f in glob.glob(os.path.join(EV, f'nb_assert_wire_{lane}_*.json')) if (m := pat.search(os.path.basename(f)))]
    run = f'{kind}{max(ks, default=0) + 1}'
    path = os.path.join(EV, f'nb_assert_wire_{lane}_{run}.json')
    with open(path, 'x') as fh:
        json.dump(dict(prop='PROP-147', lane=lane, run=run, status='started', date=time.strftime('%Y-%m-%dT%H:%M:%S')), fh, ensure_ascii=False)
    return run, path


def e2e(wk, ds):
    """R3: ctab から答えを作り直して NB の list・submission と比べる (重みと c127 は smoke に渡した Dataset の物)"""
    import lightgbm as lgb
    import pandas as pd
    from rdkit import Chem
    h145 = json.load(open(os.path.join(wk, 'p145_health.json'))); h128 = json.load(open(os.path.join(wk, 'p128_health.json')))
    assert h145['w'] == W_POP and h145['theta'] == THETA_ON, ('NB の w・θ が登録値と違う', h145['w'], h145['theta'])
    sub = h128['sub']; theta = THETA_ON if sub == 'on' else 0.0
    assert sub in ('on', 'off') and h128['theta_on'] == THETA_ON, (sub, h128['theta_on'])
    FJ = json.load(open(os.path.join(ds, 'features.json'))); feats, seeds = list(FJ['feats']), list(FJ['seeds'])
    assert len(feats) == 155 and len(seeds) == 8, (len(feats), seeds)
    C = pd.read_parquet(os.path.join(wk, 'p128/ctab.parquet'))
    C['molecule_id'] = C.molecule_id.astype(str)
    p0 = C.pop0.values.astype(np.float64)
    # (1) 重みの raw + w·pop0 = ctab の raw_<seed>
    raw_nb = np.array([C[f'raw_{s}'].values.astype(np.float64) for s in seeds])
    raw_hat = np.array([lgb.Booster(model_file=os.path.join(ds, 'models', f'NP_full_R_s{s}.txt')).predict(C[feats], raw_score=True) for s in seeds])
    exp_raw = raw_hat + W_POP * p0[None, :]
    d_raw = np.abs(raw_nb - exp_raw)
    raw_ok = bool((d_raw <= ulp8(raw_nb, exp_raw)).all())
    # (2) s̄ = 8 本の sigmoid(raw) の平均、r̄ = raw の平均 (cell 51 と同じ式)
    s_hat = (1.0 / (1.0 + np.exp(-raw_nb))).mean(axis=0); r_hat = raw_nb.mean(axis=0)
    s_ok = bool((np.abs(s_hat - C.s.values) <= ulp8(s_hat, C.s.values)).all()); r_ok = bool((np.abs(r_hat - C.r.values) <= ulp8(r_hat, C.r.values)).all())
    # (3) ranked_table → guard → cut の list を lists.json[sub] と比べる
    sys.path.insert(0, ds)
    import c127 as G
    sys.path.remove(ds)
    assert os.path.realpath(G.__file__).startswith(os.path.realpath(ds) + os.sep), ('c127 が Dataset の外から読まれた', G.__file__)
    D = pd.DataFrame(dict(m=C.molecule_id.values, s=C.s.values, r=C.r.values, a=C.A_a_rank.values,
                          k=C.mkey.fillna('#' + C.key.astype(str)).values, e1top=(C.e1_rank == 1).values,
                          smiles=C.smiles.values, _row=np.arange(len(C))))
    Gd, _ = G.guard(G.ranked_table(D), theta)
    Gd = G.cut(Gd)
    L = {m: list(g.smiles.values) for m, g in Gd.groupby('m', sort=False)}
    NBL = json.load(open(os.path.join(wk, 'p128/lists.json')))[sub]
    cap = json.load(open(os.path.join(wk, 'p125/capped.json'))); fb = set(cap['gl']) | set(cap['ice']) | set(cap['frag'])
    err = set(json.load(open(os.path.join(wk, 'p128/e1_err.json'))))
    cm = [m for m in NBL if m not in fb and m not in err and L.get(m)]
    bad3 = [m for m in cm if NBL[m][:len(L[m])] != L[m]]
    n_c = int(h128['why'][sub]['c'])
    # (4) lists.json[sub] に cell 52 と同じ stereo 除去 → submission.csv と文字列一致
    st = re.compile(r'[@/\\]')

    def destereo(s):
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None if st.search(s) else s
        Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(m)
    S = pd.read_csv(os.path.join(wk, 'submission.csv'))
    S['molecule_id'] = S.molecule_id.astype(str)
    bad4 = []
    for mid, s in zip(S.molecule_id, S.smiles.fillna('')):
        seen, lst = set(), []
        for x in [x for x in NBL.get(mid, []) if x] or ['CCO']:   # cell 52 は空の答えを 'CCO' で埋める (fillna)
            y = destereo(x)
            if y is None or y in seen:
                continue
            seen.add(y); lst.append(y)
        if ';'.join(lst[:25]) != s:
            bad4.append(mid)
    out = dict(sub=sub, theta=theta, w=W_POP, rows=int(len(C)), seeds=seeds, lightgbm=lgb.__version__, c127=G.VERSION,
               pop0_nonzero_rows=int((p0 != 0).sum()), raw_max_abs=float(d_raw.max()), raw_ok=raw_ok,
               s_max_abs=float(np.abs(s_hat - C.s.values).max()), r_max_abs=float(np.abs(r_hat - C.r.values).max()), s_ok=s_ok, r_ok=r_ok,
               mols_lists=len(NBL), mols_c=len(cm), why_c=n_c, fb=len(fb), e1_err=len(err), list_mismatch=len(bad3), list_mismatch_ids=bad3[:20],
               sub_mols=int(len(S)), sub_set_eq=set(S.molecule_id) == set(NBL), sub_mismatch=len(bad4), sub_mismatch_ids=bad4[:20])
    out['pass_'] = bool(raw_ok and s_ok and r_ok and out['pop0_nonzero_rows'] > 0 and len(cm) == n_c and n_c > 0 and not bad3
                        and out['sub_set_eq'] and len(S) == len(NBL) and not bad4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lane', required=True, choices=['mm2a_0', 'mm2a_1'])
    ap.add_argument('--max', type=int, default=0)
    a = ap.parse_args()
    assert os.environ.get('PYTHONHASHSEED') == '0', 'PYTHONHASHSEED=0 で起動する (§2.6 (d))'
    sha = check_script_sha()
    os.makedirs(EV, exist_ok=True)
    run, out_path = claim_out(a.lane, a.max)
    import multiprocessing as mp
    import pandas as pd
    import p117_feat as F
    R = F.R
    base = os.path.join(PR, 'p147/smoke/p147ap', a.lane)
    wk = os.path.join(base, 'kroot/kaggle/working')
    zp = os.path.join(wk, 'p096_qz.npz')
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    # 区画の入力が手元の comp と同じか (分子の集合・spectrum の数)
    te_nb = pd.read_parquet(os.path.join(base, TEST_REL), columns=['molecule_id', 'precursor_mz', 'adduct'])
    te_lc = pd.read_parquet(os.path.join(PR, f'p111/judge/comp/{a.lane}/test.parquet'), columns=['molecule_id', 'precursor_mz', 'adduct'])
    assert len(te_nb) == len(te_lc) and set(te_nb.molecule_id.astype(str)) == set(te_lc.molecule_id.astype(str)), '区画の入力が手元の comp と違う'
    t0 = time.time()
    F.init(nw, False)
    tasks = [t + ({},) for t in R.lane_tasks(a.lane, a.max, zpath=zp)]
    assert tasks and all(not t[6] for t in tasks), 'MM2-A は isJ = False (隠しなし) のはず'
    parts, n_none = [], 0
    with mp.get_context('fork').Pool(nw) as P:
        for r, tab in P.imap_unordered(F.probe, tasks, chunksize=1):
            if tab is None:
                n_none += 1
                continue
            df = pd.DataFrame({k: tab[k] for k in ('key', 'pop', 'fz')}); df.insert(0, 'molecule_id', r['molecule_id']); parts.append(df)
    L = pd.concat(parts, ignore_index=True)
    assert len(L) and L['pop'].notna().any(), '手元の経路の pop が空か全欠け'
    L['molecule_id'] = L.molecule_id.astype(str)
    od = os.path.join(PR, 'p147/nbassert'); os.makedirs(od, exist_ok=True)
    L.to_parquet(os.path.join(od, f'{a.lane}_{run}_p117_nbz.parquet'), index=False)
    A = pd.read_parquet(os.path.join(wk, 'p121/A.parquet'), columns=['molecule_id', 'key', 'A_a_inB', 'pop', 'fz'])
    A['molecule_id'] = A.molecule_id.astype(str)
    if a.max:
        A = A[A.molecule_id.isin(set(L.molecule_id))]
    # i_wire: 全分子で読む (C1)。同点の分子は記録だけ
    M = A.merge(L, on=['molecule_id', 'key'], how='left', suffixes=('_nb', '_l'), indicator=True, validate='one_to_one')
    sh = M[M._merge == 'both']
    eq = eq32(sh.pop_nb.values, sh.pop_l.values)
    pa, pb = sh.pop_nb.values.astype(np.float32), sh.pop_l.values.astype(np.float32)
    na, nb_ = np.isnan(pa), np.isnan(pb)
    fa, fb_ = sh.fz_nb.values.astype(np.float64), sh.fz_l.values.astype(np.float64)
    fz_ok = (np.isnan(fa) & np.isnan(fb_)) | (np.abs(fa - fb_) < 1e-4)
    fz_eq = float(fz_ok.mean()) if len(sh) else None
    ties = adduct_ties(os.path.join(base, TEST_REL))
    tie_m = M.molecule_id.isin(ties).values
    tie_sh = tie_m[(M._merge == 'both').values]
    tie_bad = int((tie_sh & ~eq).sum()) + int((tie_m & (M._merge == 'left_only').values).sum())
    # i_wire (c): ctab の pop0 = A の pop (A_a_inB の行、欠け → 0)
    Ab = A[A.A_a_inB.astype(bool)][['molecule_id', 'key', 'pop']]
    C = pd.read_parquet(os.path.join(wk, 'p128/ctab.parquet'), columns=['molecule_id', 'key', 'pop0', 'e1_rank'])
    C['molecule_id'] = C.molecule_id.astype(str)
    if a.max:
        C = C[C.molecule_id.isin(set(L.molecule_id))]
    C = C.merge(Ab, on=['molecule_id', 'key'], how='left', validate='many_to_one')
    c_err = float(np.max(np.abs(C.pop0.values.astype(np.float64) - np.nan_to_num(C['pop'].values.astype(np.float64), nan=0.0)))) if len(C) else None
    c_notA = int(C['pop'].isna().sum())   # 記録: ctab の行で A の pop が欠け (A に無い行を含む)
    # ii_coverage: ctab の全行で NB 側 (A の pop) と手元側 (手元の表の pop、無い行は欠け) を行ごとに (C2)
    C = C.merge(L[['molecule_id', 'key', 'pop']].rename(columns={'pop': 'pop_l'}), on=['molecule_id', 'key'], how='left', validate='many_to_one')
    win = C.e1_rank.notna().values
    row_eq = eq32(C['pop'].values, C['pop_l'].values)

    def _st(v):
        v = v.astype(np.float32).astype(np.float64); fin = np.isfinite(v)
        assert fin.any() and (fin & win).any(), '(ii) の pop が全欠け'
        return dict(na_all=float((~fin).mean()), na_win=float((~fin[win]).mean()),
                    q=[float(x) for x in np.quantile(v[fin], Q)], q_win=[float(x) for x in np.quantile(v[fin & win], Q)])
    sn, sl = _st(C['pop'].values), _st(C['pop_l'].values)
    fl = json.load(open(os.path.join(EV, 'nb_floor.json')))['lanes'][a.lane]
    cov = dict(rows=int(len(C)), rows_win=int(win.sum()), row_mismatch=int((~row_eq).sum()), row_mismatch_win=int((~row_eq[win]).sum()),
               nb=sn, local=sl, d_na_all_pt=100 * abs(sl['na_all'] - sn['na_all']), d_na_win_pt=100 * abs(sl['na_win'] - sn['na_win']),
               d_q=[abs(x - y) for x, y in zip(sl['q'], sn['q'])], d_q_win=[abs(x - y) for x, y in zip(sl['q_win'], sn['q_win'])],
               floor_description_only={k: fl[k] for k in ('floor_na_all_pt', 'floor_na_win_pt', 'floor_q', 'floor_q_win')})
    cov['pass_'] = bool(cov['row_mismatch'] == 0 and cov['d_na_all_pt'] == 0 and cov['d_na_win_pt'] == 0
                        and all(x == 0 for x in cov['d_q']) and all(x == 0 for x in cov['d_q_win']))
    out = dict(prop='PROP-147', kernel='p147ap', lane=a.lane, run=run, status='done', rule=ADD_ID, script_sha256=sha,
               what='§2.6 (d): 同じ z を NB の経路と手元の経路に通した pop の配線 (i)・重ね (ii)・答えの作り直し (e2e)',
               hashseed=os.environ.get('PYTHONHASHSEED'), z=zp, max=a.max, n_tasks=len(tasks), n_mol_expected=N_MOL[a.lane], n_none=n_none,
               secs=round(time.time() - t0, 1),
               rows_nb=int(len(A)), rows_local=int(len(L)), nb_only_rows=int((M._merge == 'left_only').sum()),
               local_only_rows=int(len(L) - len(sh)), shared_rows=int(len(sh)),
               pop_exact=float(eq.mean()) if len(sh) else None,
               pop_mismatch=dict(nb_na_l_val=int((na & ~nb_).sum()), nb_val_l_na=int((~na & nb_).sum()), both_val_differ=int((~na & ~nb_ & ~eq).sum())),
               fz_eq_1e4=fz_eq, ctab_rows=int(len(C)), ctab_pop0_max_abs=c_err, ctab_rows_pop_na=c_notA,
               tie_mols=sorted(ties), tie_rows=int(tie_m.sum()), tie_rows_mismatch=tie_bad, coverage=cov)
    out['pass_pre'] = bool(a.max == 0 and len(tasks) == N_MOL[a.lane] and fz_eq == 1.0)
    out['pass_wire'] = bool(out['shared_rows'] > 0 and out['pop_exact'] == 1.0 and out['nb_only_rows'] == 0 and c_err is not None and c_err == 0.0)
    out['e2e'] = e2e(wk, os.path.join(base, DS_REL))
    out['pass_'] = bool(out['pass_pre'] and out['pass_wire'] and cov['pass_'] and out['e2e']['pass_'])
    json.dump(out, open(out_path, 'w'), indent=1, ensure_ascii=False)
    print('[p147 ap nb_assert]', json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
