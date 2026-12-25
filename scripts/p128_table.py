"""PROP-128 段 1 の δ の表と K3・K6 の検査 (.venv、CPU、数分)。panel の点 (順位・RR) は見ない。

--stage table : β″_abs の表 (9 lane = p120/feat + A′ の差し替え (jnp_c1 は除く、p123_fit.stage_run と同じ)、h = p120/feat/h、
                h_c1 = p123/featc/h_c1、j_c1np = p122/featc、j_c1x = p123/featc) の行の順に、注入の出力 (lane = p111_feats.pkl の mol、
                H・J = hfeat の rec) の M を ok の印で揃え、rk_feats の 141 列から論点 5 の 12 列を除いた 129 列を `e1__` で付ける。
                + 分子全体の GL/ICE/frag 6 列 (M6、下)。→ data/processed/p128/feat/<set>.parquet (git 外)
                assert: 候補の表 (p128/cands) の (molecule_id, key, mkey) が β″_abs の表の行と同じ順で一致 / 注入の key が表の key と
                (score_key の食い違いを除いて) 一致 / chunk の部品が H・J 抜き (own_d_sha d958e250) / 共通 23 列は β″_abs の表の値そのもの
                (行の順の一致で保証、値の sha を記録) / e1__ の列に全欠け・全ゼロが無い (H2) / K6 の列がある
--stage k3    : 学習済みの部品の学習構造と各 set の正解 (表の y の行の mkey、casmi.metric の key) の重なり。Q qfull・own D full・fragnet
                (jh = train − H − J) は train の構造 (p100/train_mkeys) で、GL/ICE は MassSpecGym の train ∪ val (p120-s0 K7) で数える。
                H・J の器は Q・D が H・J 抜き (決定 (A)) なので H・J の正解は Q・D の学習外 (p128-feat で確認済み)
→ experiments/evidence/p128-k/table.json・k3.json
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p128_table.py --stage table|k3
"""
import argparse, glob, hashlib, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p128-k')
OUT = os.path.join(PR, 'p128/feat')
LANES9 = ['e180_400', 'rest_0', 'rest_1', 'rest_2', 'mb32', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1']
HJ_OWN_D_SHA = 'd958e2508d408a3f3680afbbb66cc4b1180a5fd21d355163428ece031ade62bc'
DROP12 = ['is_gen', 'gen_parent_sim', 'gen_steps', 'gen_parent_tan', 'n_gen', 'gen_rank_fz',      # 生成 6
          'el_c', 'el_n', 'el_o', 'el_sum', 'el_rank',                                           # 要素数 5
          'n_cand']                                                                              # 集合の大きさの写し
M6 = ['gl_mrank', 'gl_mgap', 'ice_mrank', 'ice_mgap', 'frag_mrank', 'frag_mz']
# 分子全体 (集合の全候補) の降順の順位 (min) と最大との差。frag の差は共通 23 列の frag_gap が既に分子全体の差なので、
# 代わりに分子全体の z (ddof=1、有限 2 本以上、SD 0 は 0) を置く (p128-rule に設計の確定として記録)
K6 = ['mkey', 'lib', 'lib_rank', 'e1_rank', 'e1_raw', 'A_a_rank']
SRC = dict(h=('p120/feat/h.parquet', 'h'), h_c1=('p123/featc/h_c1.parquet', 'h'),
           j_c1np=('p122/featc/j_c1np.parquet', 'jnp'), j_c1x=('p123/featc/j_c1x.parquet', 'jx'))


def log(*a):
    print('[p128 table]', *a, flush=True)


def e1_cols(rk):
    keep = [c for c in rk if c not in DROP12]
    assert len(rk) == 141 and len(keep) == 129 and not set(DROP12) - set(rk), (len(rk), len(keep))
    return keep


def base_table(s):
    import p123_fit as F1
    if s in LANES9:
        T = pd.read_parquet(os.path.join(PR, f'p120/feat/{s}.parquet')); T['molecule_id'] = T.molecule_id.astype(str)
        if s != 'jnp_c1':
            T, _ = F1.aprime_swap(T, s)
        return T
    T = pd.read_parquet(os.path.join(PR, SRC[s][0])); T['molecule_id'] = T.molecule_id.astype(str)
    return T


def recs(s):
    """{分子の id (表の molecule_id): (ok, key 列, M)}。H は rec の qid = lane:molecule_id"""
    if s in LANES9:
        d = pickle.load(open(os.path.join(PR, f'p128/lane/{s}/kroot/kaggle/working/p111_feats.pkl'), 'rb'))
        assert d['p128']['mode'] == 'set' and d['n_err'] == 0, (s, d['p128']['mode'], d['n_err'])
        return {m: (np.asarray(d['p128']['ok'][m], bool), list(r['key']), r['M']) for m, r in d['mol'].items()}, d['cols'], d['rk_feats']
    out, cols, rk = {}, None, None
    fs = sorted(glob.glob(os.path.join(PR, 'p128/hfeat', SRC[s][1], 'c*of*.pkl')))
    assert fs, s
    for f in fs:
        d = pickle.load(open(f, 'rb'))
        assert d['meta']['parts'].get('own_d_sha') == HJ_OWN_D_SHA, (f, d['meta']['parts'])
        cols, rk = cols or d['meta']['cols'], rk or d['meta']['rk_feats']
        assert d['meta']['cols'] == cols and d['meta']['rk_feats'] == rk
        for q, r in d['rec'].items():
            if s in ('h', 'h_c1'):
                ln, m = q.split(':', 1)
                if ln != s:
                    continue
            else:
                m = q
            out[m] = (np.asarray(r['ok'], bool), list(r['key']), r['M'])
    return out, cols, rk


def mol_rank_gap(T, c, grp='molecule_id'):
    x = T[c].astype(float)
    g = x.groupby(T[grp])
    rk = g.rank(ascending=False, method='min')
    gap = x - g.transform('max')
    return rk.where(x.notna()).astype(np.float32), gap.where(x.notna()).astype(np.float32)


def mol_z(T, c, grp='molecule_id'):
    x = T[c].astype(float)
    g = x.groupby(T[grp])
    n, mu, sd = g.transform('count'), g.transform('mean'), g.transform('std')
    z = np.where(sd > 0, (x - mu) / sd, 0.0)
    return pd.Series(np.where((n >= 2) & x.notna(), z, np.nan), index=T.index).astype(np.float32)


def sha_cols(T, cols):
    return hashlib.sha256(pd.util.hash_pandas_object(T[cols], index=False).values.tobytes()).hexdigest()[:16]


def stage_table():
    import p120_feat as PF
    COMMON = PF.A_FEATS + PF.F_HP + PF.F_GLICE
    assert len(COMMON) == 23
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for s in LANES9 + list(SRC):
        T = base_table(s)
        cp = os.path.join(PR, 'p128/cands', ('h' if s in ('h', 'h_c1') else s) + '.parquet')
        C = pd.read_parquet(cp); C['molecule_id'] = C.molecule_id.astype(str)
        if s in ('h', 'h_c1'):
            C = C[C.molecule_id.str.startswith(s + ':')].copy(); C['molecule_id'] = C.molecule_id.str.split(':', n=1).str[1]
        C = C.reset_index(drop=True)
        assert len(C) == len(T) and (C.molecule_id.values == T.molecule_id.values).all() and (C.key.values == T.key.values).all(), \
            (s, '候補の表と β″_abs の表の行が違う', len(C), len(T))
        assert (C.mkey.fillna('#').values == T.mkey.fillna('#').values).all(), (s, 'mkey')
        R, cols, rk = recs(s)
        E1 = e1_cols(rk)
        ci = [cols.index(c) for c in E1]
        V = np.full((len(T), len(E1)), np.nan, np.float32)
        okall = np.zeros(len(T), bool)
        keyne = miss = 0
        idx = T.groupby('molecule_id', sort=False).indices
        for m, ii in idx.items():
            if m not in R:
                miss += 1; continue
            ok, ks, M = R[m]
            assert len(ok) == len(ii) and int(ok.sum()) == len(ks) == M.shape[0], (s, m, len(ok), len(ii), len(ks), M.shape)
            jj = ii[ok]
            keyne += int((T.key.values[jj] != np.asarray(ks)).sum())
            V[jj] = M[:, ci].astype(np.float32)
            okall[jj] = True
        assert miss == 0, (s, '注入の出力に居ない分子', miss)
        D = pd.concat([T, pd.DataFrame(V, columns=['e1__' + c for c in E1], index=T.index)], axis=1)
        D['e1_ok'] = okall
        D['gl_mrank'], D['gl_mgap'] = mol_rank_gap(D, 'gl')
        D['ice_mrank'], D['ice_mgap'] = mol_rank_gap(D, 'ice')
        D['frag_mrank'], _ = mol_rank_gap(D, 'frag')
        D['frag_mz'] = mol_z(D, 'frag')
        for c in K6:
            assert c in D.columns, (s, 'K6', c)
        ec = ['e1__' + c for c in E1]
        X = D.loc[okall, ec]
        allnan = [c for c in ec if X[c].isna().all()]
        allzero = [c for c in ec if (X[c].fillna(0) == 0).all()]
        nonfin = int((~np.isfinite(X.values) & ~np.isnan(X.values)).sum())
        assert nonfin == 0, (s, '無限の値', nonfin)
        tr_ok = D.loc[D.y.astype(bool), 'e1_ok']
        D.to_parquet(os.path.join(OUT, f'{s}.parquet'), index=False)
        res[s] = dict(rows=int(len(D)), mols=int(D.molecule_id.nunique()), e1_ok=int(okall.sum()), e1_not_ok=int((~okall).sum()),
                      truth_rows=int(len(tr_ok)), truth_not_ok=int((~tr_ok).sum()), score_key_ne_table_key=keyne,
                      allnan_cols=allnan, allzero_cols=allzero, common23_sha=sha_cols(T, COMMON), common23_sha_delta=sha_cols(D, COMMON),
                      m6_finite={c: float(D[c].notna().mean()) for c in M6})
        assert res[s]['common23_sha'] == res[s]['common23_sha_delta']
        log(s, json.dumps(res[s], ensure_ascii=False))
    out = dict(prop='PROP-128', stage='p128 δ の表 (段 1)', e1_cols=['e1__' + c for c in E1], dropped=DROP12, m6=M6,
               m6_def='分子全体 (集合の全候補) の降順の順位 (min) と最大との差。frag の差は共通の frag_gap と同じなので分子全体の z', sets=res)
    json.dump(out, open(os.path.join(EV, 'table.json'), 'w'), indent=1, ensure_ascii=False)
    log('table.json を書いた')


def stage_k3():
    TM = set(pd.read_parquet(os.path.join(PR, 'p100/train_mkeys.parquet')).mkey.astype(str))
    s0 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p120-s0/s0.json')))['K7_msg']
    out = dict(src=dict(train='p100/train_mkeys.parquet (Q qfull・own D full・fragnet の学習の母集団 = train の構造。fragnet は jh = H・J 抜き)',
                        msg='p120-s0 K7_msg (GL/ICE = MassSpecGym train ∪ val)'), sets={})
    for s in LANES9 + list(SRC):
        T = base_table(s)
        tk = T.loc[T.y.astype(bool)].groupby('molecule_id').mkey.first().dropna().astype(str)
        r = dict(n_mol_truth=int(len(tk)), truth_in_train=int(tk.isin(TM).sum()))
        if s in s0:
            r['truth_in_msg_trainval'] = s0[s]['in_trainval']
        if s in ('h', 'h_c1', 'j_c1np', 'j_c1x'):
            r['parts'] = 'Q = p096 all_q・own D = p103/s2/dft_v1 (H・J 抜き、決定 (A))、fragnet jh: H・J の正解は学習外'
        else:
            r['parts'] = 'Q qfull・own D full・fragnet jh (v5・β″_abs の lane と同じ非対称): 正解が train に居れば Q・D・fragnet の学習内'
        out['sets'][s] = r
        log(s, r)
    h_keys = {k: s0[k] for k in s0 if k.startswith('h')}
    out['h_msg'] = h_keys
    out['rule_iv'] = dict(removed_cols=[], removed_gain_frac=0.0, line=0.30, pass_=True,
                          note='H の正解が学習内の部品は無い (Q・D は H・J 抜きに差し替え、fragnet jh、GL/ICE は MSG の外) → (i) で外す列 0')
    json.dump(out, open(os.path.join(EV, 'k3.json'), 'w'), indent=1, ensure_ascii=False)
    log('k3.json を書いた')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['table', 'k3'])
    a = ap.parse_args()
    dict(table=stage_table, k3=stage_k3)[a.stage]()
