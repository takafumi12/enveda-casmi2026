"""PROP-111 段 2 (CPU、.venv): B 行・S1b・identity (b)(c)・床。
--stage rows : mm2b_k{0,1} の capture (p111_feats.pkl) から B 行 = 窓の全候補 × ranker の 141 列 + 正解の印 (casmi.metric の key = truth.key)。
               窓に正解の無い問いは学習から外す (今の行と同じ)。健全性: 全ゼロの列は el の 5 列だけ・draw 0 の正解ありの問い ≥ 1,000
               → data/processed/p111/rows/mm2b_k{0,1}.pkl (git 外)、evidence p111-g1/rows.json
--stage s1b  : U = mean over B の draw 0 [(1 − RR60_δ′) × 1(窓の fz の 1 位の metric key = 正解)]、塊単位 bootstrap。p111-rule: CI の上端 < +0.010 で止める
               記述: fz の 1 位の正解率 (B と今の行の c1・c2・c3)、U の層 (cos は B に無いので elem)。→ p111-g1/s1b.json
--stage idt_b: 今の行を seed 0-3 で学び直した ranker の点が aa48ddfb と同じか (A の capture の全候補、< 1e-9)
--stage floor: 今の行を seed 4-7・8-11・12-15・16-19・20-23 で学び直し、A の e1 (order_list、pool_v1 の知名度) の RR@60 の対 seed 0-3 の paired 差
               → 床 = 5 組の平均差の RMS、分子ごとの差の SD (L1 の検出力・SE_E の材料)。→ p111-g1/floor.json・data/processed/p111/floor_per_molecule.parquet
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p111_train.py --stage rows|s1b|idt_b|floor
"""
import argparse, json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p111_score as SC  # noqa: E402

MAIN = SC.MAIN; P111 = SC.P111; EV = SC.EV
ROWS = os.path.join(P111, 'rows')
EL5 = ['el_c', 'el_n', 'el_o', 'el_sum', 'el_rank']
XS8 = {'xs_max', 'xs_mean', 'xs_merged', 'xs_gap', 'xs_rank', 'xs_z', 'xs_top', 'xs_grp_gap'}
NTH = int(os.environ.get('CASMI_MAX_WORKERS', '16'))


def _ev(name, d):
    json.dump(d, open(os.path.join(EV, name), 'w'), indent=1, ensure_ascii=False, default=float)


def rk_meta():
    r = pickle.load(open(SC.RK, 'rb'))
    return list(r['features']), dict(r['params'], num_threads=NTH), int(r['rounds'])


def cur_rows(feats):
    """今の行 (δ′ の ranker p2nodv_s11 の学習行 = P2 s11 の行、141 列)。X, y, g (group 番号), keys [(mid, class)]"""
    import p103_s2_p2rk as P2K
    import p100_train as PT
    Q = pd.read_parquet(P2K.QV1); Q = Q[Q['drop'] == ''].reset_index(drop=True)
    Y, _ = pickle.load(open(os.path.join(P2K.P2, 'labels_own.pkl'), 'rb'))
    rec, met = P2K.F._rows(os.path.join(P2K.rows_dir('p2s11'), 'rows/rows'))
    cols = P2K.F._cols_own(met[0]['cols'])
    X, y, g, k = PT.matrix(rec, Y, cols, feats, set(Q.molecule_id), ('c1', 'c2', 'c3'), 'd')
    assert len(k) == 6694, len(k)
    return X, y, g, k


def gsizes(g):
    return np.diff(np.r_[np.flatnonzero(np.r_[True, g[1:] != g[:-1]]), len(g)])


def fit(X, y, gs, feats, params, rounds, seeds, w=None):
    import lightgbm as lgb
    bs = []
    for s in seeds:
        p = dict(params, seed=s, bagging_seed=s, feature_fraction_seed=s)
        ds = lgb.Dataset(X, label=y, group=gs, weight=w, feature_name=feats, free_raw_data=False)
        bs.append(lgb.train(p, ds, num_boost_round=rounds))
    return feats, bs


def stage_rows():
    mk = SC.mk_factory()
    feats, _, _ = rk_meta()
    os.makedirs(ROWS, exist_ok=True)
    out = {}
    for dr in (0, 1):
        d = SC.feats111(f'mm2b_k{dr}')
        truth = pd.read_parquet(os.path.join(P111, f'panels/mm2b_k{dr}/truth.parquet'))
        tk = dict(zip(truth.molecule_id.astype(str), truth.key))
        pos = {c: i for i, c in enumerate(d['cols'])}
        fi = [pos[f] for f in feats]
        rec, n_nohit, n_nocap = {}, 0, 0
        for m, t in tk.items():
            if m not in d['mol']:
                n_nocap += 1; continue
            r = d['mol'][m]
            y = np.array([mk(s) == t for s in r['smiles']], np.float32)
            rr60 = SC.rr(d['BASE'][m]['smis'], t, mk, 60)
            fz = r['M'][:, pos['fz']]
            top = int(np.argmax(fz))
            info = dict(rr60=rr60, fz_top1_ok=bool(y[top] > 0), n_cand=len(y), hit=bool(y.any()))
            if not y.any():
                n_nohit += 1
                rec[m] = dict(info, M=None, y=None); continue
            rec[m] = dict(info, M=np.ascontiguousarray(r['M'][:, fi], np.float32), y=y)
        Ms = np.concatenate([v['M'] for v in rec.values() if v['M'] is not None])
        zero = [f for j, f in enumerate(feats) if not np.any(Ms[:, j])]
        assert set(zero) <= set(EL5) | XS8, ('[p111] 全ゼロの列', zero)   # xs_ の 8 列は今の行・δ′ の A の capture でも全ゼロ (構造上 0、2026-10-29 確認)
        assert np.isfinite(Ms).all()
        nq = sum(v['hit'] for v in rec.values())
        out[f'k{dr}'] = dict(n_mol=len(tk), n_capture=len(d['mol']), n_nocap=n_nocap, n_hit=nq, n_nohit=n_nohit, n_rows=int(len(Ms)),
                             zero_cols=zero, n_err=d['n_err'])
        pickle.dump(dict(feats=feats, rec=rec), open(os.path.join(ROWS, f'mm2b_k{dr}.pkl'), 'wb'), protocol=4)
    assert out['k0']['n_hit'] >= 1000, out['k0']
    _ev('rows.json', out)
    print('[p111 rows]', json.dumps(out, ensure_ascii=False), flush=True)


def stage_s1b():
    feats, _, _ = rk_meta()
    rec = pickle.load(open(os.path.join(ROWS, 'mm2b_k0.pkl'), 'rb'))['rec']
    lay = pd.read_parquet(os.path.join(P111, 'mm2b_layers.parquet'))
    df = pd.DataFrame([dict(molecule_id=m, **{k: v for k, v in r.items() if k not in ('M', 'y')}) for m, r in rec.items()])
    df['bidx'] = df.molecule_id.str.split('_').str[1].astype(int)
    df = df.merge(lay, on='bidx', how='left'); assert df.cluster.notna().all()
    df['u'] = (1 - df.rr60) * df.fz_top1_ok
    U = float(df.u.mean()); ci = SC.boot(df.u.values, df.cluster.values)
    # 今の行の fz の 1 位の正解率 (c1・c2・c3)
    X, y, g, k = cur_rows(feats)
    j = feats.index('fz'); st = np.r_[0, np.cumsum(gsizes(g))]
    cur = {}
    for c in ('c1', 'c2', 'c3'):
        ok = [y[st[i] + int(np.argmax(X[st[i]:st[i + 1], j]))] > 0 for i, kk in enumerate(k) if kk[1] == c]
        cur[c] = dict(n=len(ok), fz_top1_ok=round(float(np.mean(ok)), 4))
    lays = {e: dict(n=int((df.elem == e).sum()), U=round(float(df.u[df.elem == e].mean()), 4)) for e in ('CHNO',)}
    res = dict(U=round(U, 4), U_ci_cluster=ci, line=0.010, stop=bool(ci[1] < 0.010), n=len(df), n_hit=int(df.hit.sum()),
               rr60_dprime_B=round(float(df.rr60.mean()), 4), top1_dprime_B=round(float((df.rr60 == 1).mean()), 4),
               fz_top1_ok_B=round(float(df.fz_top1_ok.mean()), 4), fz_top1_ok_B_hit=round(float(df.fz_top1_ok[df.hit].mean()), 4),
               fz_top1_ok_cur=cur, layers=lays, rule='p111-rule S1b: U の塊単位 95% CI の上端 < +0.010 → 止める')
    _ev('s1b.json', res)
    print('[p111 s1b]', json.dumps(res, ensure_ascii=False), flush=True)


def a_scores(rk, d):
    return {m: SC.predict(r['M'], d['cols'], rk) for m, r in d['mol'].items()}


def stage_idt_b():
    feats, params, rounds = rk_meta()
    X, y, g, k = cur_rows(feats)
    t0 = time.time()
    rk_new = fit(X, y, gsizes(g), feats, params, rounds, (0, 1, 2, 3))
    secs = time.time() - t0
    base = SC.ranker()
    d = SC.feats111('mm2a')
    mx = max(float(np.abs(SC.predict(r['M'], d['cols'], rk_new) - SC.predict(r['M'], d['cols'], base)).max()) for r in d['mol'].values())
    res = dict(n_rows=int(len(y)), n_groups=len(k), retrain_secs=round(secs), maxdiff_A=mx, pass_=mx < 1e-9)
    _ev('identity_b.json', res)
    print('[p111 idt_b]', json.dumps(res), flush=True)
    assert res['pass_'], res


def stage_floor():
    mk = SC.mk_factory(); pop = SC.pop_v1()
    feats, params, rounds = rk_meta()
    X, y, g, k = cur_rows(feats)
    gs = gsizes(g)
    d = SC.feats111('mm2a')
    truth = pd.read_parquet(os.path.join(SC.P110, 'panels/mm2a/truth.parquet'))
    tk = dict(zip(truth.molecule_id.astype(str), truth.key))
    lay = pd.read_parquet(os.path.join(SC.P110, 'mm2a_layers.parquet')).set_index('molecule_id')

    def rr_all(rk):
        out = {}
        for m, t in tk.items():
            r = d['mol'].get(m)
            if r is None:
                out[m] = 0.0; continue
            idx, _, _ = SC.order_list(SC.predict(r['M'], d['cols'], rk), r, pop)
            out[m] = SC.rr([r['smiles'][i] for i in idx], t, mk, 60)
        return pd.Series(out)
    base = rr_all(SC.ranker())
    per = pd.DataFrame(dict(base=base))
    sets = [(4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15), (16, 17, 18, 19), (20, 21, 22, 23)]
    res = dict(sets={})
    for s in sets:
        t0 = time.time()
        r = rr_all(fit(X, y, gs, feats, params, rounds, s))
        dd = r - base; per[f's{s[0]}'] = r
        cl = lay.loc[dd.index, 'cluster'].values
        res['sets'][f'{s[0]}-{s[-1]}'] = dict(mean=round(float(dd.mean()), 4), sd=round(float(dd.std(ddof=1)), 4), ci_cluster=SC.boot(dd.values, cl),
                                              frac_moved=round(float((dd.abs() > 1e-12).mean()), 3), secs=round(time.time() - t0))
        print('[p111 floor]', s, res['sets'][f'{s[0]}-{s[-1]}'], flush=True)
    means = np.array([v['mean'] for v in res['sets'].values()])
    res.update(floor_rms=round(float(np.sqrt((means ** 2).mean())), 4), sd_per_mol_mean=round(float(np.mean([v['sd'] for v in res['sets'].values()])), 4),
               base_rr60=round(float(base.mean()), 4), note='A の点の平均は記録するが判定に使わない (行は A と無関係)')
    per.to_parquet(os.path.join(P111, 'floor_per_molecule.parquet'))
    _ev('floor.json', res)
    print('[p111 floor]', json.dumps({k: v for k, v in res.items() if k != 'sets'}), flush=True)


def stage_idt_c():
    """2d (c) 列の一致 (R1): jnp_c1 (250、comp は p093 の jnp_c1) を NB の経路 (p111 の capture、Q・D = 全 train) と p100_rows の経路
    (P2 s11 の eval/jnp_c1、Q・D = 測る版) の両方で作り、pool の候補 (pid ≥ 0) を pid で突き合わせて 141 列ごとの一致率を見る。
    重みが違うので FP 系の列はずれてよい。FP に依らない列 (library・frag・式・質量・analog・fragnet) のずれは経路のずれ"""
    import p103_s2_p2rk as P2K
    feats, _, _ = rk_meta()
    d = SC.feats111('jnp_c1')
    E, ecols = P2K.F._eval(os.path.join(P2K.rows_dir('p2s11'), 'eval/jnp_c1'))
    ep = {c: i for i, c in enumerate(P2K.F._cols_own(ecols))}; npos = {c: i for i, c in enumerate(d['cols'])}
    A_, B_, nm, nmol, setdiff = [], [], 0, 0, []
    for m, r in d['mol'].items():
        if m not in E:
            continue
        e = E[m]; nmol += 1
        pe = {int(p): i for i, p in enumerate(e['pid']) if p >= 0}
        pn = {int(p): i for i, p in enumerate(r['pid']) if p >= 0}
        common = sorted(set(pe) & set(pn)); nm += len(common)
        setdiff.append(len(set(pe) ^ set(pn)) / max(1, len(set(pe) | set(pn))))
        A_.append(r['M'][[pn[p] for p in common]][:, [npos[f] for f in feats]])
        B_.append(np.asarray(e['M'])[[pe[p] for p in common]][:, [ep[f] for f in feats]])
    A_, B_ = np.concatenate(A_), np.concatenate(B_)
    eq = np.isclose(A_, B_, rtol=1e-4, atol=1e-5).mean(0)
    fpish = lambda f: any(t in f for t in ('fz', 'fp_', 'model_views', 'xs_', 'agree_', 'gen_', 'el_', 'fr_x'))
    res = dict(n_mol=nmol, n_cand=int(nm), pool_set_diff_mean=round(float(np.mean(setdiff)), 4),
               nonfp_cols_mismatch={f: round(float(eq[j]), 4) for j, f in enumerate(feats) if not fpish(f) and eq[j] < 0.999},
               fp_cols_match={f: round(float(eq[j]), 4) for j, f in enumerate(feats) if fpish(f)},
               n_nonfp=sum(not fpish(f) for f in feats))
    res['pass_nonfp'] = len(res['nonfp_cols_mismatch']) == 0
    _ev('identity_c.json', res)
    print('[p111 idt_c]', json.dumps({k: v for k, v in res.items() if k != 'fp_cols_match'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True)
    a = ap.parse_args()
    dict(rows=stage_rows, s1b=stage_s1b, idt_b=stage_idt_b, floor=stage_floor, idt_c=stage_idt_c)[a.stage]()
