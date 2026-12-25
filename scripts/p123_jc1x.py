"""PROP-123 段 0b (J-c1x の chain の CPU の段、.venv): J-alt の C1 版 (p117_feat --lanes j_c1x → p123/feat/j_c1x) の
A_a・e1 の窓の行の前処理・e1_J− の採点・G0c の np 型の条件を作る。
  --stage aout : 判定の lane と同じ**本番の H′** (p118_score の T 組 = 全 H の頭、binary・4 seed・木の数 n_a = 48・54・48・53、
                 p122_aout と同じく valid 無しで同じ本数を学ぶ) で j_c1x を採点 → p123/a_out/j_c1x.parquet (p118/a_out/j_c1 と同じ列)。
                 identity: 同じ頭で p117/feat/j_c1 を採点し p118/preds/j_c1 の a と A_a_inB を再現 (|差| < 1e-6・inB 不一致 0)
  --stage prep : p122_jc1_prep の型で j_c1x の queries (panel = j_alt)・jmask (J の行・train だけの J の pool の行)・readd (draws の keep) →
                 p123/jc1x_e1/ (p100_rows --jc1 の入力)
  --stage e1   : e1_J− の保存 model は p122 に無い (e1j.pkl は点だけ) → p122_e1j と同じ手順・同じ seed・同じ thread 数で学び直し、
                 p122 の J-c1np の行を採点して保存の点を再現するか (identity、|差| の最大 < 1e-6) を確かめてから j_c1x の行を採点。
                 model は p123/e1jx/models/ に保存 (後の段で使い回す)。→ p123/e1jx/e1j.pkl ({('j_c1x', mid): p122_e1j と同じ形})
  --stage np   : G0c の np 型の条件 = A の集合 (A_a_inB) に正解が居て e1 の点がある問いで、正解の e1_raw < 1 の割合 (≥ 0.3)。
                 src = featc (p123/featc/j_c1x、p122_an2 の t_e1 と同じ読み) が在ればそれ、無ければ a_out × e1j.pkl から。J-c1np (p122/featc) を
                 同じ関数で並べる (起案の 0.67 の再現)。→ experiments/evidence/p123-s0/jc1x_np.json
出力: data/processed/p123/{a_out,jc1x_e1,e1jx}/ (git 外)、experiments/evidence/p123-s0/jc1x_{aout,prep,e1,np}.json
  --stage hcheck: featc の H2 (欠けの作り)・H3 (全ゼロ・全欠けの列なし)・H5 (GL/ICE の欠け ≤ 1%) → jc1x_featc.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p123_jc1x.py --stage aout|prep|e1|np|hcheck
"""
import argparse, json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p123-s0')
FEATX = os.path.join(PR, 'p123/feat')
AOUT = os.path.join(PR, 'p123/a_out/j_c1x.parquet')
PREP = os.path.join(PR, 'p123/jc1x_e1')
E1X = os.path.join(PR, 'p123/e1jx')
ROWSX = os.path.join(E1X, 'rows_fn_s11/jh_own3d_fix/rows/rows')
J_PANELS = ('J-e180', 'J-alt', 'J-np', 'J-c1')
T0 = time.time()


def log(*a):
    print(f'[p123 jc1x {time.time()-T0:.0f}s]', *a, flush=True)


def jdump(o, name):
    os.makedirs(EV, exist_ok=True)
    json.dump(o, open(os.path.join(EV, name), 'w'), indent=1, ensure_ascii=False, default=float)


def q(v, ps=(10, 25, 50, 75, 90)):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [round(float(x), 4) for x in np.percentile(v, ps)] if len(v) else None


def feat_mids():
    mids = [str(json.loads(ln)['molecule_id']) for ln in open(os.path.join(FEATX, 'j_c1x.jsonl'))]
    assert len(mids) >= 450, ('j_c1x の特徴の分子が少ない', len(mids))
    return mids


# ---------------------------------------------------------------- aout
def ranks(a, br):
    rk = np.empty(len(a), np.int32)
    for s0, e0 in zip(br[:-1], br[1:]):
        o = np.argsort(-a[s0:e0], kind='stable'); rr = np.empty(e0 - s0, np.int32); rr[o] = np.arange(1, e0 - s0 + 1); rk[s0:e0] = rr
    return rk


def stage_aout():
    import lightgbm as lgb
    import p118_score as M
    S = M.S
    sc = json.load(open(os.path.join(ROOT, 'experiments/evidence/p118-s1/score.json')))
    NA = {int(s): v['n_a'] for s, v in sc['trees']['T'].items()}
    assert sorted(NA) == M.SEEDS4 and all(48 <= v <= 54 for v in NA.values()), NA
    assert sc['line']['aout_arms'] == ['a'], sc['line']['aout_arms']
    assert S.FEAT.endswith('p117/feat') and not S.TAG
    Q, _ = S.h_queries()                                   # 旧の H (p117/feat の h ∪ h_c1) = 本番の H′ の学習
    X, info = M.train_table(Q)
    tr = X[~X.valid]
    log('T 組の学習の表', info['rows'], 'train 行', len(tr))
    TJ, MJ = M._orig_load('j_c1')                          # identity 用 (p117/feat の J-c1)
    TJ['lane'] = 'j_c1'; TJ['lib07'] = np.where(TJ.lib >= 0.7, TJ.lib, 0.0).astype(np.float32)
    S.FEAT = FEATX
    S._LAY['j_c1x'] = S.lay_from_test(pd.read_parquet(os.path.join(PR, 'p096/panels/j_alt/test.parquet'),
                                                      columns=['molecule_id', 'adduct', 'ionization_mode']))
    TN, MN = M._orig_load('j_c1x')
    S.FEAT = os.path.join(PR, 'p117/feat')
    TN['lane'] = 'j_c1x'; TN['lib07'] = np.where(TN.lib >= 0.7, TN.lib, 0.0).astype(np.float32)
    assert set(TN.molecule_id) <= set(S._LAY['j_c1x']), 'j_c1x の層 (ctx_lay) が引けていない分子'   # 2 = MH・neg 以外の adduct (J-alt で 14%)
    pj, pn = [], []
    for sd in M.SEEDS4:
        p = M.prm('binary', sd); p.pop('eval_at', None); p['metric'] = 'binary_logloss'
        bst = lgb.train(p, lgb.Dataset(tr[M.FEATS], tr.y.astype(int), weight=tr['w']), num_boost_round=NA[sd])
        assert bst.current_iteration() == NA[sd]
        pj.append(bst.predict(TJ[M.FEATS]).astype(np.float32)); pn.append(bst.predict(TN[M.FEATS]).astype(np.float32))
        log('seed', sd, NA[sd])
    aj = np.mean(pj, 0).astype(np.float32)
    old = pd.read_parquet(os.path.join(PR, 'p118/preds/j_c1.parquet'))
    ao = pd.read_parquet(os.path.join(PR, 'p118/a_out/j_c1.parquet'), columns=['key', 'A_a_inB'])
    assert (old.key.values == TJ.key.values).all() and (ao.key.values == TJ.key.values).all()
    mij = MJ.set_index('molecule_id')
    nBj = TJ.molecule_id.map(lambda m: len(mij.pc_keys[m] or []) + 29).values
    idn = dict(n=int(len(aj)), max_abs=float(np.max(np.abs(aj - old.a.values))),
               inB_ne=int(((ranks(aj, M.bnd(TJ)) <= nBj) != ao.A_a_inB.values).sum()))
    log('identity (j_c1)', idn)
    assert idn['max_abs'] < 1e-6 and idn['inB_ne'] == 0, ('本番の H′ の再現が外れた', idn)
    a = np.mean(pn, 0).astype(np.float32)
    mi = MN.set_index('molecule_id')
    df = TN[['molecule_id', 'key']].copy()
    df['n_B'] = TN.molecule_id.map(lambda m: len(mi.pc_keys[m] or []) + 29).values.astype(int)
    df['A_a'] = a; df['A_a_rank'] = ranks(a, M.bnd(TN)); df['A_a_inB'] = df.A_a_rank.values <= df.n_B.values
    for c in ['fz', 'fz_z', 'fz_gap', 'rank_fz', 'lib', 'lib_rank', 'lib_gap', 'nq03', 'nq07', 'nref', 'ctx_logwin', 'ctx_lay', 'ctx_nq', 'ctx_libmax']:
        df[c] = TN[c].values
    for c in ['f_coco', 'f_train', 'f_lib', 'f_e2', 'f_pconly', 'f_pool', 'from_pc']:
        df[c] = TN[c].values
    df['y'] = TN.y.values
    ref = pd.read_parquet(os.path.join(PR, 'p118/a_out/j_c1.parquet'))
    assert list(df.columns) == list(ref.columns), (list(df.columns), list(ref.columns))
    assert not np.isnan(a).any() and (a > 0).any()
    os.makedirs(os.path.dirname(AOUT), exist_ok=True)
    df.to_parquet(AOUT, index=False)

    def summ(d):
        mp = d.groupby('molecule_id').y.any(); mi_ = d[d.y & d.A_a_inB].molecule_id.unique()
        t = d[d.y].sort_values('A_a_rank').drop_duplicates('molecule_id')
        return dict(rows=int(len(d)), mols=int(d.molecule_id.nunique()), mols_pos=int(mp.sum()), mols_pos_inB=int(len(mi_)),
                    cover_inB=float(len(mi_) / max(1, d.molecule_id.nunique())), n_B_med=float(d.groupby('molecule_id').n_B.first().median()),
                    truth_A_rank_q=q(t.A_a_rank.values), truth_lib_q=q(t.lib.values), top1=float((t.A_a_rank == 1).sum() / d.molecule_id.nunique()))
    jn = set(pd.read_parquet(os.path.join(PR, 'p096/panels/j_np/test.parquet'), columns=['molecule_id']).molecule_id.astype(str))
    out = dict(prop='PROP-123', stage='p123-s0 段 0b A_a (本番の H′)', script='scripts/p123_jc1x.py --stage aout',
               n_a_by_seed=NA, train_rows=int(len(tr)), identity_j_c1=idn, j_c1x=summ(df), j_c1np_ref=summ(ref[ref.molecule_id.astype(str).isin(jn)]),
               out='data/processed/p123/a_out/j_c1x.parquet (git 外)')
    jdump(out, 'jc1x_aout.json')
    log('out', json.dumps({k: out[k] for k in ('identity_j_c1', 'j_c1x', 'j_c1np_ref')}, ensure_ascii=False))


# ---------------------------------------------------------------- prep (p122_jc1_prep の型)
def j_keys_groups():
    pn = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'))
    g = pd.read_parquet(os.path.join(PR, 'splits/split_v2/groups.parquet'), columns=['group_id', 'metric_key'])
    J = set(g[g.group_id.isin(set(pn[pn.panel.isin(J_PANELS)].group_id))].metric_key.dropna().astype(str))
    assert len(J) > 3000, len(J)
    return pn, g, J


def stage_prep():
    WORK = os.path.join(PR, 'p042/local/mb116/kroot/kaggle/working/work')
    POOLM = os.path.join(PR, 'p103/s2/assets_v1d/casmi26-p071-assets/casmi26-v2-pool/pool_meta.parquet')
    pn, g, J = j_keys_groups()
    mids = set(feat_mids())
    te = pd.read_parquet(os.path.join(PR, 'p096/panels/j_alt/test.parquet'), columns=['molecule_id', 'spectrum_id'])
    te['molecule_id'] = te.molecule_id.astype(str)
    p = pn[pn.panel == 'J-alt'].copy(); p['molecule_id'] = p.molecule_id.astype(str)
    p = p[p.molecule_id.isin(mids)]
    assert len(p) == len(mids) and p.molecule_id.is_unique, (len(p), len(mids))
    dr = pickle.load(open(os.path.join(PR, 'p123/jc1x/draws.pkl'), 'rb'))
    meta = pd.read_parquet(os.path.join(WORK, 'spec_meta.parquet'), columns=['sid', 'lib'])
    st = pd.read_parquet(os.path.join(WORK, 'train_structs.parquet'), columns=['sid', 'key'])
    assert (st.sid.values == np.arange(len(st))).all(), 'train_structs の sid が位置と違う'
    lib_key = st.key.values.astype(object)[meta.sid.values]
    jrows = np.flatnonzero(np.isin(lib_key, list(J))).astype(np.int64)
    jset = set(jrows.tolist())
    gk = dict(zip(g.group_id, g.metric_key))
    qrows = {m: d.spectrum_id.values.astype(np.int64) for m, d in te.groupby('molecule_id')}
    rd, Q = [], []
    for m, gid, ts in zip(p.molecule_id, p.group_id, p.truth_smiles):
        rr = np.asarray(dr[m]['keep'], np.int64)
        assert len(rr), (m, '戻す行が 0 本')
        assert not (set(rr.tolist()) & set(qrows[m].tolist())), (m, '戻す行に問いの spectrum')
        assert set(qrows[m].tolist()) <= jset, (m, '問いの spectrum が J の隠しに無い')
        assert set(rr.tolist()) <= jset, (m, '戻す行が J の行でない (正解は J の構造のはず)')
        tk = sorted(set(lib_key[rr].tolist()) | ({gk[gid]} if isinstance(gk.get(gid), str) else set()))
        rd += [(m, int(r), int(meta.lib.values[r])) for r in rr]
        Q.append(dict(molecule_id=m, panel='j_alt', drop='', group_id=int(gid), truth_smiles=str(ts), truth_keys=tk,
                      rows=qrows[m].tolist(), n_spec=int(len(qrows[m])), n_readd=int(len(rr))))
    Q = pd.DataFrame(Q)
    pm = pd.read_parquet(POOLM, columns=['key', 'src', 'pid'])
    assert (pm.pid.values == np.arange(len(pm))).all(), 'pool の pid が位置と違う'
    dropJ = np.flatnonzero((pm.src.values == 1) & pm.key.isin(J).values).astype(np.int64)
    os.makedirs(PREP, exist_ok=True)
    Q.to_parquet(os.path.join(PREP, 'queries.parquet'), index=False)
    pd.DataFrame(rd, columns=['molecule_id', 'row', 'lib']).to_parquet(os.path.join(PREP, 'readd.parquet'), index=False)
    np.savez(os.path.join(PREP, 'jmask.npz'), jrows=jrows, jlib=meta.lib.values[jrows].astype(np.int64), drop_pids=dropJ)
    rep = dict(prop='PROP-123', stage='p123-s0 段 0b e1 の前処理', script='scripts/p123_jc1x.py --stage prep',
               n_q=int(len(Q)), n_J_keys=len(J), n_jrows=int(len(jrows)), n_drop_pids=int(len(dropJ)),
               readd_per_q=dict(median=float(Q.n_readd.median()), min=int(Q.n_readd.min()), max=int(Q.n_readd.max())),
               truth_keys_per_q_max=int(Q.truth_keys.map(len).max()), spec_per_q_median=float(Q.n_spec.median()),
               out='data/processed/p123/jc1x_e1 (git 外)')
    jdump(rep, 'jc1x_prep.json')
    log('prep', json.dumps(rep, ensure_ascii=False))


# ---------------------------------------------------------------- e1 (e1_J− を再現して j_c1x を採点)
def stage_e1():
    import p120_e1h as EH
    import p111_score as SC
    import p111_train as TR
    import p100_score as PS
    import p100_train as PT
    import p103_s2_p2rk as P2K
    import p122_e1j as J1
    assert EH.NTH == 16, ('p122_e1j と同じ thread 数 (16) で学ぶ', EH.NTH)
    pop = SC.pop_v1()
    feats, params, rounds = TR.rk_meta()
    params = dict(params, num_threads=EH.NTH)
    X, y, g, keys = TR.cur_rows(feats)
    J = J1.j_keys()
    QV = pd.read_parquet(os.path.join(PR, 'p103/s2/queries_v1.parquet'))
    QV = QV[QV['drop'] == '']
    drop_e180 = set(QV.molecule_id[QV.panel == 'j_e180'].astype(str))
    drop_jkey = {str(m) for m, ks in zip(QV.molecule_id, QV.truth_keys) if set(ks) & J}
    drop = drop_e180 | drop_jkey
    rb = pickle.load(open(os.path.join(TR.ROWS, 'mm2b_k0.pkl'), 'rb'))
    assert rb['feats'] == feats
    tb = pd.read_parquet(os.path.join(TR.P111, 'panels/mm2b_k0/truth.parquet'))
    bJ = set(tb.molecule_id.astype(str)[tb.key.isin(J)])
    rec_b = [(m, r) for m, r in sorted(rb['rec'].items()) if r['M'] is not None and m not in bJ]
    old = pickle.load(open(os.path.join(PR, 'p122/e1j/e1j.pkl'), 'rb'))
    bs, mt = EH.train_fold(feats, params, rounds, X, y, g, keys, drop, rec_b)
    assert mt['n_cur'] == old['meta']['n_cur'] and mt['n_B'] == old['meta']['n_B'], (mt, old['meta'])
    rk = (feats, bs)
    md = os.path.join(E1X, 'models'); os.makedirs(md, exist_ok=True)
    for s, b in zip(EH.SEEDS, bs):
        b.save_model(os.path.join(md, f'e1jm_s{s}.txt'))
    log('e1_J− 学び直し', mt)
    # identity: p122 の J-c1np の行を採点して保存の点と比べる
    recj, met = P2K.F._rows(J1.ROWS)
    cols = P2K.F._cols_own(met[0]['cols'])
    dmax, n_id = 0.0, 0
    for (m, cl), r in recj.items():
        o = old['res'].get(('j_c1np', m))
        if o is None or not o['has']:
            continue
        sc = SC.predict(r['M'], cols, rk).astype(np.float32)
        dmax = max(dmax, float(np.max(np.abs(sc - o['score'])))); n_id += 1
    idn = dict(n_q=n_id, max_abs=dmax)
    log('identity (J-c1np の保存の点)', idn)
    assert n_id >= 245 and dmax < 1e-6, ('e1_J− の再現が外れた', idn)
    # j_c1x の行
    Qx = pd.read_parquet(os.path.join(PREP, 'queries.parquet'))
    tk = {str(m): set(ks) for m, ks in zip(Qx.molecule_id, Qx.truth_keys)}
    recx, metx = P2K.F._rows(ROWSX)
    assert all(mt_['cols'] == metx[0]['cols'] for mt_ in metx) and P2K.F._cols_own(metx[0]['cols']) == cols
    new = {}
    for (m, cl), r in recx.items():
        assert cl == 'c1' and m in tk, (m, cl)
        new[m] = r
    assert len(new) >= 0.95 * len(tk), ('j_c1x の行の欠け', len(new), len(tk))
    smis = sorted({s for r in new.values() for s in r['smiles']})
    km = PT.mkeys(smis, min(8, EH.NTH))
    res, st = {}, dict(rr=[], top1=[], inwin=[], intop=[], t_lmax=[], t_raw=[], nwin=[])
    for m in sorted(tk):
        r = new.get(m)
        o = dict(lane='j_c1x', molecule_id=m, cls='c1', has=r is not None and len(r['key']) > 0)
        if o['has']:
            sc = SC.predict(r['M'], cols, rk).astype(np.float64)
            pid = np.asarray(r['pid'])
            idx, scs, _ = PS.order_list(sc, dict(key=r['key'], formula=r['formula'], pid=pid), pop)
            yy = np.array([km.get(s) in tk[m] for s in r['smiles']], bool)
            o.update(pid=pid, key=list(r['key']), smiles=list(r['smiles']), score=sc.astype(np.float32), y=yy,
                     top_idx=np.asarray(idx, np.int32), top_f=np.asarray(scs, np.float32))
            st['rr'].append(J1.rr_of(idx, yy)); st['inwin'].append(bool(yy.any()))
            st['intop'].append(bool(yy[np.asarray(idx, int)].any()) if len(idx) else False)
            st['top1'].append(bool(yy[idx[0]]) if len(idx) else False); st['nwin'].append(len(pid))
            if yy.any():
                st['t_lmax'].append(float(r['M'][yy, 0].max())); st['t_raw'].append(float(sc[yy].max()))
        else:
            st['rr'].append(0.0)
        res[('j_c1x', m)] = o
    jc = dict(n=len(tk), has=int(sum(o['has'] for o in res.values())), e1_only_mrr=float(np.mean(st['rr'])),
              truth_in_window=float(np.mean(st['inwin'])), truth_in_top60=float(np.mean(st['intop'])), top1_truth=float(np.mean(st['top1'])),
              truth_lib_max_q=q(st['t_lmax']), truth_e1_raw_q=q(st['t_raw']), n_win_q=q(st['nwin']),
              truth_e1_raw_lt1_in_window=float(np.mean(np.asarray(st['t_raw']) < 1)) if st['t_raw'] else None)
    log('j_c1x', jc)
    assert jc['truth_in_window'] > 0.3, ('j_c1x の窓に正解がほとんど無い (ラベルの配線)', jc)
    pickle.dump(dict(res=res, meta=mt, feats=feats, seeds=list(EH.SEEDS), rounds=rounds, identity=idn),
                open(os.path.join(E1X, 'e1j.pkl'), 'wb'), protocol=4)
    jdump(dict(prop='PROP-123', stage='p123-s0 段 0b e1_J− の点 (j_c1x)', script='scripts/p123_jc1x.py --stage e1',
               train=mt, identity_j_c1np=idn, j_c1x=jc, j_c1np_ref=json.load(open(os.path.join(ROOT, 'experiments/evidence/p122-s1/e1j.json')))['j_c1np'],
               models='data/processed/p123/e1jx/models/e1jm_s{0..3}.txt (git 外)', out='data/processed/p123/e1jx/e1j.pkl (git 外)'), 'jc1x_e1.json')


# ---------------------------------------------------------------- np 型の条件 (G0c)
def np_type(T):
    """T: 分子 × 候補 (A の集合、y・A_a_rank・lib・e1_raw)。p122_an2 と同じく正解の行 = 集合の中の A の順で最初の正解"""
    mids = T.molecule_id.astype(str).unique()
    t = T[T.y].sort_values(['molecule_id', 'A_a_rank'], kind='stable').drop_duplicates('molecule_id')
    fin = t[np.isfinite(t.e1_raw.values.astype(float))]
    return dict(n_mol=int(len(mids)), n_truth_in_A=int(len(t)), frac_truth_in_A=float(len(t) / max(1, len(mids))),
                n_truth_in_A_with_e1=int(len(fin)),
                frac_e1raw_lt1=float((fin.e1_raw < 1).mean()) if len(fin) else None,
                frac_e1raw_lt1_nan_as_low=float(((t.e1_raw < 1) | t.e1_raw.isna()).mean()) if len(t) else None,
                frac_e1raw_lt0=float((fin.e1_raw < 0).mean()) if len(fin) else None,
                truth_e1_raw_q=q(fin.e1_raw.values), truth_lib_q=q(t.lib.values))


def stage_np():
    fc = os.path.join(PR, 'p123/featc/j_c1x.parquet')
    if os.path.exists(fc):
        T = pd.read_parquet(fc, columns=['molecule_id', 'y', 'A_a_rank', 'lib', 'e1_raw']); src = 'featc (p123/featc/j_c1x)'
    else:
        A = pd.read_parquet(AOUT, columns=['molecule_id', 'key', 'A_a_rank', 'A_a_inB', 'lib', 'y'])
        A = A[A.A_a_inB].copy(); A['molecule_id'] = A.molecule_id.astype(str)
        e = pickle.load(open(os.path.join(E1X, 'e1j.pkl'), 'rb'))['res']
        te = {}
        for (_, m), r in e.items():                       # 窓の上位 60 の中の正解の点 (p120_feat の e1_raw と同じく上位 60 だけ)
            if r.get('has'):
                v = [float(r['score'][j]) for j in r['top_idx'] if r['y'][j]]
                if v:
                    te[str(m)] = v[0]
        A['e1_raw'] = np.where(A.y, A.molecule_id.map(te).astype(float), np.nan)
        T = A; src = 'a_out × e1j.pkl (featc の前、上位 60 の中の正解の点)'
    ref = pd.read_parquet(os.path.join(PR, 'p122/featc/j_c1np.parquet'), columns=['molecule_id', 'y', 'A_a_rank', 'lib', 'e1_raw'])
    mm = pd.concat([pd.read_parquet(os.path.join(PR, 'p120/feat', f'{l}.parquet'), columns=['molecule_id', 'y', 'A_a_rank', 'lib', 'e1_raw']).assign(
        molecule_id=lambda d, l=l: l + ':' + d.molecule_id.astype(str)) for l in ('mm2a_0', 'mm2a_1', 'mm2a_2')])
    x = np_type(T)
    x['pass_np'] = bool(x['frac_e1raw_lt1'] is not None and x['frac_e1raw_lt1'] >= 0.3)
    out = dict(prop='PROP-123', stage='p123-s0 G0c の np 型の条件 (J-c1x)', script='scripts/p123_jc1x.py --stage np', src=src,
               line='A の集合に正解 ∧ e1 の点ありの問いで正解の e1_raw < 1 の割合 ≥ 0.3', j_c1x=x,
               j_c1np_ref=np_type(ref), mm2a_ref=np_type(mm),
               note='起案の値 (J-c1np 0.67・MM2-A 0.13) は frac_e1raw_lt1 か frac_e1raw_lt1_nan_as_low のどちらか — ref の行で照合')
    jdump(out, 'jc1x_np.json')
    log('np', json.dumps(out, ensure_ascii=False, default=float))


# ---------------------------------------------------------------- H 系の検査 (featc)
def stage_hcheck():
    import p120_feat as PF
    F = pd.read_parquet(os.path.join(PR, 'p123/featc/j_c1x.parquet'))
    R = pd.read_parquet(os.path.join(PR, 'p122/featc/j_c1np.parquet'))
    A = pd.read_parquet(AOUT, columns=['molecule_id', 'key', 'A_a_inB'])
    A = A[A.A_a_inB]
    feats = PF.A_FEATS + PF.F_HP + PF.F_GLICE + PF.F_PATH
    fj = json.load(open(os.path.join(ROOT, 'experiments/evidence/p123-s0/jc1x_feat/feat.json')))['j_c1x']
    pairs = [('e1_raw', 'e1_rank'), ('e1_raw', 'e1_gap'), ('gl_z', 'gl_rank'), ('ice_z', 'ice_rank')]
    # pc: pc_z = S − 0.25·知名度 は知名度 NaN の候補で NaN、pc_rank は残る (p120_feat の作り、J-c1np 1 行・h_c1″ 1 行も同じ)
    h2 = dict(rows_eq_setA=bool(len(F) == len(A)), mols_eq=bool(set(F.molecule_id.astype(str)) == set(A.molecule_id.astype(str))),
              A_feats_nan=int(F[PF.A_FEATS + PF.F_HP].isna().sum().sum()),
              nan_pairs_consistent={f'{a}~{b}': bool((F[a].isna() == F[b].isna()).all()) for a, b in pairs},
              gl_z_only_where_gl=bool((F.gl_z.isna() | F.gl.notna()).all()), ice_z_only_where_ice=bool((F.ice_z.isna() | F.ice.notna()).all()),
              pc_rank_without_z=int((F.pc_z.isna() & F.pc_rank.notna()).sum()),
              pc_rank_without_z_not_pop_nan=int((F.pc_z.isna() & F.pc_rank.notna() & F['pop'].notna()).sum()),
              pc_z_without_rank=int((F.pc_z.notna() & F.pc_rank.isna()).sum()))
    h2['pass'] = bool(h2['rows_eq_setA'] and h2['mols_eq'] and h2['A_feats_nan'] == 0 and all(h2['nan_pairs_consistent'].values())
                      and h2['gl_z_only_where_gl'] and h2['ice_z_only_where_ice'] and h2['pc_rank_without_z_not_pop_nan'] == 0
                      and h2['pc_z_without_rank'] == 0)
    bad = [c for c in feats if F[c].isna().all() or (F[c].fillna(0) == 0).all()]
    h3 = dict(all_zero_or_nan_cols=bad, pass_=not bad)
    g = fj['glice']
    h5 = dict(gl_missing_in_cov=g['H5_gl_missing_in_cov'], ice_missing_in_cov=g['H5_ice_missing_in_cov'],
              pass_=bool((g['H5_gl_missing_in_cov'] or 0) <= 0.01 and (g['H5_ice_missing_in_cov'] or 0) <= 0.01))
    fin = {c: [round(float(F[c].notna().mean()), 4), round(float(R[c].notna().mean()), 4)] for c in feats}
    out = dict(prop='PROP-123', stage='p123-s0 段 0b featc の H 系 (j_c1x)', script='scripts/p123_jc1x.py --stage hcheck',
               rows=int(len(F)), mols=int(F.molecule_id.nunique()), pos=int(F.y.sum()), mols_pos=int(F[F.y].molecule_id.nunique()),
               H2=h2, H3=h3, H5=h5, frac_finite_jc1x_vs_jc1np=fin, feat_json='experiments/evidence/p123-s0/jc1x_feat/feat.json',
               out='data/processed/p123/featc/j_c1x.parquet (git 外)')
    jdump(out, 'jc1x_featc.json')
    log('hcheck', json.dumps({k: out[k] for k in ('rows', 'mols', 'mols_pos', 'H2', 'H3', 'H5')}, ensure_ascii=False))
    assert h2['pass'] and h3['pass_'] and h5['pass_'], ('H 系の不合格', h2, h3, h5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['aout', 'prep', 'e1', 'np', 'hcheck'])
    a = ap.parse_args()
    dict(aout=stage_aout, prep=stage_prep, e1=stage_e1, np=stage_np, hcheck=stage_hcheck)[a.stage]()


if __name__ == '__main__':
    main()
