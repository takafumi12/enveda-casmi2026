"""PROP-123 段 0a (h_c1″ = R95x): h_c1′ の各問いで、問いと照合 >= 0.95 の参照を正解でない候補の参照からも除いた C1 の模擬。

経路 (scripts/p123_hc1_chain.sh):
  p117_feat --lanes h_c1 --c1-dedup r95x --out p123/feat  (probe が写しの行を除いて library を引き直し、jsonl に r95x_rows を書く)
  → 本 script --stage plan : H10′ (戻した参照・正解でない候補とも照合 < 0.95、h_c1″ の問い = h_c1′ の問い、写しを引いていない問いの表は
                               p122/feat/h_c1 と全一致) を確かめ、e1 の c1 行を作り直す問い (写しを引いた問い ∩ queries_v1) と
                               c1 の exclude に足す行 (K1 の R95 の行 nc=False + R95x の行 nc=True) を p123/e1c1/{mids.txt,extra.parquet} に書く
  → p100_rows (c1、GPU) → p102_dcol → p102_s1_rows_fn (p122_e1c1_chain と同じ)
  → --stage e1h  : p122/e1h/e1h.pkl を写し、写しを引いた問いだけ新しい c1 行で採点し直す (p122_e1h と同じ割りの ranker)。
                   identity = 同じ割りの写しを引いていない問いを p122 の c1 行で採点し p122 の点を再現 (|差| < 1e-5)
  → --stage aout : p122_aout の器 (古い学習の集合の割りの頭) で p123/feat/h_c1 を採点 → p123/a_out/h_c1.parquet
  → p120_smi・p122_glice (env)・p120_frag・p120_feat (scripts/p123_redirect.env) → p123/featc/h_c1.parquet
出力: data/processed/p123/{feat,e1c1,e1h,a_out}/ (git 外)、experiments/evidence/p123-s0/{hc1x,e1h,aout}.json
usage: scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p123_hc1x.py --stage plan|e1h|aout
"""
import argparse, glob, json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
MAIN = os.path.realpath(os.path.join(ROOT, 'data')); PR = os.path.join(MAIN, 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p123-s0')
FEAT = os.path.join(PR, 'p123/feat')
E1C1 = os.path.join(PR, 'p123/e1c1')
T0 = time.time()


def log(*a):
    print(f'[p123 hc1x {time.time()-T0:.0f}s]', *a, flush=True)


def load_jsonl(p):
    return {str(r['molecule_id']): r for r in (json.loads(l) for l in open(p))}


def stage_plan():
    import p117_score as S
    J = load_jsonl(os.path.join(FEAT, 'h_c1.jsonl'))
    Jp = load_jsonl(os.path.join(PR, 'p122/feat/h_c1.jsonl'))
    assert set(J) == set(Jp), ('h_c1″ の問い ≠ h_c1′ の問い', len(J), len(Jp))
    hit = {m: r['r95x_rows'] for m, r in J.items() if r.get('r95x_rows')}
    assert all('r95x_rows' in r for r in J.values()), 'r95x の旗が落ちた問いがある (配線切れ)'
    max_nc = max(r['r95x_max_nc'] for r in J.values()); max_tr = max(r['r95x_max_truth'] for r in J.values())
    assert max_nc < 0.95, max_nc
    # 写しを引いていない問いの表は h_c1′ と全一致
    T = pd.read_parquet(os.path.join(FEAT, 'h_c1.parquet')); Tp = pd.read_parquet(os.path.join(PR, 'p122/feat/h_c1.parquet'))
    T['molecule_id'] = T.molecule_id.astype(str); Tp['molecule_id'] = Tp.molecule_id.astype(str)
    assert list(T.columns) == list(Tp.columns)
    same_ne = []
    for m in sorted(set(J) - set(hit)):
        a = T[T.molecule_id == m].sort_values('key', kind='mergesort').reset_index(drop=True)
        b = Tp[Tp.molecule_id == m].sort_values('key', kind='mergesort').reset_index(drop=True)
        if not a.equals(b):
            same_ne.append(m)
    Q, _ = S.h_queries()
    Q = Q[Q.lane == 'h_c1']; Q['molecule_id'] = Q.molecule_id.astype(str)
    lay = dict(zip(Q.molecule_id, Q.layer)); use = dict(zip(Q.molecule_id, Q.use))
    # 写しを引いた問いの変化 (問いの lib の最大・候補の数)
    ch = []
    for m in sorted(hit):
        a, b = T[T.molecule_id == m], Tp[Tp.molecule_id == m]
        ch.append(dict(molecule_id=m, layer=lay.get(m), use=bool(use.get(m, False)), n_rows_x=len(hit[m]),
                       lmax_old=float(b.lib.max()), lmax_new=float(a.lib.max()), n_cand_old=len(b), n_cand_new=len(a),
                       truth_lib_old=float(b[b.y].lib.max()) if b.y.any() else None, truth_lib_new=float(a[a.y].lib.max()) if a.y.any() else None,
                       truth_in_old=bool(b.y.any()), truth_in_new=bool(a.y.any())))
    # e1 の c1 行を作り直す問い = 写しを引いた問い ∩ queries_v1 の h panel (p122_e1c1 の mids と同じ定義)
    QV = pd.read_parquet(os.path.join(PR, 'p103/s2/queries_v1.parquet')); QV = QV[QV['drop'] == '']
    qh = set(QV.molecule_id[QV.panel == 'h'].astype(str))
    keep = sorted(m for m in hit if m in qh)
    K = pd.read_parquet(os.path.join(PR, 'p122/e1c1/extra.parquet'))
    K['molecule_id'] = K.molecule_id.astype(str)
    K = K[K.molecule_id.isin(keep)][['molecule_id', 'row', 'lib']].assign(nc=False)
    X = pd.DataFrame([dict(molecule_id=m, row=int(r[0]), lib=int(r[1]), nc=True) for m in keep for r in hit[m]])
    E = pd.concat([K, X], ignore_index=True)
    E['row'] = E.row.astype(np.int64); E['lib'] = E.lib.astype(np.int64)
    assert not E.duplicated(['molecule_id', 'row']).any(), '正解の写しと正解でない候補の写しが同じ行'
    os.makedirs(E1C1, exist_ok=True)
    open(os.path.join(E1C1, 'mids.txt'), 'w').write('\n'.join(keep) + '\n')
    E.to_parquet(os.path.join(E1C1, 'extra.parquet'), index=False)
    lc = pd.Series([c['layer'] for c in ch]).value_counts().to_dict()
    out = dict(n_h_c1pp=len(J), n_hit=len(hit), hit_by_layer=lc, n_hit_use=int(sum(c['use'] for c in ch)), n_rows_x=int(sum(map(len, hit.values()))),
               H10p=dict(max_nc_after=max_nc, max_truth=max_tr, truth_lt095=bool(max_tr < 0.95), same_queries=True,
                         unhit_tables_equal=len(same_ne) == 0, unhit_ne=same_ne),
               e1_rebuild=dict(n_mids=len(keep), n_hit_not_in_queries_v1=len(hit) - len(keep), n_extra_rows=int(len(E)), n_nc_rows=int(len(X))),
               hits=ch)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'hc1x.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log(json.dumps({k: v for k, v in out.items() if k != 'hits'}, ensure_ascii=False))
    assert not same_ne, ('H10′: 写しを引いていない問いの表が h_c1′ と違う', same_ne[:5])
    assert max_tr < 0.95, ('H10′: 正解の戻した参照に写し', max_tr)


def load_rows(d, mids):
    R = {}
    for f in sorted(glob.glob(os.path.join(d, 'c*of*.pkl'))):
        for (m, cl), r in pickle.load(open(f, 'rb'))['rec'].items():
            if cl == 'c1' and m in mids:
                R[m] = r
    return R


def stage_e1h():
    import p120_e1h as EH
    import p111_score as SC
    import p111_train as TR
    import p100_score as PS
    import p100_train as PT
    pop = SC.pop_v1()
    feats, params, rounds = TR.rk_meta()
    params = dict(params, num_threads=EH.NTH)
    X, y, g, keys = TR.cur_rows(feats)
    rb = pickle.load(open(os.path.join(TR.ROWS, 'mm2b_k0.pkl'), 'rb'))
    assert rb['feats'] == feats
    rec_b = [(m, r) for m, r in sorted(rb['rec'].items()) if r['M'] is not None]
    Q, Y, rec, cols = EH.load_all()
    old = pickle.load(open(os.path.join(PR, 'p122/e1h/e1h.pkl'), 'rb'))
    assert old['seeds'] == list(EH.SEEDS) and old['rounds'] == rounds and old['feats'] == feats
    keep = set(open(os.path.join(E1C1, 'mids.txt')).read().split()) - {''}
    hc1p = set(old['p122']['hc1p'])
    assert keep <= hc1p
    new = load_rows(os.path.join(E1C1, 'rows_fn_s11/jh_own3d_fix/rows/rows'), keep)
    assert set(new) == keep, ('新しい c1 行の欠け', len(keep - set(new)))
    p122rows = load_rows(os.path.join(PR, 'p122/e1c1/rows_fn_s11/jh_own3d_fix/rows/rows'), hc1p)
    QV = pd.read_parquet(os.path.join(PR, 'p103/s2/queries_v1.parquet'))
    tk = {str(m): set(ks) for m, ks in zip(QV.molecule_id, QV.truth_keys)}
    smis = sorted({s for r in new.values() for s in r['smiles']})
    km = PT.mkeys(smis, min(8, EH.NTH))
    Yn = {m: np.array([km.get(s) in tk[m] for s in r['smiles']], bool) for m, r in new.items()}
    hq = Q[Q.lane == 'h_c1']
    folds = sorted(set(hq[hq.molecule_id.isin(keep)].fold))
    res = dict(old['res'])
    idt = dict(n=0, max_abs=0.0, n_gt_1e5=0)
    meta = {}
    for k in folds:
        qk = hq[hq.fold == k]
        drop = set(Q[Q.fold == k].molecule_id)
        bs, mt = EH.train_fold(feats, params, rounds, X, y, g, keys, drop, rec_b)
        rk = (feats, bs)
        for qr in qk.itertuples():
            m = qr.molecule_id
            if m not in hc1p:
                continue
            o0 = old['res'][('h_c1', m)]
            r0 = p122rows.get(m)
            if m not in keep and r0 is not None and len(r0['key']) and 'score' in o0:
                sc0 = SC.predict(r0['M'], cols, rk).astype(np.float32)
                d = float(np.max(np.abs(sc0 - o0['score'])))
                idt['n'] += 1; idt['max_abs'] = max(idt['max_abs'], d); idt['n_gt_1e5'] += int(d > 1e-5)
            if m not in keep:
                continue
            o = dict(lane='h_c1', molecule_id=m, layer=qr.layer, use=bool(qr.use), cls='c1', fold=k, has=True, p122=True, p123=True)
            r = new[m]
            if len(r['key']):
                sc = SC.predict(r['M'], cols, rk).astype(np.float64)
                pid = np.asarray(r['pid'])
                idx, scs, _ = PS.order_list(sc, dict(key=r['key'], formula=r['formula'], pid=pid), pop)
                o.update(pid=pid, key=list(r['key']), smiles=list(r['smiles']), score=sc.astype(np.float32), y=Yn[m],
                         top_idx=np.asarray(idx, np.int32), top_f=np.asarray(scs, np.float32))
            else:
                o['has'] = False
            res[('h_c1', m)] = o
        meta[k] = mt
        log('fold', k, 'identity', idt)
    assert idt['n'] >= 10 and idt['max_abs'] < 1e-5, ('identity: 割りの ranker の作り直し', idt)
    od = os.path.join(PR, 'p123/e1h'); os.makedirs(od, exist_ok=True)
    pickle.dump(dict(res=res, meta=meta, feats=feats, seeds=list(EH.SEEDS), rounds=rounds, p122=old['p122'], p123=dict(rebuilt=sorted(keep))),
                open(os.path.join(od, 'e1h.pkl'), 'wb'), protocol=4)
    st = {}
    for nm, src, rows in (('h_c1p', old['res'], p122rows), ('h_c1pp', res, new)):
        lm, raw, top1 = [], [], []
        for m in sorted(keep):
            o = src.get(('h_c1', m))
            if o is None or 'pid' not in o:
                continue
            yy = np.asarray(o['y']).astype(bool)
            if not yy.any():
                continue
            lm.append(float(rows[m]['M'][:, 0].max())); raw.append(float(np.max(o['score'][yy]))); top1.append(bool(yy[o['top_idx'][0]]))
        st[nm] = dict(n_pos=len(lm), win_lib_max_med=float(np.median(lm)) if lm else None, truth_e1_raw_med=float(np.median(raw)) if raw else None,
                      top1_truth=float(np.mean(top1)) if top1 else None)
    out = dict(identity_p122_rows=idt, folds=folds, n_rebuilt=len(keep), rebuilt_rows=st)
    json.dump(out, open(os.path.join(EV, 'e1h.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log(json.dumps(out, ensure_ascii=False))


def stage_aout():
    import p122_aout as A
    A.NEWFEAT = FEAT
    A.OUT = os.path.join(PR, 'p123/a_out')
    A.EV = EV
    A.main()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['plan', 'e1h', 'aout'])
    a = ap.parse_args()
    dict(plan=stage_plan, e1h=stage_e1h, aout=stage_aout)[a.stage]()
