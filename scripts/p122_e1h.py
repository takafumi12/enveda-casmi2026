"""PROP-122 (司令の判断 (2)、.venv・CPU): h_c1′ の e1 の点を、写しを除いて作り直した c1 行 (p122/e1c1/rows_fn_s11) で付け直す。

p120_e1h と同じ割り (H の問い = 旧の h ∪ h_c1、兄弟の塊 crc32(cid) % 5)・同じ学習 (今の行 + MM2-B の B 行、割り k の H の構造を抜く、
4 seed × 500 round) で割りの ranker を作り直し、
  (identity) 旧の c1 行で h_c1 の問いを採点し、保存の p120/e1h/e1h.pkl の score と一致 (|差| の最大 < 1e-5) を確かめる
  (本番) 新しい c1 行で h_c1′ の問いを採点する (ラベル = queries_v1 の truth_keys を casmi.metric の key で新しい行の smiles に当てる、p100_train と同じ)
ranker の学習の行は v5 のまま (写しを含む今の行。学習の行の写しの除きは派生案 (iv) で範囲外)。
出力: data/processed/p122/e1h/e1h.pkl (git 外、p120 の e1h.pkl の res を写し h_c1 の項目だけ差し替え、h_c1′ に居ない h_c1 の問いは消す)、
      experiments/evidence/p122-s0/e1h.json (identity・K5 (h_c1′)・正解の lib_max と e1 の点の分布の新旧)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p122_e1h.py
"""
import glob, json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p120_e1h as EH  # noqa: E402
import p111_score as SC  # noqa: E402
import p111_train as TR  # noqa: E402
import p100_score as PS  # noqa: E402

PR = EH.PR
NEW_ROWS = os.path.join(PR, 'p122/e1c1/rows_fn_s11/jh_own3d_fix/rows/rows')
OUT = os.path.join(PR, 'p122/e1h')
EV = os.path.join(ROOT, 'experiments/evidence/p122-s0')
T0 = time.time()


def log(*a):
    print(f'[p122 e1h {time.time()-T0:.0f}s]', *a, flush=True)


def q(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [round(float(x), 4) for x in np.percentile(v, [10, 25, 50, 75, 90])] if len(v) else None


def main():
    import p100_train as PT
    pop = SC.pop_v1()
    feats, params, rounds = TR.rk_meta()
    params = dict(params, num_threads=EH.NTH)
    X, y, g, keys = TR.cur_rows(feats)
    rb = pickle.load(open(os.path.join(TR.ROWS, 'mm2b_k0.pkl'), 'rb'))
    assert rb['feats'] == feats
    rec_b = [(m, r) for m, r in sorted(rb['rec'].items()) if r['M'] is not None]
    Q, Y, rec, cols = EH.load_all()
    old = pickle.load(open(os.path.join(PR, 'p120/e1h/e1h.pkl'), 'rb'))
    assert old['seeds'] == list(EH.SEEDS) and old['rounds'] == rounds and old['feats'] == feats
    keep = set(open(os.path.join(PR, 'p122/e1c1/mids.txt')).read().split())
    draws = pickle.load(open(os.path.join(PR, 'p122/k1/draws.pkl'), 'rb'))
    hc1p = {m for m, x in draws.items() if len(x['r95'])}           # h_c1′ の問い (262、queries_v1 に無い 11 は e1 欠け)
    assert keep <= hc1p
    # 新しい c1 行とラベル
    new = {}
    for f in sorted(glob.glob(os.path.join(NEW_ROWS, 'c*of*.pkl'))):
        for (m, cl), r in pickle.load(open(f, 'rb'))['rec'].items():
            assert cl == 'c1' and m in keep, (m, cl)
            new[m] = r
    assert set(new) == keep, ('新しい c1 行の欠け', len(keep - set(new)))
    QV = pd.read_parquet(os.path.join(PR, 'p103/s2/queries_v1.parquet'))
    tk = {str(m): set(ks) for m, ks in zip(QV.molecule_id, QV.truth_keys)}
    smis = sorted({s for r in new.values() for s in r['smiles']})
    km = PT.mkeys(smis, min(8, EH.NTH))
    Yn = {m: np.array([km.get(s) in tk[m] for s in r['smiles']], bool) for m, r in new.items()}
    log('new rows', len(new), 'pos', sum(v.any() for v in Yn.values()))
    hq = Q[(Q.lane == 'h_c1')]
    res = {k: v for k, v in old['res'].items() if not (k[0] == 'h_c1' and k[1] not in hc1p)}
    idt = dict(n=0, max_abs=0.0, n_gt_1e5=0)
    meta = {}
    for k in range(5):
        qk = hq[hq.fold == k]
        drop = set(Q[Q.fold == k].molecule_id)                        # p120_e1h と同じ (h と h_c1 の両方の構造を抜く)
        bs, mt = EH.train_fold(feats, params, rounds, X, y, g, keys, drop, rec_b)
        rk = (feats, bs)
        for qr in qk.itertuples():
            o0 = old['res'][('h_c1', qr.molecule_id)]
            r0 = rec.get((qr.molecule_id, 'c1'))
            if r0 is not None and len(r0['key']):                     # identity: 旧の行 → 保存の点
                sc0 = SC.predict(r0['M'], cols, rk).astype(np.float32)
                d = float(np.max(np.abs(sc0 - o0['score'])))
                idt['n'] += 1; idt['max_abs'] = max(idt['max_abs'], d); idt['n_gt_1e5'] += int(d > 1e-5)
            if qr.molecule_id not in hc1p:
                continue
            o = dict(lane='h_c1', molecule_id=qr.molecule_id, layer=qr.layer, use=bool(qr.use), cls='c1', fold=k,
                     has=qr.molecule_id in new, p122=True)
            r = new.get(qr.molecule_id)
            if r is not None and len(r['key']):
                sc = SC.predict(r['M'], cols, rk).astype(np.float64)
                pid = np.asarray(r['pid'])
                idx, scs, _ = PS.order_list(sc, dict(key=r['key'], formula=r['formula'], pid=pid), pop)
                o.update(pid=pid, key=list(r['key']), smiles=list(r['smiles']), score=sc.astype(np.float32), y=Yn[qr.molecule_id],
                         top_idx=np.asarray(idx, np.int32), top_f=np.asarray(scs, np.float32))
            res[('h_c1', qr.molecule_id)] = o
        mt['n_q_h_c1p'] = int(qk.molecule_id.isin(hc1p).sum())
        meta[k] = mt
        log('fold', k, mt, 'identity', idt)
    assert idt['n'] > 300 and idt['max_abs'] < 1e-5, ('identity: 割りの ranker の作り直し', idt)
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(dict(res=res, meta=meta, feats=feats, seeds=list(EH.SEEDS), rounds=rounds, p122=dict(hc1p=sorted(hc1p))),
                open(os.path.join(OUT, 'e1h.pkl'), 'wb'), protocol=4)
    # 記述: h_c1′ の正解の lib_max (列 0) と e1 の点・窓の 1 位の正解の率 (新旧、同じ問い)
    st = {}
    for nm, src in (('old', old['res']), ('new', res)):
        lm, top1, raw, nwin, pos = [], [], [], [], 0
        for m in sorted(keep):
            o = src.get(('h_c1', m))
            if o is None or 'pid' not in o:
                continue
            yy = np.asarray(o['y']).astype(bool)
            if not yy.any():
                continue
            pos += 1
            M = (rec[(m, 'c1')] if nm == 'old' else new[m])['M']
            lm.append(float(M[yy, 0].max())); raw.append(float(np.max(o['score'][yy])))
            top1.append(bool(yy[o['top_idx'][0]])); nwin.append(len(o['pid']))
        st[nm] = dict(n_pos=pos, truth_lib_max_q=q(lm), f_truth_lib_ge095=float(np.mean(np.asarray(lm) >= 0.95)), truth_e1_raw_q=q(raw),
                      top1_truth=float(np.mean(top1)), n_win_q=q(nwin))
    out = dict(identity_old_rows=idt, folds=meta, n_h_c1p=len(hc1p), n_with_rows=len(keep), h_c1p_rows=st,
               out=os.path.relpath(os.path.join(OUT, 'e1h.pkl'), PR))
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'e1h.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log(json.dumps(st, ensure_ascii=False))


if __name__ == '__main__':
    main()
