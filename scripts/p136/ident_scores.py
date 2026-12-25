"""PROP-136 S3-3 の前の確かめ (20 人目): ident_ties の「点の逆転 198/400」は本当に窓の特徴の違いか。
ident_ties は NB の list の並びが我々の点で非増加かを見たが、NB の cell 17 は知名度の並べ替えで「生成の候補は枠を保つ」ので、
生成の候補をまたぐ対は特徴が同じでも逆転に見える。ここでは NB が保存した BASE (lists_c12.pkl の scs = 知名度の後の点 f) と
我々の f を key ごとに直接比べ、(a) 上位 60 の集合が同じ問いで |f の差| の最大、(b) pool の候補だけの並びの逆転、(c) 違いの大きさの分布を出す。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p136/ident_scores.py
"""
import json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import e1_up1_m as EM  # noqa: E402


def main():
    import p111_score as SC
    from p100_score import order_list
    pop = SC.pop_v1()
    R, cols, metas = EM.recs('venv_p136/e180_400_ident_s')
    rk = EM.ranker(EM.RK_S)
    B = pickle.load(open(os.path.join(EM.P136, 'smoke_a/e180_400/kroot/kaggle/working/p121/lists_c12.pkl'), 'rb'))['BASE']
    res = dict(n=0, same_list=0, same_set=0, diff_set=0, pool_inv=0, gen_only_inv=0)
    dmax_same, dmax_all, ex = [], [], []
    for q, (_, ks, pid, M, smi) in R.items():
        nb = B.get(q)
        if not nb or not len(nb[1]) or not len(ks):
            continue
        res['n'] += 1
        nkeys, nscs, nforms = nb[1], nb[3], nb[4]
        s = np.asarray(EM.predict(M, cols, rk), np.float64)
        idx, scs, forms = order_list(s, dict(key=ks, formula=[''] * len(ks), pid=pid), pop)
        ours = [ks[j] for j in idx]; f_o = dict(zip(ours, scs)); f_n = dict(zip(nkeys, nscs))
        gen_n = {k for k, fm in zip(nkeys, nforms) if fm.endswith('|gen')}
        if ours == list(nkeys):
            res['same_list'] += 1
        if set(ours) == set(nkeys):
            res['same_set'] += 1
            d = max(abs(f_o[k] - f_n[k]) for k in nkeys)
            dmax_same.append(d)
            if d > 1e-4 and len(ex) < 8:
                k = max(nkeys, key=lambda k: abs(f_o[k] - f_n[k]))
                ex.append(dict(q=q, key=k, f_nb=round(f_n[k], 6), f_ours=round(f_o[k], 6), gen=k in gen_n, n=len(nkeys)))
        else:
            res['diff_set'] += 1
        com = [k for k in nkeys if k in f_o]
        dmax_all.append(max(abs(f_o[k] - f_n[k]) for k in com) if com else np.nan)
        pool = [k for k in nkeys if k not in gen_n and k in f_o]
        v = np.array([f_o[k] for k in pool])
        if len(v) > 1 and (np.maximum(0, v[1:] - v[:-1]) > 1e-9).any():
            res['pool_inv'] += 1
        elif ours != list(nkeys):
            res['gen_only_inv'] += 1
    q = lambda a: [float(x) for x in np.nanquantile(a, [0, .5, .9, .99, 1])] if len(a) else None
    res['dmax_same_set_q'] = q(dmax_same)
    res['n_same_set_d_gt_1e-4'] = int(np.sum(np.asarray(dmax_same) > 1e-4))
    res['dmax_all_q'] = q(dmax_all)
    res['examples'] = ex
    res['reading'] = ('f は知名度の後の点 (top-60 の z + 0.15·pop)。same_set で |f の差| が 1e-6 程度なら特徴・点は NB と同じ。'
                      'pool_inv = pool の候補だけで見ても NB の並びが我々の f で逆転する問い (生成の枠の保持では説明できない)')
    out = os.path.join(ROOT, 'experiments/evidence/p136-s3/ident_scores.json')
    json.dump(res, open(out, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
