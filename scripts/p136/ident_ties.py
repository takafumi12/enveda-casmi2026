"""PROP-136 S3-1 の identity control の落とし穴 (1) の確かめ: hinj_m --ident s の list と NB (smoke_a の e180_400 の base_keys.pkl) の
2 位以下の違い (list 全体の一致 199/400) は、点の同点の並び (入力の行の順) だけか、点そのもの (= 窓の特徴) が違うのか。
我々の窓で R_s の ranker の点を作り、order_list の並べの点 (z + 0.15·知名度) で NB の list の各 key を引き、
NB の並びが我々の点で非増加か (同点の入れ替えだけか) を分子ごとに見る。点が逆転する対があれば特徴が違う = C の列の注入に効く経路の疑い。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p136/ident_ties.py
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
    bk = pickle.load(open(os.path.join(EM.P136, 'smoke_a/e180_400/kroot/kaggle/working/p121/base_keys.pkl'), 'rb'))
    res = dict(n=0, same=0, diff_tie_only=0, diff_score_inverted=0, diff_set=0, inv_examples=[], max_inv=[])
    for q, (_, ks, pid, M, smi) in R.items():
        a = bk.get(q) or []
        if not a or not len(ks):
            continue
        s = np.asarray(EM.predict(M, cols, rk), np.float64)
        idx, scs, _ = order_list(s, dict(key=ks, formula=[''] * len(ks), pid=pid), pop)
        ours = [ks[j] for j in idx]; sc = dict(zip(ours, [float(x) for x in scs]))
        res['n'] += 1
        if ours == a:
            res['same'] += 1; continue
        if set(ours) != set(a):
            res['diff_set'] += 1
        common = [k for k in a if k in sc]
        v = np.array([sc[k] for k in common])
        inv = np.maximum(0, v[1:] - v[:-1])        # NB の並びで後ろの key の点が前より高い分
        if (inv > 1e-9).any():
            res['diff_score_inverted'] += 1
            res['max_inv'].append(float(inv.max()))
            if len(res['inv_examples']) < 5:
                i = int(np.argmax(inv))
                res['inv_examples'].append(dict(q=q, pos=i + 1, s_prev=round(float(v[i]), 6), s_next=round(float(v[i + 1]), 6)))
        else:
            res['diff_tie_only'] += 1
    mi = res.pop('max_inv')
    res['max_inv_q'] = [float(x) for x in np.quantile(mi, [0, .5, .9, 1])] if mi else None
    res['reading'] = ('diff_tie_only = NB の並びが我々の点で非増加 (同点の入れ替えだけ、特徴は同じ)。diff_score_inverted = 点の逆転あり '
                      '(窓の特徴か点が NB と違う)。diff_set は上位 60 の集合が違う分子 (逆転の数と重なりうる)')
    out = os.path.join(ROOT, 'experiments/evidence/p136-s3/ident_ties.json')
    json.dump(res, open(out, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
