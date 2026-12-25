"""PROP-136 S3-3 の前の確かめ (21 人目、p128-k1b の型): 注入の器 (src/c128/inject.py の Injector) の identity のモード
(元の窓を SMILES の経路で計算 + 生成はそのまま、hinj_m --mode injid) の列が、S3-1 の pid の経路の窓 (hinj_m --mode window、同じ .venv_fwd)
と列ごとに一致するか。S3-3 の set のモードは同じ SMILES の経路で C の候補を計算するので、ここで一致すれば注入の列は窓の列 (= NB の経路) と同じ作り。
候補は (key, pool か生成か) で 1 対 1 に揃える。順位・差の列 (*_rank・*_gap 等) も窓の集合が同じなら一致する。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p136/injid_cmp.py ev1:c0of3 e180_400:c0of1 [ev1:c0of3:<injid の dir>:<窓の dir>]
21 人目の所見: EV1 の 15 問い中 6 問いで fz・fp_*・el_* が問いごと違った。窓どうしの回し直しでも同じ型で違う。原因 = engine.py の
merge_spectra の後の `max(set(adducts), key=adducts.count)` (付加イオンの数が同点のとき set の順 = PYTHONHASHSEED で選ぶ付加イオンが替わる)。
PYTHONHASHSEED を揃えた 2 本 (injid_h0・rr_h0) で確かめる
"""
import json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from ident_venv_cmp import align, fam_of  # noqa: E402

HF = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed/p136/hfeat_m')
COLS = [c[4:] for c in json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-rule-s3/columns.json')))['features'] if c.startswith('e1__')]
OUT = os.path.join(ROOT, 'experiments/evidence/p136-s3/injid_cmp.json')


def main(args):
    res = dict(prop='PROP-136', id='p136-s3-injid', rule='同じ値 = |差| ≤ 1e-5·max(1,|値|)。C の e1 の 126 列 (columns.json) と全 252 列', sets={})
    for a in args:
        s, ch, *dd = a.split(':')                     # set:chunk[:injid の dir:窓の dir]
        di, dw = dd if dd else (f'{s}_up1_e1w_injid_smoke', f'{s}_up1_e1w')
        I = pickle.load(open(os.path.join(HF, di, f'{ch}.pkl'), 'rb'))
        W = pickle.load(open(os.path.join(HF, dw, f'{ch}.pkl'), 'rb'))
        cols = W['meta']['cols']; assert I['meta']['cols'] == cols
        assert I['meta']['mode'] in ('injid', 'identity') and W['meta']['mode'] == 'identity'
        eq = np.zeros(len(cols)); tot = 0; nq = 0; nset_same = 0; only = [0, 0]; key_ne = 0
        diffq = {}
        for q, ri in I['rec'].items():
            rw = W['rec'][q]
            ia, ib, na, nb = align(ri['key'], ri['pid'], rw['key'], rw['pid'])
            nq += 1; nset_same += int(len(ia) == na == nb)
            only[0] += na - len(ia); only[1] += nb - len(ia)
            A, B = ri['M'][ia].astype(np.float64), rw['M'][ib].astype(np.float64)
            same = (np.abs(A - B) <= 1e-5 * np.maximum(1, np.abs(B))) | (np.isnan(A) & np.isnan(B))
            eq += same.sum(0); tot += len(ia)
            bad = [cols[j] for j in np.flatnonzero(~same.all(0)) if cols[j] in COLS]
            if bad:
                diffq[q] = bad[:12]
        rate = eq / max(tot, 1)
        e1 = {c: round(float(rate[cols.index(c)]), 5) for c in COLS}
        o = dict(n_q=nq, n_rows=int(tot), set_same_q=nset_same, only_inj=only[0], only_win=only[1],
                 e1_cols_all_equal=f'{sum(v == 1 for v in e1.values())}/{len(e1)}', all_cols_all_equal=f'{int((rate == 1).sum())}/{len(cols)}',
                 e1_cols_lt_0999={c: v for c, v in e1.items() if v < 0.999},
                 e1_cols_lt_1_by_fam={f: sorted(c for c, v in e1.items() if v < 1 and fam_of(c) == f) for f in sorted(set(map(fam_of, COLS)))},
                 inj_stats=I['meta'].get('inj_stats'), q_with_diff=len(diffq), diff_examples=dict(list(diffq.items())[:5]))
        res['sets'][a] = o
        print('[p136 injid]', s, json.dumps({k: v for k, v in o.items() if k not in ('diff_examples',)}, ensure_ascii=False), flush=True)
    json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False)
    print('[p136 injid] 書いた', OUT)


if __name__ == '__main__':
    main(sys.argv[1:])
