"""PROP-128 段 1 H1 の残り・K2 の一部 (.venv、CPU、数十秒): H の器の出力 (hfeat/h/c*of*.pkl) を候補の表・queries_v1 と突き合わせる。

(a) 行の対応: rec[qid] の行 = 候補の表の行のうち ok の行 (順も同じ)。rec の key (注入の score_key) と表の key が違う行の数 (論点 4)
(b) 正解の行 (表の mkey ∈ queries_v1 の truth_keys、casmi.metric の key): class (h = 2・h_c1 = 1) ごとに
    正解の行のある問いの数・train_sid ≥ 0 の数・lib_max > 0 / lib_hit > 0 の数 (h_c1″ は library に居るので引けるはず、h は全部隠すので 0 のはず = K2)
(c) 部品の meta: 全 chunk の parts が H・J 抜きの版 (own_d_sha d958e250) であること (assert)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p128_h1rest.py [--dir h] [--out <json>]
"""
import argparse, glob, json, os, pickle
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
HJ_OWN_D_SHA = 'd958e2508d408a3f3680afbbb66cc4b1180a5fd21d355163428ece031ade62bc'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', default='h'); ap.add_argument('--out', default='')
    a = ap.parse_args()
    fs = sorted(glob.glob(os.path.join(PR, 'p128/hfeat', a.dir, 'c*of*.pkl')))
    assert fs, a.dir
    REC, metas = {}, []
    for f in fs:
        d = pickle.load(open(f, 'rb'))
        assert d['meta']['parts'].get('own_d_sha') == HJ_OWN_D_SHA, (f, d['meta']['parts'])
        assert not set(REC) & set(d['rec']), f
        REC.update(d['rec']); metas.append(d['meta'])
    cols = metas[0]['cols']; ci = {c: i for i, c in enumerate(cols)}
    CT = pd.read_parquet(os.path.join(PR, 'p128/cands/h.parquet')); CT['molecule_id'] = CT.molecule_id.astype(str)
    Q = pd.read_parquet(os.path.join(PR, 'p103/s2/queries_v1.parquet')); Q = Q[Q.panel == 'h']
    TK = {str(m): set(t) for m, t in zip(Q.molecule_id, Q.truth_keys)}
    out = dict(dir=a.dir, chunks=len(fs), qids=len(REC), cnt=[m['cnt'] for m in metas])
    keydiff = rowbad = 0
    by = {}
    for q, g in CT.groupby('molecule_id', sort=False):
        if q not in REC:
            continue
        r = REC[q]; ok = np.asarray(r['ok'], bool)
        assert len(ok) == len(g), (q, '表の行と ok の長さ')
        gk = g[ok]
        if len(gk) != len(r['key']):
            rowbad += 1; continue
        keydiff += int((gk.key.values != np.asarray(r['key'])).sum())
        lane, mid = q.split(':', 1)
        t = np.isin(gk.mkey.values, list(TK[mid]))
        b = by.setdefault(lane, dict(qids=0, truth_q=0, truth_rows=0, truth_sid=0, truth_libmax=0, truth_libhit=0, truth_dropped_by_ok=0))
        b['qids'] += 1
        b['truth_dropped_by_ok'] += int(np.isin(g[~ok].mkey.values, list(TK[mid])).sum())
        if t.any():
            M = r['M'][t]
            b['truth_q'] += 1; b['truth_rows'] += int(t.sum())
            b['truth_sid'] += int((np.asarray(r['train_sid'])[t] >= 0).sum())
            b['truth_libmax'] += int((np.nan_to_num(M[:, ci['lib_max']]) > 0).sum())
            b['truth_libhit'] += int((np.nan_to_num(M[:, ci['lib_hit']]) > 0).sum())
    out.update(missing_qids=int(CT.molecule_id.nunique() - len(REC)), row_mismatch_q=rowbad, score_key_ne_table_key=keydiff, by_class=by)
    print(json.dumps(out, ensure_ascii=False))
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
