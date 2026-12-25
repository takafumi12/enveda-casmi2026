"""PROP-103 段 2: engine 1 の eval 出力 (p100_rows.py の c*of*.pkl) を 2 つ並べて比べる (I0 の identity・P1 の候補の変わり方)。

--a (腕) と --b (基準、既定 = PROP-100 の data/processed/p100/eval/own) の同じ panel の group (molecule, class) ごとに:
  候補の key の列が一致 / key の集合が一致 / M (cols の全列) の最大絶対差 (key の列が一致する group だけ) / lib_max の差 / 列ごとの差の数
--rec-ok: pool の rec_ok.npy を渡すと、腕の候補のうち rec_ok == 0 の pool 行 (fragnet の record 失敗) に当たる候補の数を数える
出力: --out の json (evidence)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s2_e1cmp.py --a data/processed/p103/s2/e1/i0/eval/own --panels mb116 --out ...
"""
import argparse, glob, json, os, pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); WT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(WT, 'data'))


def load(d):
    fs = sorted(glob.glob(os.path.join(d, 'c*of*.pkl')))
    assert fs, d
    rec, cols = {}, None
    for f in fs:
        x = pickle.load(open(f, 'rb'))
        assert cols is None or cols == x['meta']['cols']
        cols = x['meta']['cols']
        rec.update(x['rec'])
    return rec, cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', default=os.path.join(MAIN, 'processed/p100/eval/own'))
    ap.add_argument('--panels', default='e180_400,mb116,jnp_c1')
    ap.add_argument('--rec-ok', default='')
    ap.add_argument('--partial', action='store_true', help='腕の group が基準の一部でもよい (smoke)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rok = np.load(a.rec_ok) if a.rec_ok else None
    out = dict(a=a.a, b=a.b, panels={})
    for p in a.panels.split(','):
        RA, ca = load(os.path.join(a.a, p)); RB, cb = load(os.path.join(a.b, p))
        assert ca == cb, 'cols が違う'
        if not a.partial:
            assert set(RA) == set(RB), (p, len(set(RA) ^ set(RB)))
        ks = sorted(set(RA) & set(RB))
        assert ks, p
        n_seq = n_set = n_top1 = 0
        mx, col_diff, lm = 0.0, np.zeros(len(ca), np.int64), 0.0
        n_cand_a = n_cand_b = n_rok0 = g_rok0 = 0
        for k in ks:
            ra, rb = RA[k], RB[k]
            n_cand_a += len(ra['key']); n_cand_b += len(rb['key'])
            lm = max(lm, abs(ra['lib_max'] - rb['lib_max']))
            if ra['key'][:1] == rb['key'][:1]:
                n_top1 += 1
            if set(ra['key']) == set(rb['key']):
                n_set += 1
            if list(ra['key']) == list(rb['key']):
                n_seq += 1
                d = np.abs(ra['M'].astype(np.float64) - rb['M'].astype(np.float64))
                d[np.isnan(d)] = 0.0
                mx = max(mx, float(d.max()) if d.size else 0.0)
                col_diff += (d > 1e-5).any(0)
            if rok is not None:
                pid = np.asarray(ra['pid']); pid = pid[pid >= 0]
                z = int((rok[pid] == 0).sum())
                n_rok0 += z; g_rok0 += int(z > 0)
        o = dict(n_groups=len(ks), key_seq_same=n_seq, key_set_same=n_set, first_key_same=n_top1, M_maxabs_on_seq_same=mx,
                 cols_with_diff_gt_1e5={ca[i]: int(c) for i, c in enumerate(col_diff) if c}, lib_max_maxabs=lm,
                 n_cand_a=n_cand_a, n_cand_b=n_cand_b,
                 lib_max_pos_a=sum(RA[k]['lib_max'] > 0 for k in ks), lib_max_pos_b=sum(RB[k]['lib_max'] > 0 for k in ks))
        if rok is not None:
            o.update(cand_rec_ok0=n_rok0, groups_with_rec_ok0=g_rok0)
        out['panels'][p] = o
        print(p, json.dumps(o, ensure_ascii=False), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
