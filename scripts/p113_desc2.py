"""PROP-113 段階 ③ の記述 (線にしない、A を読んだ後): XEnc (seed 0) の誤りが ranker の順と相関するのか、
単に「上位の異性体ほど正解に似ていて難しい」のかを分ける。

- 対 = p113_g0 stage_desc と同じ (base の c19 の後の群、正解 vs 群の他の構造を key ごとに 1 本、群の中の順 j = 0 が最上位)
- 各対に Tanimoto (Morgan r2・2048 bit、stereo 無し) を付け、Tanimoto の 4 分位の bin の中で「最上位 (j = 0)」と「残り」の acc を比べる
  (似ていることで説明できるなら bin の中で差が消える)。残りは群の中の順 (j = 1, 2, 3-4, 5+) でも
- 得の側・害の側を分けて。分子ごとの平均でなく対の平均 (bin の中の数が小さいので塊の bootstrap は分子の塊で)
出力: experiments/evidence/p113-g0/g0_desc2_s0.json
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p113_desc2.py [main|featagree|pointrank] [tag]
  main s0fp32 → g0_desc2_s0fp32.json (+ data/processed/p113/g0/s0fp32/pairs_desc2.parquet)、pointrank s0fp32: 既存の点を同じ対で最上位 / 残り
  featagree: e1 の事象の対で XS と既存の点の正誤の一致 (fp32 の XS) → g0_featagree_s0fp32.json
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p113_g0 as G  # noqa: E402
CM = G.CM


def _fp(s):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048, useChirality=False).ToBitString()


def strat_diff(x, nb=500):
    """Tanimoto の bin (tbin) を層にした (最上位 − 残り) の acc の差 (最上位の数で重み)、兄弟の塊の bootstrap"""
    def strat(y0):
        diffs = []
        for b in range(4):
            y = y0[y0.tbin == b]
            if y.top.sum() >= 5 and (~y.top).sum() >= 5:
                diffs.append((int(y.top.sum()), float(y[y.top].acc.mean() - y[~y.top].acc.mean())))
        tw = sum(n for n, _ in diffs)
        return sum(n * d for n, d in diffs) / tw if tw else np.nan
    pt = strat(x)
    u = x.cl.unique(); byc = {c: g for c, g in x.groupby('cl')}
    rng = np.random.default_rng(113)
    bs = [strat(pd.concat([byc[c] for c in rng.choice(u, len(u))], ignore_index=True)) for _ in range(nb)]
    return dict(mean=round(pt, 4), lo=round(float(np.nanpercentile(bs, 2.5)), 4), hi=round(float(np.nanpercentile(bs, 97.5)), 4), nb=nb)


def point_rank(tag='s0fp32'):
    """R1 (考察レビュー): 同じ c19 の群の対で、既存の点 (GL・GL2・ICE・FN = fragnet__fn_score) の acc を最上位 / 残り・Tanimoto の bin で。
    XS と同じ対 (その点が両方に付いた対) で並べる。最上位で ICE も落ちるなら「最上位の対は誰にも難しい」、ICE が保つなら XS 固有"""
    import info_isodisc as II
    D = pd.read_parquet(os.path.join(G.G0, tag, 'pairs_desc2.parquet'))
    qs = np.quantile(D.tani, [0.25, 0.5, 0.75]); D['tbin'] = np.digitize(D.tani, qs)
    sc = II.scores_from_runs('base', ['mm2a_0', 'mm2a_1', 'mm2a_2'])
    _, fn = II.feats(os.path.join(G.CM.PR, 'p111/e1/dprime/mm2a/kroot/kaggle/working/p111_feats.pkl'))
    sc['FN'] = fn
    out = dict(tag=tag, note='記述 (A を読んだ後、考察レビュー R1)。対 = p113_desc2 main と同じ (c19 の後の群)、点が正解・相手の両方に有限の対だけ。FN = fragnet__fn_score (e1 の ranker の入力)')
    for p, d in sc.items():
        v = lambda m, s: (d.get(m) or {}).get(s)
        a = np.array([v(m, t) for m, t in zip(D.molecule_id, D.ts)], dtype=object)
        b = np.array([v(m, q) for m, q in zip(D.molecule_id, D.q)], dtype=object)
        ok = np.array([x is not None and y is not None and np.isfinite(x) and np.isfinite(y) for x, y in zip(a, b)])
        x = D[ok].copy(); x['pacc'] = [G.cmp(i, j) for i, j in zip(a[ok], b[ok])]
        o = {}
        for sd in ('gain', 'harm'):
            y = x[x.side == sd]
            if y.top.sum() < 10:
                o[sd] = dict(n_top=int(y.top.sum())); continue
            yp = y.assign(acc=y.pacc)
            o[sd] = dict(n_top=int(y.top.sum()), n_rest=int((~y.top).sum()),
                         point_top=round(float(y[y.top].pacc.mean()), 4), point_rest=round(float(y[~y.top].pacc.mean()), 4),
                         xs_top=round(float(y[y.top].acc.mean()), 4), xs_rest=round(float(y[~y.top].acc.mean()), 4),
                         point_within_bin=strat_diff(yp, 300), xs_within_bin=strat_diff(y, 300),
                         point_ties_top=int((y[y.top].pacc == 0.5).sum()))
        out[p] = o
    fn_ = os.path.join(G.OUT_EV, f'g0_pointrank_{tag}.json')
    json.dump(out, open(fn_, 'w'), ensure_ascii=False, indent=1)
    print('[p113 pointrank]', json.dumps(out, ensure_ascii=False), flush=True)


def main(tag='s0'):
    from rdkit import DataStructs
    X = pd.read_parquet(os.path.join(G.G0, tag, 'xs_mm2a.parquet'))
    XS = {(a, b): v for a, b, v in zip(X.spec_mid, X.smiles, X['xs'])}
    cl = G.clusters()
    rec, side, keys = G.c19recs()
    allS = sorted({s for v in rec.values() for s in v[1]})
    F = G.pmap(G._formula, allS)
    rows = []
    for m, (fin, fout, br) in rec.items():
        sd = side[m]
        if sd not in ('gain', 'harm'):
            continue
        kk = keys[m]; tk = kk['tk']
        ts = [q for q in fout if kk['K'].get(q) == tk][0]
        mem = {}
        for q in fout:
            if F[q] == F[ts] and kk['K'].get(q) != tk and kk['K'].get(q) is not None:
                mem.setdefault(kk['K'][q], q)
        for j, (k, q) in enumerate(mem.items()):
            rows.append(dict(molecule_id=m, side=sd, j=j, ts=ts, q=q, acc=G.cmp(XS[(m, ts)], XS[(m, q)]), cl=cl[m]))
    D = pd.DataFrame(rows)
    assert len(D) > 0
    FP = G.pmap(_fp, sorted(set(D.ts) | set(D.q)))
    bad = [s for s, v in FP.items() if v is None]
    assert not bad, bad[:3]
    bv = {s: DataStructs.CreateFromBitString(v) for s, v in FP.items()}
    D['tani'] = [DataStructs.TanimotoSimilarity(bv[a], bv[b]) for a, b in zip(D.ts, D.q)]
    D['top'] = D.j == 0
    D.to_parquet(os.path.join(G.G0, tag, 'pairs_desc2.parquet'), index=False)
    out = dict(tag=tag, note='記述 (A を読んだ後)。対の平均、CI は分子の塊 (兄弟の塊) の bootstrap。top = base の c19 の後の群で正解を除いた最上位',
               n_pairs=int(len(D)))
    qs = np.quantile(D.tani, [0.25, 0.5, 0.75]).round(4).tolist()
    out['tani_quartiles'] = qs
    D['tbin'] = np.digitize(D.tani, qs)
    for sd in ('gain', 'harm'):
        x = D[D.side == sd]
        o = dict(tani_top_median=round(float(x[x.top].tani.median()), 4), tani_rest_median=round(float(x[~x.top].tani.median()), 4))
        for b in range(4):
            y = x[x.tbin == b]
            o[f'bin{b}'] = dict(top=G.boot(y[y.top].acc, y[y.top].cl) if y.top.sum() >= 5 else None,
                                rest=G.boot(y[~y.top].acc, y[~y.top].cl) if (~y.top).sum() >= 5 else None)
        # Tanimoto の bin で重みを揃えた残りの acc (top の bin 分布に合わせる)
        w = x[x.top].tbin.value_counts(normalize=True)
        r = x[~x.top].groupby('tbin').acc.mean()
        o['rest_reweighted_to_top_tani'] = round(float(sum(w.get(b, 0) * r.get(b, np.nan) for b in w.index)), 4)
        o['top_acc'] = round(float(x[x.top].acc.mean()), 4)
        o['rest_acc'] = round(float(x[~x.top].acc.mean()), 4)
        jb = pd.cut(x.j, [-1, 0, 1, 2, 4, 1e9], labels=['1st', '2nd', '3rd', '4-5th', '6th+'])
        o['by_rank'] = {str(k): G.boot(y.acc, y.cl) for k, y in x.groupby(jb, observed=True) if len(y) >= 5}
        # 対ごとの logistic でなく、Tanimoto の bin を層にした top − rest の差 (Mantel-Haenszel 型の重み = top の数)
        o['top_minus_rest_within_tani_bin'] = strat_diff(x)
        out[sd] = o
    os.makedirs(G.OUT_EV, exist_ok=True)
    fn = os.path.join(G.OUT_EV, f'g0_desc2_{tag}.json')  # noqa
    json.dump(out, open(fn, 'w'), ensure_ascii=False, indent=1)
    print('[p113 desc2]', json.dumps(out, ensure_ascii=False), flush=True)


def feat_agree(tag='s0fp32'):
    """e1 の事象の対で、XS の正誤と既存の点 (GL・ICE・FG・FN・GL2) の正誤の一致 (両方が同点でない対) と phi。
    事象は e1 の ranker が負けた対なので、e1 に入っていない点 (GL・ICE は c19 で使う) は選別で下がらない"""
    E = pd.read_parquet(os.path.join(G.G0, tag, 'events_acc.parquet'))
    e1 = E[E.stage == 'e1']
    out = dict(tag=tag, note='記述 (A を読んだ後)。e1 の事象 353 の対')
    for c in ('GL', 'GL2', 'ICE', 'FG', 'FN'):
        x = e1[np.isfinite(e1[c + '_t']) & np.isfinite(e1[c + '_i'])]
        s = np.array([G.cmp(a, b) for a, b in zip(x[c + '_t'], x[c + '_i'])]); xs = x.acc.values
        d = (s != 0.5) & (xs != 0.5)
        out[c] = dict(n=int(len(x)), acc_feat=round(float(s.mean()), 4), acc_xs=round(float(xs.mean()), 4), ties_feat=int((s == 0.5).sum()),
                      agree=round(float(np.mean((s[d] == 1) == (xs[d] == 1))), 4), phi=round(float(np.corrcoef(s[d], xs[d])[0, 1]), 4))
    fn = os.path.join(G.OUT_EV, f'g0_featagree_{tag}.json')
    json.dump(out, open(fn, 'w'), ensure_ascii=False, indent=1)
    print('[p113 featagree]', json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'main'
    tg = sys.argv[2] if len(sys.argv) > 2 else None
    if cmd == 'featagree':
        feat_agree(tg or 's0fp32')
    elif cmd == 'pointrank':
        point_rank(tg or 's0fp32')
    else:
        main(tg or 's0')
