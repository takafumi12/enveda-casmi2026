"""PROP-129 起案の安い検査 (p129-g0、止める線にしない・集計だけ。J-c1np・J-c1x は開かない)。

(a) H の OOF (学習の問いの 5 割りの交差当てはめ = judge でない) の δ の 1-2 位の決定の対 (片方だけ正解) で、
    C 自身の raw の差に「族の 1 位の数の差」を足した logistic (問いの crc32 % 5 の交差) の AUC が上がるか。
    族の定義は PROP-129 §2.3 (nolib = FP (e1__fz)・断片 (e1__fr_int と fragnet の fn_score の順位の良い方)・
    順方向 (gl_mrank と ice_mrank の良い方)。all = nolib + 照合 (e1__lib_max > 0)・類縁 (e1__ap > 0))。
(b) 9 lane (judge として既に開いている) のまとめた δ の 1-2 位の決定の対で、2 候補が同じ分子式か・Tanimoto
    (Morgan r2 2048、stereo 除去) と、nolib の族の分子内の順位どうしの Spearman (票が言い換えか)。

  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p129_g0.py
出力: experiments/evidence/p129-g0/g0.json (集計値だけ、分子 id を含まない)
"""
import json
import os
import pickle
import zlib

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, 'data', 'processed', 'p128')
OUT = os.path.join(ROOT, 'experiments', 'evidence', 'p129-g0', 'g0.json')
FAM_SC = {'fp': 'e1__fz', 'fr': 'e1__fr_int', 'fn': 'e1__fragnet__fn_score'}   # part_b の列ごとの相関 (族をまとめる根拠)


def rk_desc(g, c):
    v = g[c].where(g[c] > 0) if c in ('e1__lib_max', 'e1__ap') else g[c]   # 照合・類縁の 0 は欠け
    return v.rank(ascending=False, method='min')


def fam_ranks(g):
    """§2.3 の族の順位 (1 つの式): 族の点の列ごとに分子内の順位 (降順 method min、欠けは NaN) → 族の中の列の順位の小さい方 →
    その値で付け直した順位 (method min)。1 列の族は付け直しても同じ。frag = fr と fn、fwd = gl と ice (どちらも点が大きいほど良い)"""
    R = pd.DataFrame(index=g.index)
    for fam, cs in (('fp', ['e1__fz']), ('frag', ['e1__fr_int', 'e1__fragnet__fn_score']), ('fwd', ['gl', 'ice'])):
        m = np.fmin.reduce([rk_desc(g, c).values for c in cs]) if len(cs) > 1 else rk_desc(g, cs[0]).values
        R[fam] = pd.Series(m, index=g.index).rank(method='min')
    return R


LEAD = {'A': 'A_a', 'fz': 'e1__fz', 'fr': 'e1__fr_int', 'fn': 'e1__fragnet__fn_score', 'gl': 'gl', 'ice': 'ice'}


def lead(g, c):
    """R2 (案 A、レビュー R5): 分子の 1 位の行だけ「1 位 − 2 位」、他の行は NaN (既存の gap と重ならない)"""
    v = g[c]
    out = pd.Series(np.nan, index=g.index)
    fin = v.dropna()
    if len(fin) >= 2:
        srt = fin.sort_values(ascending=False)
        out[srt.index[0]] = srt.iloc[0] - srt.iloc[1]
    return out


def part_a():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    o = pickle.load(open(os.path.join(B, 'fit', 'oof.pkl'), 'rb'))
    cols = ['molecule_id', 'key', 'y', 'e1_rank', 'A_a', 'e1__fz', 'e1__fr_int', 'e1__fragnet__fn_score', 'gl', 'ice',
            'gl_mrank', 'e1__lib_max', 'e1__ap']
    X = pd.concat([pd.read_parquet(os.path.join(B, 'feat', f'{n}.parquet'), columns=cols) for n in ('h', 'h_c1')], ignore_index=True)
    q = pd.Series(np.asarray(o['qid'], dtype=object))
    assert len(X) == len(q) and (q.str.split(':', n=1).str[1].values == X.molecule_id.astype(str).values).all()
    X['qid'] = q.values
    X = X[o['base']].copy()
    X['s'] = np.mean([o['oof']['delta'][sd][0][o['base']] for sd in o['oof']['delta']], 0)
    X['r'] = np.mean([o['oof']['delta'][sd][1][o['base']] for sd in o['oof']['delta']], 0)
    assert X.s.notna().all() and X.qid.nunique() == 1143
    # gl の向きの確かめ: gl_mrank = 1 の行は gl が分子の最大
    chk = X[X.gl_mrank == 1]
    assert (chk.gl.values >= X.loc[chk.index].groupby(chk.qid).gl.transform('max').values - 1e-6).all()
    rows = []
    for qid, g in X.groupby('qid', sort=False):
        if len(g) < 2 or g.y.sum() != 1:
            continue
        R = fam_ranks(g)
        Ra = R.assign(lib=rk_desc(g, 'e1__lib_max'), ap=rk_desc(g, 'e1__ap'))
        L = pd.DataFrame({k: lead(g, c) for k, c in LEAD.items()}).fillna(0.0)
        gg = g.assign(n_nolib=(R == 1).sum(axis=1), n_all=(Ra == 1).sum(axis=1)).join(L.add_prefix('ld_')).sort_values('s', ascending=False)
        t1, t2 = gg.iloc[0], gg.iloc[1]
        if int(t1.y) + int(t2.y) != 1:
            continue
        tr = g[g.y == 1].iloc[0]
        lay = 'C1' if not qid.startswith('h:') else ('C2a' if pd.notna(tr.e1_rank) else 'C2b')
        d = dict(qid=qid, layer=lay, second_true=int(t2.y), d_raw=t2.r - t1.r,
                 d_nolib=t2.n_nolib - t1.n_nolib, d_all=t2.n_all - t1.n_all)
        d.update({f'd_ld_{k}': t2[f'ld_{k}'] - t1[f'ld_{k}'] for k in LEAD})
        rows.append(d)
    P = pd.DataFrame(rows)
    P['f'] = P.qid.map(lambda x: zlib.crc32(x.encode()) % 5)
    LD = [f'd_ld_{k}' for k in LEAD]
    specs = (('raw', ['d_raw']), ('raw+nolib', ['d_raw', 'd_nolib']), ('raw+all', ['d_raw', 'd_all']),
             ('raw+lead', ['d_raw', *LD]), ('raw+nolib+lead', ['d_raw', 'd_nolib', *LD]), ('nolib', ['d_nolib']), ('all', ['d_all']))
    out = dict(n_pairs=int(len(P)), pairs=P.groupby('layer').second_true.agg(['size', 'sum']).astype(int).to_dict(),
               family_rule='族の順位 = 列の順位の小さい方で付け直し (frag・fwd 同じ式)、lead = 1 位の行だけ 1 位 − 2 位 (他 0 で対の差)',
               pooled={}, per_layer={}, per_layer_delta_vs_raw={})

    def xfit(D, fs):
        p = np.zeros(len(D))
        for k in range(5):
            trm, tem = (D.f != k).values, (D.f == k).values
            m = LogisticRegression(C=1.0, max_iter=1000).fit(D.loc[trm, fs], D.loc[trm, 'second_true'])
            p[tem] = m.predict_proba(D.loc[tem, fs])[:, 1]
        return p
    # 層をまたいで 1 つの係数 (起案の版、参照)
    for name, fs in specs:
        p = xfit(P, fs)
        a = {ly: round(float(roc_auc_score(G.second_true, p[G.index])), 3) for ly, G in P.groupby('layer')}
        a['all'] = round(float(roc_auc_score(P.second_true, p)), 3)
        out['pooled'][name] = a
    # 層ごとに当てた logistic (レビュー B3) と、raw に対する ΔAUC の対の bootstrap 2,000 回 (1 問い 1 対 = 問いの塊)
    rng = np.random.default_rng(129)
    for ly, D in P.groupby('layer'):
        D = D.reset_index(drop=True)
        preds = {name: xfit(D, fs) for name, fs in specs}
        y = D.second_true.values
        out['per_layer'][ly] = {name: round(float(roc_auc_score(y, p)), 3) for name, p in preds.items()}
        idx = [rng.integers(0, len(D), len(D)) for _ in range(2000)]
        idx = [i for i in idx if 0 < y[i].sum() < len(i)]
        dd = {}
        for name in ('raw+nolib', 'raw+all', 'raw+lead', 'raw+nolib+lead'):
            pt = roc_auc_score(y, preds[name]) - roc_auc_score(y, preds['raw'])
            bs = [roc_auc_score(y[i], preds[name][i]) - roc_auc_score(y[i], preds['raw'][i]) for i in idx]
            dd[name] = dict(d=round(float(pt), 3), ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)])
        out['per_layer_delta_vs_raw'][ly] = dd
    return out


def part_b():
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fp(s):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return gen.GetFingerprint(m)
    cells = {'C1_mm2a': ['mm2a_0', 'mm2a_1', 'mm2a_2'], 'C1_jnp': ['jnp_c1'], 'C2a_mb32': ['mb32'],
             'C2b': ['e180_400', 'rest_0', 'rest_1', 'rest_2']}
    out = {}
    for cell, lanes in cells.items():
        rows, sp, nrow = [], [], []
        for ln in lanes:
            r = pd.read_parquet(os.path.join(B, 'c0', 'ref', f'{ln}.parquet'), columns=['molecule_id', 'key', 's'])
            f = pd.read_parquet(os.path.join(B, 'feat', f'{ln}.parquet'),
                                columns=['molecule_id', 'key', 'smiles', 'formula', 'y', 'gl_mrank', 'ice_mrank', *FAM_SC.values()])
            d = r.merge(f, on=['molecule_id', 'key'], how='inner')
            assert len(d) == len(r), (ln, len(d), len(r))
            for _, g in d.groupby('molecule_id', sort=False):
                nrow.append(len(g))
                g = g.sort_values('s', ascending=False)
                R = pd.DataFrame({k: g[c].rank(ascending=False, method='min') for k, c in FAM_SC.items()})
                R['fwd'] = np.fmin(g.gl_mrank, g.ice_mrank).rank(method='min')
                if len(g) >= 5:
                    c = R.corr(method='spearman').values
                    sp.append(c[np.triu_indices(4, 1)])
                if len(g) < 2:
                    continue
                t1, t2 = g.iloc[0], g.iloc[1]
                if int(t1.y) + int(t2.y) != 1:
                    continue
                a, b = fp(t1.smiles), fp(t2.smiles)
                tan = DataStructs.TanimotoSimilarity(a, b) if a is not None and b is not None else np.nan
                rows.append(dict(second_true=int(t2.y), same_formula=bool(t1.formula == t2.formula), tan=tan))
        P, S = pd.DataFrame(rows), np.array(sp)
        out[cell] = dict(n_mol=len(nrow), rows_median=float(np.median(nrow)), n_pairs=int(len(P)), second_true=int(P.second_true.sum()),
                         same_formula=round(float(P.same_formula.mean()), 3), tan_median=round(float(P.tan.median()), 3),
                         tan_ge08=round(float((P.tan >= 0.8).mean()), 3),
                         spearman_median=dict(zip(['fp-fr', 'fp-fn', 'fp-fwd', 'fr-fn', 'fr-fwd', 'fn-fwd'],
                                                  [round(float(x), 3) for x in np.nanmedian(S, 0)])))
    return out


def part_c():
    """(c) まとめた δ の 8 本 (c0/models、木 251・150 列) の gain のうち、分子で一定の列 (H の 99% 以上の問いで 1 種類) の割合。
    binary では問いをまるごと動かす分岐 (基準率の差) に木を使える。順位の目的では一定の列の分岐は交互作用でしか効かない (LRANK の機序)"""
    import lightgbm as lgb
    md = os.path.join(B, 'c0', 'models')
    fs = lgb.Booster(model_file=os.path.join(md, 'delta_s7.txt')).feature_name()
    assert len(fs) == 150
    H = pd.read_parquet(os.path.join(B, 'feat', 'h.parquet'), columns=['molecule_id', *fs])
    nu = H[fs].fillna(-9.87e9).groupby(H.molecule_id).nunique()
    const = [c for c in fs if (nu[c] == 1).mean() >= 0.99]
    g = []
    for f in sorted(os.listdir(os.path.join(B, 'c0', 'models'))):
        if f.endswith('.txt'):
            b = lgb.Booster(model_file=os.path.join(B, 'c0', 'models', f))
            imp = pd.Series(b.feature_importance('gain'), index=b.feature_name())
            g.append(float(imp[const].sum() / imp.sum()))
    return dict(n_const=len(const), const=const, gain_share_by_seed=[round(x, 3) for x in g], gain_share_mean=round(float(np.mean(g)), 3))


if __name__ == '__main__':
    res = dict(prop='PROP-129', stage='起案の安い検査 (止める線にしない)', h_oof_decisive_pairs=part_a(), lane_decisive_pairs=part_b(), delta_const_gain=part_c(),
               note='(a) は H の OOF (judge でない)。(b) は既に開いている 9 lane の集計。J-c1np・J-c1x は開いていない')
    json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False))
