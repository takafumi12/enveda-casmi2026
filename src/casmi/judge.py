"""判定の統計 (PROP-132 R1 K4)。numpy だけ (rdkit・pandas・`casmi` を import しない、scripts/srcload.load で読む)。

**版の違う物は版ごとの名前** (B1): `_v114` = p114_map、`_v117` = p117_score、`_v119` = p119_score。式・乱数の引く順は元の文字どおり
(危険 #4・#6)。元の module の大域 (CELLS・W・NB・SEED・WMN・CELL_PANELS・LAYER_OF) は引数で受け、元の script の包みが呼んだ時点の
自分の大域を渡す。
"""
import numpy as np


def rr(r):
    """順位 → RR (0 以下は候補外 = 0)。p114_map・p115_s0・p119_score・p120_fit の rr と同じ"""
    r = np.asarray(r, float)
    return np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)


def cap_rr(pos):
    """25 位までの RR (p126_s0・p127_{band0,c0,r1} の cap_rr と同じ)"""
    pos = np.asarray(pos, float)
    return np.where((pos >= 1) & (pos <= 25), 1.0 / np.maximum(pos, 1), 0.0)


# ------------------------------------------------------------------ p114_map
class BootV114:
    """塊の bootstrap (塊ごとの和と数で、同じ index を腕の間で共有 = paired)。p114_map.Boot"""
    def __init__(self, groups, n, seed):
        self.u, self.inv = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
        self.idx = np.random.default_rng(seed).integers(0, len(self.u), (n, len(self.u)))
        self.c = np.bincount(self.inv, minlength=len(self.u)).astype(float)

    def mean(self, d):
        s = np.bincount(self.inv, weights=np.asarray(d, float), minlength=len(self.u))
        return s[self.idx].sum(-1) / self.c[self.idx].sum(-1)


def summ_v114(d, groups, seed, boot):
    """p114_map.summ。boot = 塊の bootstrap の class (呼ぶ側の Boot、既定の n はその class が持つ)"""
    d = np.asarray(d, float)
    if len(d) == 0:
        return dict(n=0)
    b = boot(groups, seed=seed).mean(d)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(n=int(len(d)), n_cl=int(len(set(groups))), d=float(d.mean()), lo=float(lo), hi=float(hi), se=float(b.std()))


def cell_mask_v114(W, c, cell_panels, layer_of):
    return W.panel.isin(cell_panels[c]) & W.layer.isin(layer_of[c])


# ------------------------------------------------------------------ p117_score
class BootV117:
    """塊の bootstrap (塊、MH + neg)。p117_score.Boot。G は層 MH・neg の平均を wmn で"""
    def __init__(self, cl, lay, seed, nb):
        self.u, self.inv = np.unique(np.asarray(cl, str), return_inverse=True)
        idx = np.random.default_rng(seed).integers(0, len(self.u), (nb, len(self.u)))
        self.M = np.zeros((nb, len(self.u)), np.float32)
        for b in range(nb):
            self.M[b] = np.bincount(idx[b], minlength=len(self.u))
        self.lay = np.asarray(lay, object)

    def G_wmn(self, v, mask, wmn):
        v = np.asarray(v, float)
        mask = np.ones(len(v), bool) if mask is None else np.asarray(mask, bool)
        pts, bts, ws = [], [], []
        for a, w in wmn.items():
            mk = mask & (self.lay == a)
            if not mk.any():
                continue
            C = np.bincount(self.inv[mk], minlength=len(self.u)).astype(np.float32)
            S = np.bincount(self.inv[mk], weights=v[mk], minlength=len(self.u)).astype(np.float32)
            c = self.M @ C; s_ = self.M @ S
            pt = float(v[mk].mean())
            pts.append(pt); bts.append(np.where(c > 0, s_ / np.maximum(c, 1), pt)); ws.append(w)
        ws = np.array(ws) / sum(ws)
        return float(sum(w * p for w, p in zip(ws, pts))), sum(w * b for w, b in zip(ws, bts))


def summ_v117(pt, bt, tau=None):
    se = float(np.std(bt))
    o = dict(pt=float(pt), lo=float(np.percentile(bt, 2.5)), hi=float(np.percentile(bt, 97.5)), se=se)
    if tau is not None:
        s = float(np.sqrt(se ** 2 + tau ** 2)); o.update(s=s, lo_s=float(pt - 1.96 * s), hi_s=float(pt + 1.96 * s))
    return o


def d3_v117(g1, g2a, g2b, fC1=0.2, fC3=0.2, r=0.5):
    fC2 = 1 - fC1 - fC3
    return (fC1 * g1[0] + fC2 * (r * g2a[0] + (1 - r) * g2b[0]),
            fC1 * g1[1] + fC2 * (r * g2a[1] + (1 - r) * g2b[1]))


# ------------------------------------------------------------------ p119_score (D3・27 マス・MB32 の 1 分子抜き)
def cell_mask_v119(X, c, cells):
    pn, ly = cells[c]
    return X.panel.isin(pn) & (X.layer == ly)


def boot_cell_v119(X, c, col, cells, nb, seed, boot):
    """boot = 塊の bootstrap の class (p119_score は p114_map.Boot を n=NB, seed=SEED で)"""
    mk = cell_mask_v119(X, c, cells)
    d = X.loc[mk, col].values.astype(float); g = X.loc[mk, 'cl'].values
    if not len(d):   # 試験で lane を絞ったときだけ (本走は全 cell に分子がある)
        return np.zeros(nb), dict(n=0, d=0.0, lo=0.0, hi=0.0, se=0.0, touched=0)
    b = boot(g, n=nb, seed=seed).mean(d)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return b, dict(n=int(len(d)), n_cl=int(len(set(g))), d=float(d.mean()), lo=float(lo), hi=float(hi), se=float(b.std()),
                   touched=int((d != 0).sum()))


def d3_v119(cells, w):
    return sum(w[c] * cells[c] for c in w)


def contrast_v119(X, a, b, cells, w, nb, seed, boot):
    """腕 a − 腕 b の層ごとの G と D3 中心 (bootstrap)。p119_score.contrast"""
    X = X.copy()
    X['_d'] = X[a] - X[b]
    reps, out = {}, {}
    for c in cells:
        bb, s = boot_cell_v119(X, c, '_d', cells, nb, seed, boot)
        out[c] = s; reps[c] = bb
    D = d3_v119({c: reps[c] for c in w}, w)
    lo, hi = np.percentile(D, [2.5, 97.5])
    out['D3'] = dict(d=float(d3_v119({c: out[c]['d'] for c in w}, w)), lo=float(lo), hi=float(hi), s=float(D.std()))
    grid = []
    for f1 in (0.1, 0.2, 0.3):
        for f3 in (0.1, 0.2, 0.3):
            f2 = 1 - f1 - f3
            grid.append(dict(f1=f1, f3=f3, D={r: round(f1 * out['C1']['d'] + f2 * (r * out['C2a']['d'] + (1 - r) * out['C2b']['d']), 5) for r in (0.2, 0.5, 0.8)}))
    out['grid27'] = grid
    out['grid27_range'] = [min(min(g['D'].values()) for g in grid), max(max(g['D'].values()) for g in grid)]
    # MB32 の 1 分子抜き (D3 の点)
    mb = X[cell_mask_v119(X, 'C2a', cells)]
    loo = []
    for i in range(len(mb)):
        g2 = float(mb['_d'].drop(mb.index[i]).mean())
        loo.append(w['C1'] * out['C1']['d'] + w['C2a'] * g2 + w['C2b'] * out['C2b']['d'])
    out['mb32_loo'] = dict(min=float(min(loo)), max=float(max(loo))) if loo else dict(min=out['D3']['d'], max=out['D3']['d'], note='MB32 なし (試験)')
    return out


def split_mrr_v119(X, arm, c, cells):
    mk = cell_mask_v119(X, c, cells)
    r = X.loc[mk, 'r_post_' + arm]
    inn = r > 0
    return dict(recall=float(inn.mean()) if len(r) else None, mrr_in25=float(rr(r[inn]).mean()) if inn.any() else None, mrr=float(rr(r).mean()) if len(r) else None)
