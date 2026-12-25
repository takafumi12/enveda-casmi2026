"""PROP-143 段 2: δ の C の族 22 列 (fit_xr.FAMS['fz']) を前の自前の予測器 Q (4 本、QCtx) の z で作り直す器。

この file は提出 NB の cell 15 にそのまま埋め込み (sha256 で固定)、手元の skew (scripts/p136/hinj_m.py --fzq) も同じ file を exec する。
式は engine.py (scripts/p136/ahmed/v1fe_code_casmi/engine.py) の 334-384 行 (fz・fp_*) と 450-456 行 (掛け合わせ 5 列) を逐語で写した物。
依存は numpy と math だけ。

- RecBank: engine の bank (R_s の ModelBank) を包み、logits_el の出力 (single → merged の 2 回) を記録する (答えは変えない)
- family(cfp, z_single, z_merged, lib_max, ap, fr_int, nbits): 22 列 (FZ_COLS の順、float32 の (nc, 22))
- q_z(ctx, spectra): QCtx (set_query 済み) から QBank + Engine.run と同じ順で z_single・z_merged (seed 7・17 の平均 → spectrum / 極性の平均)
- apply(X, C, spectra, rb, ctx, col, st): (1) R_s の z で族を作り直し X の R_s の列と比べる (self-test、式と配線の検査) (2) Q の z の族で
  X の写しの 22 列を上書きして返す。st に記録する (呼ぶ側が健全性で assert)
"""
import math

import numpy as np

FZ_COLS = ['fz', 'fz_z', 'fz_rank', 'fz_gap', 'fz_norm', 'fz_top', 'fz_softmax', 'fz_grp_ent', 'fz_grp_gap', 'fz_single', 'fz_single_gap',
           'fz_merged', 'fz_merged_gap', 'fp_cos', 'fp_tan', 'fp_ll', 'fp_ll_gap', 'lib_x_fz', 'ap_x_fz', 'fr_x_fz', 'agree_lib', 'agree_ap']
Q_SEEDS = (7, 17)
ST_TOL = 1e-4      # self-test の線 (float32 の相対の誤差。lib_max・ap は engine の中で float64、X では float32 なので掛け合わせ 5 列は ULP で揺れる)


def _rank_norm(x):          # engine.py 50-52
    o = np.argsort(-x, kind='stable'); r = np.empty(len(x)); r[o] = np.arange(len(x))
    return r / max(1, len(x) - 1)


def _z(x):                  # engine.py 55-57
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


class RecBank:
    """bank の代わりに置き、logits_el の出力を self.rec に積む (属性は元の bank に委ねる)"""

    def __init__(self, bank):
        self.__dict__['_b'] = bank
        self.__dict__['rec'] = []

    def logits_el(self, items, *a, **k):
        z, el = self._b.logits_el(items, *a, **k)
        self.rec.append(z)
        return z, el

    def __getattr__(self, n):
        return getattr(self._b, n)


def family(cfp, z_single, z_merged, lib_max, ap, fr_int, nbits):
    nc = cfp.shape[0]
    cbits = cfp.sum(1)
    X = np.zeros((nc, len(FZ_COLS)), np.float32)
    col = {c: i for i, c in enumerate(FZ_COLS)}
    # engine.py 363-377
    fz_s = cfp @ z_single; fz_m = cfp @ z_merged
    z_avg = 0.5 * (z_single + z_merged)
    fz_avg = cfp @ z_avg
    pz = 1.0 / (1.0 + np.exp(-np.clip(z_avg, -30, 30))); pz = np.clip(pz, 1e-6, 1 - 1e-6)
    ll = cfp @ np.log(pz) + (1 - cfp) @ np.log(1 - pz)
    X[:, col['fp_ll']] = ll / max(1.0, nbits) * 100
    X[:, col['fp_ll_gap']] = (ll - ll.max()) / 100.0
    X[:, col['fp_cos']] = (cfp @ pz) / (np.sqrt(cbits) * np.linalg.norm(pz) + 1e-9)
    pb = (pz > 0.5).astype(np.float32)
    inter = cfp @ pb
    X[:, col['fp_tan']] = inter / (cbits + pb.sum() - inter + 1e-9)
    # engine.py 378-387
    fzmax = float(fz_avg.max())
    sm = np.exp((fz_avg - fzmax) / math.sqrt(nbits) * 4.0); sm = sm / sm.sum()
    X[:, col['fz']] = fz_avg / 100.0; X[:, col['fz_z']] = _z(fz_avg); X[:, col['fz_rank']] = _rank_norm(fz_avg)
    X[:, col['fz_gap']] = (fz_avg - fzmax) / 100.0; X[:, col['fz_norm']] = fz_avg / np.sqrt(np.maximum(cbits, 1)) / 10.0
    X[:, col['fz_top']] = (fz_avg == fzmax).astype(np.float32); X[:, col['fz_softmax']] = sm
    X[:, col['fz_grp_ent']] = -(sm * np.log(sm + 1e-12)).sum()
    srt = np.sort(fz_avg)[::-1]
    X[:, col['fz_grp_gap']] = (srt[0] - srt[1]) / 100.0 if nc > 1 else 0.0
    X[:, col['fz_single']] = fz_s / 100.0; X[:, col['fz_single_gap']] = (fz_s - fz_s.max()) / 100.0
    X[:, col['fz_merged']] = fz_m / 100.0; X[:, col['fz_merged_gap']] = (fz_m - fz_m.max()) / 100.0
    # engine.py 450-456 (lmax = lib_max.max()、apmax = ap.max())
    mr = _rank_norm(fz_avg)
    X[:, col['lib_x_fz']] = lib_max * (1.0 - mr); X[:, col['ap_x_fz']] = ap * (1.0 - mr)
    lbest = int(np.argmax(lib_max)) if float(lib_max.max()) > 0 else -1
    X[:, col['agree_lib']] = (1.0 - mr[lbest]) if lbest >= 0 else 0.0
    abest = int(np.argmax(ap)) if float(ap.max()) > 0 else -1
    X[:, col['agree_ap']] = (1.0 - mr[abest]) if abest >= 0 else 0.0
    X[:, col['fr_x_fz']] = fr_int * (1.0 - mr)
    return X


def q_z(ctx, spectra):
    """QBank.logits_el (seed の平均) → Engine.run の zs.mean(0)・zm.mean(0)。ctx は set_query(先頭 16 行) 済み"""
    assert ctx.n == len(spectra), ('Q の問いの本数と spectra の本数', ctx.n, len(spectra))
    modes = [md for md in (1, -1) if any(s['mode'] == md for s in spectra)]
    assert modes == list(ctx.modes), ('merged の極性', modes, ctx.modes)
    zs = np.stack([ctx.S[s] for s in Q_SEEDS]).mean(0).astype(np.float32)
    zm = np.stack([ctx.M[s] for s in Q_SEEDS]).mean(0).astype(np.float32)
    return zs.mean(0), zm.mean(0)


def _rel(a, b):
    return np.abs(a.astype(np.float64) - b.astype(np.float64)) / np.maximum(1.0, np.abs(b.astype(np.float64)))


def apply(X, C, spectra, rb, ctx, col, st):
    """X = engine の X (R_s)。C.fp = 候補の FP。rb = RecBank (この E.run の single・merged の z)。col = FEATURES の列の位置。
    戻り値 = 22 列を Q の値で上書きした X の写し。st (dict) に self-test の最大の誤差・本数を積む"""
    assert len(rb.rec) == 2, ('R_s の bank の呼び出しが single・merged の 2 回でない', len(rb.rec))
    cfp = C.fp
    nbits = cfp.shape[1]
    ci = [col[c] for c in FZ_COLS]
    lib_max, ap, fr_int = X[:, col['lib_max']], X[:, col['ap']], X[:, col['fr_int']]
    zr_s, zr_m = rb.rec[0].mean(0), rb.rec[1].mean(0)
    FR = family(cfp, zr_s, zr_m, lib_max, ap, fr_int, nbits)
    e = _rel(FR, X[:, ci])
    st['mols'] = st.get('mols', 0) + 1
    st['rows'] = st.get('rows', 0) + int(len(cfp))
    st['self_max'] = max(st.get('self_max', 0.0), float(e.max()) if e.size else 0.0)
    st['self_bad_rows'] = st.get('self_bad_rows', 0) + int((e > ST_TOL).any(1).sum())
    zq_s, zq_m = q_z(ctx, spectra)
    assert zq_s.shape == (nbits,) and zq_m.shape == (nbits,), ('Q の z の次元と候補の FP の bit 数', zq_s.shape, nbits)
    FO = family(cfp, zq_s, zq_m, lib_max, ap, fr_int, nbits)
    assert np.isfinite(FO).all(), 'Q の族に非有限の値'
    st['q_nonzero_mols'] = st.get('q_nonzero_mols', 0) + int(np.abs(FO[:, :13]).sum() > 0)
    st['changed_rows'] = st.get('changed_rows', 0) + int((np.abs(FO - X[:, ci]) > 1e-6).any(1).sum())
    X2 = X.copy()
    X2[:, ci] = FO
    rb.rec.clear()
    return X2
