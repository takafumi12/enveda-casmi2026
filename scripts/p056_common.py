"""PROP-056 の arm の定義 (再生・採点・入力の記述で共有する唯一の場所)。

s_new = 攻めの PubChem 25 本の基準点。fz = runner の pc_fz (= zf + 0.25·pop)、mf = MetFrag-lite の mf_mean、
pop = 候補の log1p(SID) + log1p(PMID) (p054_mf.py の表)、mi = 分子の通し番号 (C-shuf の seed、p054 と同じ規則)。
  base     = fz
  P⊥       = fz − r + mean(r) + SD(r)·z25(0.5·z25(r) + 0.5·z25(mf⊥))   (主、α = 0.5)
             r = zf − b·(pop − mean(pop))、b = list の中の OLS の傾き (zf を pop に)。mf⊥ も同じく pop で回帰した残り
  C-shuf⊥  = P⊥ の式で mf を分子の中で並べ替えたもの (seed [54, mi])
  C-pop    = zf + 0.125·pop                                              (PROP-054 と同じ)
  P-coef   = mean(zf) + SD(zf)·z25(0.5·z25(zf) + 0.5·z25(mf)) + 0.25·pop  (司令の起案の形、記述)
  S3       = z25(fz) + z25(mf)                                            (PROP-054 の主、記述)
list < 3 本は基準のまま。P⊥ 系は SD(pop) < 1e-9 または SD(r) < 1e-9 でも基準のまま。mf の NaN は 0。z25 の SD < 1e-9 の項は 0。
"""
import numpy as np

POP_LAM, SEED, ALPHA = 0.25, 54, 0.5
ARMS = ['base', 'P⊥', 'C-shuf⊥', 'C-pop', 'P-coef', 'S3']
MAIN, SHUF = 'P⊥', 'C-shuf⊥'


def z25(x):
    x = np.asarray(x, np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd >= 1e-9 else np.zeros_like(x)


def resid(y, x):
    """y を x に OLS で回帰した残り (y の平均は残す) と傾き。x の分散 0 なら傾き 0。"""
    xc = x - x.mean()
    v = float((xc ** 2).sum())
    b = float((xc * (y - y.mean())).sum()) / v if v > 1e-12 else 0.0
    return y - b * xc, b


def p_perp(fz, mf, pop, alpha=ALPHA):
    zf = fz - POP_LAM * pop
    if pop.std() < 1e-9:
        return fz
    r, _ = resid(zf, pop)
    if r.std() < 1e-9:
        return fz
    mo, _ = resid(mf, pop)
    return fz - r + r.mean() + r.std() * z25((1 - alpha) * z25(r) + alpha * z25(mo))


def s_new(arm, fz, mf, pop, mi):
    fz = np.asarray(fz, np.float64)
    if arm == 'base' or len(fz) < 3:
        return fz
    mf = np.nan_to_num(np.asarray(mf, np.float64), nan=0.0)
    pop = np.asarray(pop, np.float64)
    assert len(mf) == len(fz) == len(pop), 'fz・mf・pop の本数が合わない'
    if arm == 'P⊥':
        return p_perp(fz, mf, pop)
    if arm == 'C-shuf⊥':
        return p_perp(fz, np.random.default_rng([SEED, mi]).permutation(mf), pop)
    if arm == 'C-pop':
        return (fz - POP_LAM * pop) + 0.5 * POP_LAM * pop
    if arm == 'P-coef':
        zf = fz - POP_LAM * pop
        return zf.mean() + zf.std() * z25(0.5 * z25(zf) + 0.5 * z25(mf)) + POP_LAM * pop
    if arm == 'S3':
        return z25(fz) + z25(mf)
    raise ValueError(arm)
