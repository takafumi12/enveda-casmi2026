"""library 検索と analog 検索の共通部: 0.01 Da bin の疎ベクトルで cosine。

- fragment ベクトル: bin = round(mz / BIN + offset)。強度は pp_v1 の √強度、L2 正規化
- neutral loss ベクトル: bin = round((precursor_mz − mz) / BIN + offset)、0 < NL ≤ NL_MAX のみ (mass-shift 類似の代わり)
- bin 境界で同じ peak が割れる (装置間の数 mDa のずれ) のを、**半 bin ずらした 2 つの格子の cosine の最大**で緩和する
  (offset 0 と 0.5)。片方の格子で割れる peak は他方では割れない。自分自身との cosine は両格子で 1

経緯 (PROP-002 identity control): 当初は query 側だけ隣 bin に広げていたが、広げる前のノルムで割ると cosine が 1 を超え
clip で無関係な参照と 1.0 の同点が多発し、広げた後で割ると自分自身が 0.7 まで下がり他の参照に負けた。2 格子方式に置換。

公開 A (prvsiyan) の library 検索は entropy 類似 (Li 2021)。ここは bin cosine で代用 (PROP-002 §6 に差分として明記)。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

BIN = 0.01
MZ_MAX = 2000.0
NL_MAX = 1000.0
N_FRAG = int(MZ_MAX / BIN) + 2
N_NL = int(NL_MAX / BIN) + 2
OFFSETS = (0.0, 0.5)


def _x(mz, prec, nl: bool):
    if nl:
        x = prec - mz
        ok = (x > 0) & (x <= NL_MAX)
    else:
        x = mz
        ok = (x > 0) & (x <= MZ_MAX)
    return x, ok & np.isfinite(x)


def build_matrix(mz: np.ndarray, it: np.ndarray, off: np.ndarray, prec: np.ndarray, nl: bool,
                 offset: float = 0.0) -> sp.csr_matrix:
    """store 形式 (平坦配列 + offset) → 行 L2 正規化の CSR (float32)。peak 0 の行は全ゼロ。"""
    n = len(off) - 1
    rowid = np.repeat(np.arange(n), np.diff(off))
    x, ok = _x(mz.astype(np.float64), prec[rowid], nl)
    ncol = N_NL if nl else N_FRAG
    col = np.rint(x[ok] / BIN + offset).astype(np.int64)
    m = sp.csr_matrix((it[ok].astype(np.float32), (rowid[ok], col)), shape=(n, ncol))
    m.sum_duplicates()
    nrm = np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel())
    inv = np.where(nrm > 0, 1.0 / np.maximum(nrm, 1e-12), 0.0).astype(np.float32)
    return (sp.diags(inv) @ m).tocsr()


def query_dense(mz_list, it_list, precs, nl: bool, offset: float = 0.0) -> np.ndarray:
    """query spectrum の list → 正規化済み dense 行列 (ncol × B、float32)。ref と同じ規則で bin 化。"""
    ncol = N_NL if nl else N_FRAG
    Q = np.zeros((ncol, len(mz_list)), np.float32)
    for j, (mz, it, p) in enumerate(zip(mz_list, it_list, precs)):
        x, ok = _x(np.asarray(mz, np.float64), p, nl)
        if not ok.any():
            continue
        b = np.rint(x[ok] / BIN + offset).astype(np.int64)
        v = np.zeros(ncol, np.float64)
        np.add.at(v, b, np.asarray(it, np.float64)[ok])
        nrm = np.sqrt((v ** 2).sum())
        if nrm > 0:
            Q[:, j] = (v / nrm).astype(np.float32)
    return Q


def cosine_2grid(Rs, mzs, its, precs, nl: bool) -> np.ndarray:
    """Rs = {offset: ref 行列}。2 格子の cosine の要素ごとの最大 (n_ref × B)。"""
    S = None
    for o, R in Rs.items():
        T = R @ query_dense(mzs, its, precs, nl, o)
        S = T if S is None else np.maximum(S, T, out=S)
    return np.minimum(S, 1.0, out=S)
