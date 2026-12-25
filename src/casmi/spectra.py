"""spectrum の前処理 pp_v1 と、全 train の peak store (PROP-002 §2.2 isolation 表)。

pp_v1 = 相対強度 1% 未満除去 → precursor_mz + 2 Da 超除去 → 強度上位 128 peak → √強度 (m/z 補正なし)。
store = 平坦な (mz, intensity) 配列 + 行ごとの offset。行番号は train.parquet の行 (= split の `row`)。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "data" / "processed" / "spectra" / "pp_v1.npz"
PP_VERSION = "pp_v1"
REL_MIN, PREC_MARGIN, TOP_K = 0.01, 2.0, 128


def preprocess(mz: np.ndarray, it: np.ndarray, precursor_mz: float) -> tuple[np.ndarray, np.ndarray]:
    """1 spectrum に pp_v1 をかける。m/z 昇順で返す。"""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    if np.isfinite(precursor_mz):
        ok &= mz <= precursor_mz + PREC_MARGIN
    mz, it = mz[ok], it[ok]
    if len(it) == 0:
        return mz.astype(np.float32), it.astype(np.float32)
    keep = it >= REL_MIN * it.max()
    mz, it = mz[keep], it[keep]
    if len(it) > TOP_K:
        sel = np.argpartition(-it, TOP_K - 1)[:TOP_K]
        mz, it = mz[sel], it[sel]
    o = np.argsort(mz, kind="stable")
    return mz[o].astype(np.float32), np.sqrt(it[o]).astype(np.float32)


def build_store(train_path: Path, out: Path = STORE) -> dict:
    """全 train 行に pp_v1 をかけて保存。"""
    pf = pq.ParquetFile(train_path)
    mzs, its, lens, prec = [], [], [], []
    for b in pf.iter_batches(batch_size=200_000, columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]):
        m_list, i_list = b.column(0), b.column(1)
        m_off = m_list.offsets.to_numpy()
        i_off = i_list.offsets.to_numpy()
        m_val = m_list.values.to_numpy(zero_copy_only=False)
        i_val = i_list.values.to_numpy(zero_copy_only=False)
        pm = b.column(2).to_numpy(zero_copy_only=False)
        assert (m_off == i_off).all(), "mz と intensity の長さ不一致"
        for j in range(len(pm)):
            a, e = m_off[j], m_off[j + 1]
            m, i = preprocess(m_val[a:e], i_val[a:e], pm[j])
            mzs.append(m)
            its.append(i)
            lens.append(len(m))
        prec.append(pm)
    lens = np.array(lens, np.int64)
    off = np.zeros(len(lens) + 1, np.int64)
    off[1:] = np.cumsum(lens)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, mz=np.concatenate(mzs), it=np.concatenate(its), off=off,
             precursor_mz=np.concatenate(prec).astype(np.float64))
    return {"rows": int(len(lens)), "peaks": int(off[-1]), "empty_rows": int((lens == 0).sum()),
            "median_peaks": float(np.median(lens))}


class Store:
    def __init__(self, path: Path = STORE):
        z = np.load(path)
        self.mz, self.it, self.off, self.precursor_mz = z["mz"], z["it"], z["off"], z["precursor_mz"]
        assert len(self.off) > 1_000_000, "peak store が小さすぎる (読み込み失敗)"

    def __len__(self):
        return len(self.off) - 1

    def get(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.off[row], self.off[row + 1]
        return self.mz[a:b], self.it[a:b]


def from_lists(mz_lists, it_lists, precursor_mzs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """test 等の list 列から (mz, it, off) を作る (store と同じ形)。"""
    ms, iss, lens = [], [], []
    for m, i, p in zip(mz_lists, it_lists, precursor_mzs):
        a, b = preprocess(m, i, p)
        ms.append(a)
        iss.append(b)
        lens.append(len(a))
    off = np.zeros(len(lens) + 1, np.int64)
    off[1:] = np.cumsum(lens)
    return np.concatenate(ms), np.concatenate(iss), off
