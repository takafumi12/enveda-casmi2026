"""構造 fingerprint (packed uint64) と Tanimoto。

analog 伝播 (Tanimoto(候補, analog の構造)) と FPNet の教師 bit に使う。
ECFP4 = Morgan radius 2、2048 bit (count でなく bit)。
"""
from __future__ import annotations

import numpy as np

N_BITS = 2048
N_WORDS = N_BITS // 64


def ecfp4_bits(smiles: str) -> np.ndarray | None:
    """SMILES → bool[N_BITS]。parse 不能なら None。"""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    gen = _gen()
    return gen.GetFingerprintAsNumPy(mol).astype(bool)


_GEN = {}


def _gen():
    from rdkit.Chem import rdFingerprintGenerator

    if "g" not in _GEN:
        _GEN["g"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
    return _GEN["g"]


def pack(bits: np.ndarray) -> np.ndarray:
    """bool[..., N_BITS] → uint64[..., N_WORDS]。"""
    b = np.packbits(np.asarray(bits, bool), axis=-1, bitorder="little")
    return b.view(np.uint64)


def popcount(packed: np.ndarray) -> np.ndarray:
    return np.bitwise_count(packed).sum(-1, dtype=np.int64)


def tanimoto(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """a: uint64[N_WORDS]、B: uint64[n, N_WORDS] → float[n]。両方空なら 0。"""
    inter = np.bitwise_count(B & a).sum(-1, dtype=np.int64)
    union = np.bitwise_count(B | a).sum(-1, dtype=np.int64)
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def tanimoto_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A: [m, W]、B: [n, W] → [m, n]。m・n は小さい前提 (窓内候補 × analog)。"""
    inter = np.bitwise_count(A[:, None, :] & B[None, :, :]).sum(-1, dtype=np.int64)
    pa, pb = popcount(A), popcount(B)
    union = pa[:, None] + pb[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def _fp_one(smi):
    b = ecfp4_bits(smi)
    return None if b is None else pack(b)


def fingerprints(smiles: list[str], workers: int | None = None, ctx: str = "spawn") -> np.ndarray:
    """SMILES の list → uint64[n, N_WORDS]。parse 不能があれば例外 (黙ってゼロにしない)。

    ctx: script からは spawn (GPU 初期化後の fork を避ける)。Notebook / NB を連結した script からは "fork" —
    spawn は main module を子で再実行するので、guard の無い NB 連結 script では NB 全体が worker ごとに走る
    (PROP-002 smoke で 80 worker × 8 GB の OOM を実測)。"""
    import os
    from multiprocessing import get_context

    workers = workers or int(os.environ.get("CASMI_MAX_WORKERS", 16))
    with get_context(ctx).Pool(workers) as p:
        res = p.map(_fp_one, smiles, chunksize=2000)
    bad = [s for s, r in zip(smiles, res) if r is None]
    assert not bad, f"fingerprint 不能 {len(bad)} 件 (例 {bad[:3]})"
    return np.stack(res)


def loglik(logits: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """logits [n_bits]、bits bool [m, n_bits] → 候補ごとの Bernoulli 対数尤度 [m]。"""
    lp = -np.logaddexp(0, -logits)   # log σ(l)
    ln = -np.logaddexp(0, logits)    # log σ(−l)
    return bits.astype(np.float32) @ (lp - ln) + ln.sum()
