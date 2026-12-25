"""公式 metric (reference/metric/metric.py) と同一の key 関数 + ローカル採点 + 提出検証。

公式との違いは「採点を速く・分解指標も出す」ことだけで、一致判定は公式と同じ:
  answer : stereo 除去 → TautomerEnumerator().Canonicalize → InChIKey[:14]   (host 回答 744556)
  guess  : 公式は stereo を除去しない → 我々は**提出前に stereo を除去**して answer 側と揃える

`metric_key` = 候補の重複除去と採点の両方で使う唯一の key (同一性は ID で全層に)。
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
EXPECTED_RDKIT = "2026.03.3"
MAX_RANK = 25
_TE = rdMolStandardize.TautomerEnumerator()


def rdkit_version_ok() -> bool:
    import rdkit

    return rdkit.__version__ == EXPECTED_RDKIT


def strip_stereo_smiles(smiles: str) -> str | None:
    """stereo を除去した canonical SMILES (提出用)。parse 不能なら None。"""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


@lru_cache(maxsize=2_000_000)
def official_key(smiles: str) -> str | None:
    """公式 canonicalize_smiles_to_ik14 と同一 (stereo 除去なし)。"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToInchiKey(_TE.Canonicalize(mol))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


@lru_cache(maxsize=2_000_000)
def metric_key(smiles: str) -> str | None:
    """answer 側と同じ扱い: stereo 除去してから公式 key。"""
    s = strip_stereo_smiles(smiles)
    return official_key(s) if s else None


_LFC = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()


def standardize_candidate(smiles: str) -> str | None:
    """候補 DB 側 SMILES の標準化 (最大 fragment 選択 → 中和)。stereo は残す。parse 不能なら None。

    label (`normalized_smiles`) と key を揃えるための**唯一の**標準化関数 (PROP-001 G2)。
    中和で key が変わる label (4 級アンモニウム等) の件数は data-overview §G2 に記録。
    """
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    try:
        mol = _UNCHARGER.uncharge(_LFC.choose(mol))
    except (ValueError, RuntimeError):
        return None
    return Chem.MolToSmiles(mol)


def dedupe_candidates(smiles_list: list[str], k: int = MAX_RANK) -> list[str]:
    """stereo 除去 + metric key で重複除去し、上位 k 個の提出用 SMILES を返す (順序保存)。"""
    out, seen = [], set()
    for s in smiles_list:
        ss = strip_stereo_smiles(s)
        if ss is None:
            continue
        key = official_key(ss)
        if key is None or key in seen:
            continue
        seen.add(key)
        out.append(ss)
        if len(out) == k:
            break
    return out


def rank_of_truth(guesses: list[str], truth_keys: set[str]) -> int | None:
    """公式と同じく guess は**そのまま** official_key で照合 (提出物の採点を再現)。1-indexed。

    26 個以上は公式が reject するので黙って切らずに例外 (review R8a)。
    """
    if len(guesses) > MAX_RANK:
        raise ValueError(f"guess {len(guesses)} 個 > {MAX_RANK} (公式は reject)")
    for i, g in enumerate(guesses, 1):
        if official_key(g) in truth_keys:
            return i
    return None


def score_ranks(ranks: list[int | None]) -> dict:
    """分子ごとの rank (None = 25 位圏外) から分解指標を出す。"""
    r = np.array([0 if x is None else x for x in ranks])
    hit = r > 0
    rr = np.where(hit, 1.0 / np.maximum(r, 1), 0.0)
    return {
        "n_mol": int(len(r)),
        "mrr25": float(rr.mean()) if len(r) else float("nan"),
        "hit1": float((hit & (r <= 1)).mean()),
        "hit5": float((hit & (r <= 5)).mean()),
        "hit25": float(hit.mean()),
    }


def bootstrap_ci(rr: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rr), size=(n_boot, len(rr)))
    m = rr[idx].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def paired_delta_ci(rr_a: np.ndarray, rr_b: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """同一分子集合上の arm 差 (b - a) の paired bootstrap CI。"""
    assert len(rr_a) == len(rr_b)
    d = rr_b - rr_a
    lo, hi = bootstrap_ci(d, n_boot, seed)
    return float(d.mean()), (lo, hi)


def validate_submission(df, molecule_ids) -> list[str]:
    """公式の reject 条件 + 我々の規約 (stereo 無し・key 重複無し・全 id あり) を検査。"""
    errs = []
    if not {"molecule_id", "smiles"} <= set(df.columns):
        return ["列 molecule_id / smiles が無い"]
    if len(df) == 0:
        return ["空"]
    if df[["molecule_id", "smiles"]].isna().any().any():
        errs.append("null あり")
    if df["molecule_id"].duplicated().any():
        errs.append("molecule_id 重複")
    missing = set(molecule_ids) - set(df["molecule_id"])
    if missing:
        errs.append(f"molecule_id 欠落 {len(missing)} 件 (0 点扱いになる)")
    for mid, s in zip(df["molecule_id"], df["smiles"]):
        gs = [g.strip() for g in str(s).split(";") if g.strip()]
        if not gs:
            errs.append(f"{mid}: 候補 0")
        if len(gs) > MAX_RANK:
            errs.append(f"{mid}: 候補 {len(gs)} > {MAX_RANK}")
        if any(("@" in g) or ("/" in g) or ("\\" in g) for g in gs):
            errs.append(f"{mid}: stereo 表記が残っている")
        keys = [official_key(g) for g in gs]
        if any(k is None for k in keys):
            errs.append(f"{mid}: parse 不能な guess {sum(k is None for k in keys)} 個")
        keys = [k for k in keys if k is not None]
        if len(set(keys)) < len(keys):
            errs.append(f"{mid}: metric key 重複 (枠の浪費)")
        if len(errs) > 20:
            errs.append("…以下省略")
            break
    return errs
