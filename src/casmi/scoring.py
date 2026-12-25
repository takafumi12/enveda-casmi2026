"""panel 採点ハーネス: 提出 CSV (molecule_id, smiles) + panel solution → 分解指標 (PROP-001 G1)。

後続 PROP はすべてこの関数で採点する。一致判定は公式 `reference/metric/metric.py` の `score` と同一:
  - guess はそのまま `official_key` (公式は guess の stereo を除去しない)
  - solution の `smiles` は host 規約で **stereo 除去済み**、`,` 区切りで複数正解可
  - 提出に無い molecule_id は 0 点 (分母は solution 側)、solution に無い id は無視
  - 重複 id・null・空・候補 0・26 個以上は公式と同じく例外 (ParticipantVisibleError 相当)
  - parse 不能な guess は不一致 (公式と同じ)

heavy-atom gate は公式の高速化であって判定を変えない (G1 で差 0 を実測)。ここでは使わない。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from casmi.metric import MAX_RANK, bootstrap_ci, official_key


class SubmissionError(ValueError):
    """公式 metric が ParticipantVisibleError で reject する提出。"""


def parse_submission(sub: pd.DataFrame, max_rank: int = MAX_RANK) -> dict[str, list[str]]:
    """公式と同じ検査で提出を {molecule_id: [guess, ...]} にする。"""
    req = ["molecule_id", "smiles"]
    if not all(c in sub.columns for c in req):
        raise SubmissionError(f"Missing columns: {req}")
    if len(sub) == 0:
        raise SubmissionError("Submission is empty")
    if sub[req].isna().any().any():
        raise SubmissionError("NaN in required columns")
    if sub["molecule_id"].duplicated().any():
        raise SubmissionError("Each molecule_id must appear exactly once")
    out = {}
    for mid, raw in zip(sub["molecule_id"], sub["smiles"]):
        gs = [g.strip() for g in str(raw).split(";")]
        gs = [g for g in gs if g]
        if not gs:
            raise SubmissionError(f"No guesses for molecule_id {mid}")
        if len(gs) > max_rank:
            raise SubmissionError(f"At most {max_rank} guesses per molecule_id, got {len(gs)} for {mid}")
        out[mid] = gs
    return out


def truth_keys(solution: pd.DataFrame) -> dict[str, set[str]]:
    """solution df → {molecule_id: 正解 key 集合}。parse 不能な正解は solution の破損として例外。"""
    out = {}
    for mid, s in zip(solution["molecule_id"], solution["smiles"]):
        cands = [x for x in (s if isinstance(s, str) else "").split(",") if x]
        keys = {k for k in map(official_key, cands) if k}
        if not keys:
            raise ValueError(f"solution {mid} の正解 SMILES が parse できない: {s!r}")
        out[mid] = keys
    return out


def molecule_ranks(sub: pd.DataFrame, solution: pd.DataFrame, max_rank: int = MAX_RANK) -> pd.Series:
    """solution の各 molecule_id について最初の正解 rank (1-indexed、圏外/欠落は 0)。"""
    guesses = parse_submission(sub, max_rank)
    tk = truth_keys(solution)
    ranks = {}
    for mid, keys in tk.items():
        r = 0
        for i, g in enumerate(guesses.get(mid, []), 1):
            if official_key(g) in keys:
                r = i
                break
        ranks[mid] = r
    return pd.Series(ranks, name="rank", dtype=int)


def summarize(ranks: pd.Series, recalled: pd.Series | None = None, ci: bool = True) -> dict:
    """rank 列 → eval-protocol §3 の指標。`recalled` (bool、候補集合全体に正解があるか) が無ければ
    recall_c は提出 25 個内の命中率 (= hit25) で代用し、`recall_c_source` に明記する。"""
    r = ranks.to_numpy()
    rr = np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)
    if recalled is None:
        rec, src = r > 0, "submission_top25"
    else:
        rec, src = recalled.reindex(ranks.index).fillna(False).to_numpy(bool), "candidate_set"
    out = {
        "n_mol": int(len(r)),
        "mrr25": float(rr.mean()) if len(r) else float("nan"),
        "recall_c": float(rec.mean()) if len(r) else float("nan"),
        "mrr_given_c": float(rr[rec].mean()) if rec.any() else float("nan"),
        "hit1": float((r == 1).mean()) if len(r) else float("nan"),
        "hit5": float(((r >= 1) & (r <= 5)).mean()) if len(r) else float("nan"),
        "hit25": float((r >= 1).mean()) if len(r) else float("nan"),
        "recall_c_source": src,
    }
    if ci and len(r):
        out["ci"] = list(bootstrap_ci(rr))
    return out


def score_panels(sub: pd.DataFrame, panels: dict[str, pd.DataFrame], ci: bool = True) -> dict[str, dict]:
    """提出 1 本を複数 panel で採点。panels = {名前: solution df (molecule_id, smiles)}。"""
    return {name: summarize(molecule_ranks(sub, sol), ci=ci) for name, sol in panels.items()}


def reciprocal_ranks(ranks: pd.Series) -> np.ndarray:
    r = ranks.to_numpy()
    return np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)
