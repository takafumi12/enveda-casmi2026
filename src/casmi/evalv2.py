"""評価プロトコル v2 (PROP-005) の共通採点: 自然被覆モード。

- **自然被覆**: 正解の metric key が「採用した候補源」のどれかに入っている分子だけ順位を使い、入っていない分子は rr = 0
- 候補源は 3 種類 (`Source.kind`):
  - "structure_db": 一般の構造 DB (COCONUT・PubChem 等)。J 構造を除かない
  - "spectral_derived": スペクトルライブラリ・MSG・コンペデータ由来の構造リスト (学習 fold の構造もこれ)。
    **J 構造を必ず除く** (J-alt を構成上被覆してしまうため — PROP-005 B3)。`coverage_keys` が強制する
  - "class1_reference": J-c1 だけで使う「参照に残した同構造」(jc1_reference)。class 1 の模擬なので J を除かない (R-2 R10)
- 入力は**分子 × 候補表** (qid / key / pos / source)。source は宣言した候補源の名前か "forced" (正解の強制挿入)。
  被覆内の分子に forced 行があれば停止する (強制挿入群の当てやすさで利得が水増しされるのを防ぐ — R-2 B5)
- 主 = J-alt 自然被覆 panel MRR。副 = ベースラインの被覆集合に固定した mrr_given_c / J-np 自然被覆 / J-c1 自然被覆。
  参考 = J-e180 の強制挿入 mrr_given_c (前処理系の相対比較専用)
- arm 比較の既定 (R-2 B6、司令決定): 抽出 seed すべてで paired 差を出して**抽出で平均** (ranker seed ごと)
- 一致判定・key は `casmi.metric` のみ (truth は `casmi.pool.truth_keyset`)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from casmi.pool import truth_keyset

MAX_RANK = 25
MAIN_PANEL = "J-alt"
NB = 2000
FORCED = "forced"
KINDS = ("structure_db", "spectral_derived", "class1_reference")


@dataclass(frozen=True)
class Source:
    name: str
    kind: str          # KINDS のどれか
    keys: frozenset    # metric key の集合

    def __post_init__(self):
        assert self.kind in KINDS, f"未知の候補源の種類: {self.kind}"
        assert len(self.keys) > 0, f"候補源 {self.name} が空 (読み込み失敗を疑う)"
        assert self.name != FORCED


def coverage_keys(sources: list[Source], j_keys: set, panel: str = MAIN_PANEL) -> tuple[frozenset, dict]:
    """panel の自然被覆の判定に使う key の和集合。spectral_derived からは J 構造を除く (規則の強制)。
    class1_reference は J-c1 でだけ数える。"""
    assert len(j_keys) > 0, "J 構造の key が空 (J 除外の規則が空振りする)"
    out, removed = set(), {}
    for s in sources:
        if s.kind == "class1_reference" and panel != "J-c1":
            continue
        k = set(s.keys)
        if s.kind == "spectral_derived":
            n0 = len(k)
            k -= j_keys
            removed[s.name] = n0 - len(k)
        out |= k
    return frozenset(out), removed


def rr_from_rank(rank: np.ndarray) -> np.ndarray:
    r = np.asarray(rank, float)
    return np.where((r >= 1) & (r <= MAX_RANK), 1.0 / np.maximum(r, 1), 0.0)


def covered_flags(queries: pd.DataFrame, panel: str, cover: frozenset) -> pd.Series:
    q = queries[queries["set"] == panel]
    assert len(q) > 0, f"panel {panel} の分子が 0"
    return pd.Series([bool(truth_keyset(s) & cover) for s in q["truth_smiles"]], index=q.index)


def ranks_from_candidates(cands: pd.DataFrame, queries: pd.DataFrame, panel: str, cover: frozenset,
                          declared: set) -> pd.Series:
    """分子 × 候補表 (qid / key / pos / source) → 正解の全順位 (0 = 候補に無い)。

    検査 (どれかに当たれば停止):
      - panel の分子が候補表に 1 行も無い (窓内候補 0 の分子は key = NaN・pos = 0・source = 宣言した候補源の行で明示する — R9)
      - 被覆内の分子に source = "forced" の行がある (B5)
      - 宣言していない source がある、被覆内の分子の正解行の source が宣言した候補源でない (B5)
    """
    q = queries[queries["set"] == panel]
    c = cands[cands["qid"].isin(q.index)]
    missing = set(q.index) - set(c["qid"])
    assert not missing, f"{panel}: 候補表に無い分子 {len(missing)} 件 (例 {sorted(missing)[:3]}) — 黙って 0 点にしない"
    bad_src = set(c["source"]) - declared - {FORCED}
    assert not bad_src, f"{panel}: 宣言していない候補源 {bad_src}"
    cov = covered_flags(queries, panel, cover)
    forced_cov = c[(c["source"] == FORCED) & c["qid"].map(cov)]
    assert len(forced_cov) == 0, (f"{panel}: 被覆内の分子に強制挿入行が {len(forced_cov)} 件 "
                                  f"({forced_cov['qid'].nunique()} 分子) — 強制挿入した pool の順位を自然被覆で数えている")
    tk = {u: truth_keyset(s) for u, s in zip(q.index, q["truth_smiles"])}
    real = c[c["pos"] > 0]
    is_t = np.array([k in tk[u] for u, k in zip(real["qid"], real["key"])], bool)
    hit = real[is_t]
    first = hit.sort_values("pos").drop_duplicates("qid")
    bad_t = first[first["qid"].map(cov) & ~first["source"].isin(declared)]
    assert len(bad_t) == 0, f"{panel}: 被覆内の正解行の source が宣言外 {len(bad_t)} 件"
    return first.set_index("qid")["pos"].reindex(q.index).fillna(0).astype(int)


def natural_table(queries: pd.DataFrame, ranks: pd.Series, cover: frozenset, panel: str) -> pd.DataFrame:
    """panel の全分子 (分母) について covered / rank / rr (自然被覆) を返す。

    ranks: index = qid、値 = 正解の全順位 (0 = 候補に無い)。**panel の全分子が必要** (欠けていれば停止 — R9)。
    被覆外の分子は順位があっても rr = 0。"""
    q = queries[queries["set"] == panel]
    cov = covered_flags(queries, panel, cover)
    r = ranks.reindex(q.index)
    assert r.notna().all(), f"{panel}: 順位表に無い分子 {int(r.isna().sum())} 件 — 黙って 0 点にしない"
    rank = r.astype(int).to_numpy()
    covered = cov.to_numpy()
    rr = rr_from_rank(rank) * covered
    t = pd.DataFrame({"covered": covered, "rank": rank, "rr": rr}, index=q.index)
    assert (t.loc[~t["covered"], "rr"] == 0).all()
    return t


def boot_ci(x: np.ndarray, rng) -> list[float]:
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float("nan")] * 2
    m = x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def loss_decomposition(t: pd.DataFrame) -> dict:
    """自然被覆モードの損失分解。L1 = 被覆外、L2 = 被覆内だが候補に無い (窓外)、L3 = 26 位以下、L4 = 2-25 位。
    恒等式 Σ 損失 / n = 1 − MRR に加え、独立な数え方と突き合わせる: L1 の分子割合 = 1 − 被覆率 (R-2 R13)。"""
    r, c = t["rank"].to_numpy(), t["covered"].to_numpy()
    loss = 1 - t["rr"].to_numpy()
    st = np.where(~c, "L1", np.where(r == 0, "L2", np.where(r > MAX_RANK, "L3", np.where(r >= 2, "L4", "hit1"))))
    share = {k: float(loss[st == k].sum() / len(t)) for k in ["L1", "L2", "L3", "L4"]}
    gap = abs(sum(share.values()) - (1 - t["rr"].mean()))
    assert gap < 1e-9, f"恒等式 gate 不通過: {gap}"
    assert abs(share["L1"] - (1 - c.mean())) < 1e-12, "L1 の損失 ≠ 1 − 被覆率"
    return {"share": share, "n_by_stage": {k: int((st == k).sum()) for k in ["L1", "L2", "L3", "L4", "hit1"]},
            "identity_gap": float(gap)}


def panel_metrics(queries, ranks: pd.Series, cover: frozenset, base_cover: frozenset, panel: str) -> dict:
    """1 arm × 1 panel の点推定 (分子ごとの値も返す — paired 用)。"""
    t = natural_table(queries, ranks, cover, panel)
    fixed = covered_flags(queries, panel, base_cover).to_numpy()
    rr_raw = rr_from_rank(t["rank"].to_numpy())
    return {"table": t, "fixed": fixed, "rr_raw": rr_raw,
            "natural_mrr25": float(t["rr"].mean()), "coverage": float(t["covered"].mean()),
            "mrr_given_c_fixed": float(rr_raw[fixed].mean()) if fixed.any() else float("nan"),
            "n_fixed_cover": int(fixed.sum())}


def forced_reference(queries, ranks: pd.Series, panel: str) -> dict:
    """参考値: 強制挿入モードの mrr_given_c (候補に正解がある分子の平均 rr)。J-e180 の前処理系比較用。"""
    q = queries[queries["set"] == panel]
    r = ranks.reindex(q.index)
    assert r.notna().all(), f"{panel}: 順位表に無い分子 {int(r.isna().sum())} 件"
    r = r.astype(int).to_numpy()
    rr = rr_from_rank(r)
    return {"mrr_given_c_forced": float(rr[r > 0].mean()), "rr_given_c": rr, "in_cand": r > 0}


def paired(queries, ranks_a, ranks_b, cover_a, cover_b=None, panel: str = MAIN_PANEL, seed: int = 0) -> dict:
    """arm A (ベースライン) → B の paired 差 (1 抽出 × 1 ranker seed)。B が候補源を増やした場合は
    「利得 (新たに被覆された分子)」と「希釈 (A の被覆集合の上での変化)」に分ける。差 = 利得 + 希釈。"""
    rng = np.random.default_rng(seed)
    cover_b = cover_a if cover_b is None else cover_b
    ta = natural_table(queries, ranks_a, cover_a, panel)
    tb = natural_table(queries, ranks_b, cover_b, panel)
    assert (ta.index == tb.index).all()
    d = tb["rr"].to_numpy() - ta["rr"].to_numpy()
    both_out = ~ta["covered"].to_numpy() & ~tb["covered"].to_numpy()
    assert (d[both_out] == 0).all(), "両 arm で被覆外の分子が paired 差に寄与している"
    new = tb["covered"].to_numpy() & ~ta["covered"].to_numpy()
    base = ta["covered"].to_numpy()
    gain = np.where(new, d, 0.0)
    dilution = np.where(base, d, 0.0)
    lost = ~tb["covered"].to_numpy() & base
    assert abs(d.mean() - gain.mean() - dilution.mean()) < 1e-12
    # 副: ベースライン被覆集合に固定した mrr_given_c の差
    raw_d = rr_from_rank(tb["rank"].to_numpy()) - rr_from_rank(ta["rank"].to_numpy())
    dfix = raw_d[base]
    return {"panel": panel, "n_mol": len(d), "diff": float(d.mean()), "diff_ci": boot_ci(d, rng), "d": d,
            "gain": float(gain.mean()), "gain_ci": boot_ci(gain, rng),
            "dilution": float(dilution.mean()), "dilution_ci": boot_ci(dilution, rng),
            "fixed_mrr_given_c_diff": float(dfix.mean()) if len(dfix) else float("nan"),
            "fixed_mrr_given_c_diff_ci": boot_ci(dfix, rng), "d_fixed": dfix,
            "d_fixed_full": np.where(base, raw_d, np.nan),   # 全分子の長さ (ベースライン被覆外は NaN) — 層別用
            "n_newly_covered": int(new.sum()), "n_lost_cover": int(lost.sum())}


def aggregate_over_extractions(per_ex: dict[str, dict], rng) -> dict:
    """同じ ranker seed の、抽出 seed ごとの paired 結果 {抽出: paired()} → 抽出で平均した差 (分子ごとに平均してから CI)。
    判定の単位 (R-2 B6): 1 ranker seed 対の「抽出平均の paired 差」。床も同じ単位で取る。"""
    ds = np.stack([v["d"] for v in per_ex.values()])
    dfix = np.stack([v["d_fixed"] for v in per_ex.values()]) if all(len(v["d_fixed"]) for v in per_ex.values()) else None
    d = ds.mean(0)
    out = {"n_extractions": len(per_ex), "diff": float(d.mean()), "diff_ci": boot_ci(d, rng),
           "diff_by_extraction": {e: v["diff"] for e, v in per_ex.items()},
           "gain": float(np.mean([v["gain"] for v in per_ex.values()])),
           "dilution": float(np.mean([v["dilution"] for v in per_ex.values()]))}
    if dfix is not None:
        df = dfix.mean(0)
        out["fixed_mrr_given_c_diff"] = float(df.mean())
        out["fixed_mrr_given_c_diff_ci"] = boot_ci(df, rng)
    return out


def truth_rank_from_candidates(cands: pd.DataFrame, queries: pd.DataFrame) -> pd.Series:
    """分子 × 候補の順位表 (qid / key / pos、pos は 1 始まり) → 正解の全順位 (無ければ 0)。由来は検査しない (診断用)。"""
    tk = {q: truth_keyset(s) for q, s in zip(queries.index, queries["truth_smiles"])}
    hit = cands[[k in tk.get(q, ()) for q, k in zip(cands["qid"], cands["key"])]]
    r = hit.groupby("qid")["pos"].min()
    return r.reindex(queries.index).fillna(0).astype(int)
