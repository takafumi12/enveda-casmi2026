"""層別評価の層の定義 `strata_v1` (PROP-009 §1)。変えるときは版を上げる (STRATA_VERSION)。

単位は (分子 × 抽出)。基本は正解を見ずに決まる属性 (入力 spectrum・候補の性質) で、正解を見る属性
(化合物の種類・NP_Score・正解の到達性) は**診断用** (test では分からない) として `DIAGNOSTIC_AXES` に分ける。
spectrum 由来の層 (`SPECTRUM_AXES`: adduct・極性・CE・本数・質量・peak 数) は**抽出ごとに**割り当てる
(PROP-009 R-1 B1: t0 で固定して 3 抽出の rr を平均すると、抽出で本数等が変わる分子で層の対比が最大 2/3 薄まる)。

`report()` の gate: 各軸の層が unit を分割していること (定義外の層・欠損で停止)。n の合計 = 全体・加重平均 = 全体 MRR は
分割なら自明に成り立つ (検出できるのは定義外・欠損だけ — R-1 R7)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STRATA_VERSION = "strata_v1"
MIN_N = 30   # これ未満の層は「参考」
NB = 2000

POS_ADDUCTS = {"[M+H]+", "[M+Na]+", "[M+NH4]+"}
NEG_ADDUCTS = {"[M-H]-"}

# 化合物の種類 (domain EDA の SMARTS、experiments/evidence/analysis-eda-domain/code/s5.py と同じ定義)。
# 複数該当は優先順 (配糖体 > フラボノイド > テルペノイド様 > アルカロイド様) で 1 つに決める
SMARTS = {
    "glycoside": "[OX2;R1]1[CX4;R1]([OX2,NX3,SX2])[CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1][CX4;R1]1",
    "flavonoid": "[#8;R]1~[#6;R]2~[#6]~[#6]~[#6]~[#6]~[#6]~2~[#6;R]~[#6;R]~[#6;R]~1-,:[c]1[c][c][c][c][c]1",
    "isoflavonoid": "[#8;R]1~[#6;R]2~[#6]~[#6]~[#6]~[#6]~[#6]~2~[#6;R]~[#6;R](-,:[c]3[c][c][c][c][c]3)~[#6;R]~1",
    "alkaloid_like": "[#7;R;!$([#7]~[#6]=[#8]);!$([#7]-[#16](=O)=O);!$([#7]~[#8]);!$(n(:c):c=O)]",
}
CLASS_LEVELS = ["配糖体", "フラボノイド", "テルペノイド様", "アルカロイド様", "その他"]

AXES = {  # 軸 → 層の並び (表示順)
    "adduct": ["[M+H]+", "[M+Na]+", "[M+NH4]+", "その他正", "[M-H]-", "その他負"],
    "polarity": ["正のみ", "負のみ", "両方"],
    "ce": ["低 (≤25 eV)", "中", "高 (≥50 eV)", "多 CE 合成あり", "不明"],
    "n_spectra": ["1", "2-3", "≥4"],
    "mass": ["<300", "300-500", "500-800", "≥800"],
    "n_peaks": ["<10", "10-30", "≥30"],
    "compound_class": CLASS_LEVELS,
    "np_score": ["低", "中", "高"],
    "n_window": ["少", "中", "多"],
    "tims_ref": ["timsTOF 参照あり", "なし"],
    "reachability": ["候補に自然に入る", "入らない"],
}
DIAGNOSTIC_AXES = {"compound_class", "np_score", "reachability"}   # 正解を見る軸 (R-1 R1: 到達性も正解を見ている)
SPECTRUM_AXES = {"adduct", "polarity", "ce", "n_spectra", "mass", "n_peaks"}   # 抽出ごとに変わる軸
AXIS_LABEL = {"adduct": "adduct (主)", "polarity": "極性", "ce": "衝突エネルギー", "n_spectra": "spectrum 本数",
              "mass": "中性質量 (Da)", "n_peaks": "peak 数 (1% 以上、中央)", "compound_class": "化合物の種類 (診断用)",
              "np_score": "NP_Score 3 分位 (診断用)", "n_window": "質量窓の候補数 3 分位", "tims_ref": "参照の装置",
              "reachability": "正解の到達性 (診断用)"}


# ---------------------------------------------------------------- 1 分子の属性 → 層 (純関数、test 対象)
def adduct_level(adducts: list[str]) -> str:
    """分子の主 adduct (最多 spectrum、同数は名前順)。"""
    s = pd.Series(adducts)
    main = s.value_counts().sort_index().sort_values(ascending=False, kind="stable").index[0]
    if main in POS_ADDUCTS or main in NEG_ADDUCTS:
        return main
    return "その他正" if str(main).endswith("+") else "その他負"


def polarity_level(pols: list[str]) -> str:
    p = set(pols)
    if p == {"positive"}:
        return "正のみ"
    if p == {"negative"}:
        return "負のみ"
    return "両方"


def ce_level(ce_lists: list) -> str:
    """spectrum ごとの collision_energy_ev (list or None) → 分子の代表。多 CE 合成の spectrum が 1 本でもあれば「多 CE」。"""
    vals = []
    for v in ce_lists:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        v = [x for x in np.asarray(v, float) if np.isfinite(x)]
        if len(v) > 1:
            return "多 CE 合成あり"
        if len(v) == 1:
            vals.append(v[0])
    if not vals:
        return "不明"
    m = float(np.median(vals))
    return "低 (≤25 eV)" if m <= 25 else ("高 (≥50 eV)" if m >= 50 else "中")


def n_spectra_level(n: int) -> str:
    return "1" if n <= 1 else ("2-3" if n <= 3 else "≥4")


def mass_level(m: float) -> str:
    return "<300" if m < 300 else ("300-500" if m < 500 else ("500-800" if m < 800 else "≥800"))


def n_peaks_level(n: float) -> str:
    return "<10" if n < 10 else ("10-30" if n < 30 else "≥30")


_PATS = {}


def compound_class(smiles: str) -> str:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as D

    if not _PATS:
        _PATS.update({k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()})
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return "その他"
    if mol.HasSubstructMatch(_PATS["glycoside"]):
        return "配糖体"
    if mol.HasSubstructMatch(_PATS["flavonoid"]) or mol.HasSubstructMatch(_PATS["isoflavonoid"]):
        return "フラボノイド"
    el = {a.GetSymbol() for a in mol.GetAtoms()}
    n_c = sum(a.GetSymbol() == "C" for a in mol.GetAtoms())
    if ("N" not in el and "S" not in el and D.CalcNumAromaticRings(mol) == 0 and 10 <= n_c <= 40
            and D.CalcFractionCSP3(mol) >= 0.5 and D.CalcNumRings(mol) >= 1):
        return "テルペノイド様"
    if mol.HasSubstructMatch(_PATS["alkaloid_like"]):
        return "アルカロイド様"
    return "その他"


def tertile(x: pd.Series, edges: list[float] | None = None) -> tuple[pd.Series, list[float]]:
    """3 分位 (edges を渡せば固定値で切る)。"""
    if edges is None:
        edges = [float(np.quantile(x, 1 / 3)), float(np.quantile(x, 2 / 3))]
    lab = np.where(x <= edges[0], "低", np.where(x <= edges[1], "中", "高"))
    return pd.Series(lab, index=x.index), edges


# ---------------------------------------------------------------- 集計
def _boot(vals: np.ndarray, clusters: np.ndarray, rng) -> list[float]:
    """分子 (cluster) 単位の bootstrap の 95% CI (同じ分子の複数抽出は一緒に引く)。"""
    u, inv = np.unique(clusters, return_inverse=True)
    s = np.bincount(inv, weights=vals, minlength=len(u))
    c = np.bincount(inv, minlength=len(u)).astype(float)
    idx = rng.integers(0, len(u), (NB, len(u)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


MIN_CELL = 10   # 直接標準化の段の下限 (被覆内の分子数)。下回る段があれば値を出さない (R-2 B2)
MIN_LIB_SHARE = 0.05   # ライブラリで揃えるときの参照の段 = 被覆内の 5% 以上を占めるライブラリ (固定の集合)


def standardized(x: np.ndarray, lab: np.ndarray, ref_weights: dict, mol: np.ndarray | None = None,
                 w: np.ndarray | None = None, min_cell: int = MIN_CELL) -> float:
    """直接標準化: 段 (lab) ごとの平均を参照の重み ref_weights で平均する。
    **参照のどの段も、その層の中に被覆内の分子が min_cell 以上あること** (下回れば NaN)。段が欠けても重みを
    正規化し直さない (層ごとに別の推定量にならないように — R-2 B2)。w = bootstrap の重み (引かれた回数)。"""
    w = np.ones(len(x)) if w is None else w
    mol = np.arange(len(x)) if mol is None else mol
    num = 0.0
    for s_, wt in ref_weights.items():
        m = (lab == s_) & (w > 0)
        if len(np.unique(mol[m])) < min_cell:
            return float("nan")
        num += wt * (x[m] * w[m]).sum() / w[m].sum()
    return num / sum(ref_weights.values())


def window_adjusted(x: np.ndarray, win: np.ndarray, ref_weights: dict, mol=None, min_cell: int = 0) -> float:
    """窓の候補数 3 分位で直接標準化した平均 (互換のための薄い包み。min_cell=0 で段の下限なし)。"""
    return standardized(x, win, ref_weights, mol, None, min_cell)


def _adj_with_rest(x, lab, ref, mol, layer, rng, nb=400):
    """層 (layer = bool) と補集合の標準化値、その差と差の分子クラスタ bootstrap CI (R-2 R3)。"""
    a = standardized(x[layer], lab[layer], ref, mol[layer])
    b = standardized(x[~layer], lab[~layer], ref, mol[~layer])
    out = {"adj": a, "rest": b, "diff": a - b if np.isfinite(a) and np.isfinite(b) else float("nan")}
    if not np.isfinite(out["diff"]):
        return out
    u, inv = np.unique(mol, return_inverse=True)
    vals, la, lb = [], [], []
    for _ in range(nb):
        wts = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float)
        aa = standardized(x[layer], lab[layer], ref, mol[layer], wts[layer])
        bb = standardized(x[~layer], lab[~layer], ref, mol[~layer], wts[~layer])
        if np.isfinite(aa) and np.isfinite(bb):
            vals.append(aa - bb)
            la.append(aa)
    if len(vals) >= nb // 2:
        out["diff_ci"] = [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]
        out["adj_ci"] = [float(np.quantile(la, .025)), float(np.quantile(la, .975))]
    return out


def report(units: pd.DataFrame, seed: int = 0) -> dict:
    """層別の集計。units = 1 行 1 unit (分子 × 抽出)、列 qid / rr / covered / 層の軸 (AXES のうち存在するもの)。

    - spectrum 由来の層は unit (分子 × 抽出) ごとに割り当て済みのものを使い、抽出の中の層別を抽出で平均した形になる
      (unit を積み上げて層で平均 = 抽出ごとの層の n で重みづけた平均)。CI は分子でクラスタした bootstrap (R-1 B1)
    - 被覆内 (covered) の並べ替え品質 mrr_given_c と、窓の候補数 3 分位で**直接標準化した** mrr_given_c (`given_c_win_adj`)
      も出す: 被覆率の高い層は窓が大きく同式の競合が多いので、窓を揃えても残る差だけを「並べ替えの弱さ」と読む (R-1 B2)
    - gate: 各軸の層で unit が分割されている (定義外の層・欠損で停止)。n の合計 = 全体、加重平均 = 全体は分割なら自明に成り立つ
    """
    rng = np.random.default_rng(seed)
    assert units["rr"].notna().all() and units["covered"].notna().all()
    n = len(units)
    total = float(units["rr"].mean())
    cov = units["covered"].to_numpy(bool)            # ベースラインの被覆 (mrr_given_c はここに固定)
    cov_arm = units["covered_arm"].to_numpy(bool) if "covered_arm" in units else None
    if cov_arm is not None:
        assert not (cov & ~cov_arm).any(), "arm の被覆がベースラインの被覆を含まない (候補源を減らした arm は未対応)"
    rr = units["rr"].to_numpy(float)
    cl = units["qid"].to_numpy()
    win = units["n_window"].to_numpy() if "n_window" in units else None
    ref_w = None
    if win is not None:  # 参照 = 被覆内の unit 全体の窓分布
        vc = pd.Series(win[cov]).value_counts(normalize=True)
        ref_w = vc.to_dict()
    # 主ライブラリ (query lib) で揃える: 参照 = 被覆内の 5% 以上を占めるライブラリ (それ以外の unit は lib の調整から外す)
    lib = units["query_lib"].to_numpy().astype(object) if "query_lib" in units else None
    ref_lib = None
    if lib is not None:
        vc = pd.Series(lib[cov]).value_counts(normalize=True)
        keep = vc[vc >= MIN_LIB_SHARE]
        if len(keep) >= 2:
            ref_lib = (keep / keep.sum()).to_dict()
            lib = np.where(pd.Series(lib).isin(list(ref_lib)).to_numpy(), lib, "__other__")
        else:
            lib = None
    out = {"version": STRATA_VERSION, "n_units": n, "n_mol": int(units["qid"].nunique()), "mrr": total, "axes": {}}
    for ax in [a for a in AXES if a in units.columns]:
        levels = AXES[ax]
        col = units[ax].to_numpy()
        assert pd.Series(col).isin(levels).all(), f"{ax}: 定義外の層 {set(col) - set(levels)}"
        rows, n_sum, w_sum = [], 0, 0.0
        for lv in levels:
            m = col == lv
            k = int(m.sum())
            if k == 0:
                rows.append({"level": lv, "n_mol": 0, "n_units": 0})
                continue
            nm = int(pd.Series(cl[m]).nunique())
            r = {"level": lv, "n_units": k, "n_mol": nm, "mrr": float(rr[m].mean()), "ci": _boot(rr[m], cl[m], rng),
                 "reference_only": nm < MIN_N, "coverage": float(cov[m].mean()), "n_covered": int((m & cov).sum())}
            if cov_arm is not None:  # 被覆の増分 (arm 自身の候補源で新たに届いた unit) は別欄 (R-1 R2)
                r["coverage_arm"] = float(cov_arm[m].mean())
                r["n_newly_covered"] = int((m & cov_arm & ~cov).sum())
            mc = m & cov
            if mc.any():
                r["mrr_given_c"] = float(rr[mc].mean())
                r["mrr_given_c_ci"] = _boot(rr[mc], cl[mc], rng)
                r["given_c_n_mol"] = int(pd.Series(cl[mc]).nunique())
                r["given_c_reference_only"] = r["given_c_n_mol"] < MIN_N   # 参考の判定は被覆内の分子数で (R-2 B2)
                xs, ms = rr[cov], cl[cov]
                layer = m[cov]
                if win is not None and ax != "n_window":
                    o = _adj_with_rest(xs, win[cov], ref_w, ms, layer, rng)
                    r["given_c_win_adj"] = o["adj"]
                    if "adj_ci" in o:
                        r["given_c_win_adj_ci"] = o["adj_ci"]
                        r["win_adj_minus_rest"], r["win_adj_minus_rest_ci"] = o["diff"], o["diff_ci"]
                if lib is not None:
                    o = _adj_with_rest(xs, lib[cov], ref_lib, ms, layer, rng)
                    r["given_c_lib_adj"] = o["adj"]
                    if "adj_ci" in o:
                        r["given_c_lib_adj_ci"] = o["adj_ci"]
                        r["lib_adj_minus_rest"], r["lib_adj_minus_rest_ci"] = o["diff"], o["diff_ci"]
            rows.append(r)
            n_sum += k
            w_sum += rr[m].sum()
        assert n_sum == n, f"{ax}: 層の unit の合計 {n_sum} ≠ {n}"
        assert abs(w_sum / n - total) < 1e-9, f"{ax}: 層別 MRR の加重平均 ≠ 全体"
        out["axes"][ax] = {"label": AXIS_LABEL.get(ax, ax), "diagnostic": ax in DIAGNOSTIC_AXES,
                           "spectrum_derived": ax in SPECTRUM_AXES, "levels": rows}
    if ref_w is not None:
        out["window_reference_weights"] = {str(k): float(v) for k, v in ref_w.items()}
    if ref_lib is not None:
        out["library_reference_weights"] = {str(k): float(v) for k, v in ref_lib.items()}
    out["min_cell"] = MIN_CELL
    return out


def json_safe(o):
    """NaN / inf → None (標準の JSON にする。NaN 入りはブラウザの JSON.parse が落ちてダッシュボードが空になる)。"""
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def report_paired(units: pd.DataFrame, seed: int = 0) -> dict:
    """units の列 d (分子 × 抽出ごとの paired 差) → 軸 × 層の平均差と分子クラスタ CI。"""
    rng = np.random.default_rng(seed)
    d = units["d"].to_numpy(float)
    dfix = units["d_fixed"].to_numpy(float) if "d_fixed" in units else None
    cl = units["qid"].to_numpy()
    out = {"version": STRATA_VERSION, "n_units": len(units), "n_mol": int(units["qid"].nunique()),
           "diff": float(d.mean()), "axes": {}}
    for ax in [a for a in AXES if a in units.columns]:
        col = units[ax].to_numpy()
        assert pd.Series(col).isin(AXES[ax]).all(), f"{ax}: 定義外の層"
        rows = []
        for lv in AXES[ax]:
            m = col == lv
            if not m.any():
                rows.append({"level": lv, "n_mol": 0, "n_units": 0})
                continue
            nm = int(pd.Series(cl[m]).nunique())
            row = {"level": lv, "n_units": int(m.sum()), "n_mol": nm, "diff": float(d[m].mean()),
                   "ci": _boot(d[m], cl[m], rng), "reference_only": nm < MIN_N}
            if dfix is not None:  # ベースラインの被覆集合に固定した mrr_given_c の差 (被覆の増分を含まない — R-1 R2)
                mf = m & np.isfinite(dfix)
                if mf.any():
                    row["diff_fixed"] = float(dfix[mf].mean())
                    row["diff_fixed_ci"] = _boot(dfix[mf], cl[mf], rng)
            rows.append(row)
        out["axes"][ax] = {"label": AXIS_LABEL.get(ax, ax), "diagnostic": ax in DIAGNOSTIC_AXES,
                           "spectrum_derived": ax in SPECTRUM_AXES, "levels": rows}
    return out


# ---------------------------------------------------------------- 構築 (panel の分子 × 抽出 → 層の表)
TIMS_LIBS = ("enveda-180", "enveda-np-examples")
PANELS = ("J-alt", "J-np", "J-c1")
EXTRACTION_DIRS = {"t0": "data/processed/p002", "t101": "data/processed/p005_rs101", "t102": "data/processed/p005_rs102"}


def spectrum_axes(qs: pd.DataFrame) -> pd.DataFrame:
    """1 抽出の query spectrum 表 (qid / adduct / pol / ce / nm / npk) → spectrum 由来の層 (正解を見ない)。"""
    g = qs.groupby("qid")
    s = pd.DataFrame(index=sorted(qs["qid"].unique()))
    s["adduct"] = g["adduct"].apply(lambda x: adduct_level(list(x)))
    s["polarity"] = g["pol"].apply(lambda x: polarity_level(list(x)))
    s["ce"] = g["ce"].apply(lambda x: ce_level(list(x)))
    s["n_spectra"] = g.size().map(n_spectra_level)
    s["mass"] = g["nm"].median().map(mass_level)
    s["n_peaks"] = g["npk"].median().map(n_peaks_level)
    return s


def build_strata_v1(root, extraction: str = "t0", edges: dict | None = None,
                    queries: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """panel (J-alt / J-np / J-c1) の分子に、ある抽出 (t0 / t101 / t102) での strata_v1 の層を割り当てる。

    返り値 = (層の表 [index qid]、3 分位の境界)。境界は t0 で決めて他の抽出にも同じ値を使う (edges を渡す)。
    queries を渡すと正解 (truth_smiles) をそれで差し替える (正解を見ない軸が変わらないことの故障注入テスト用)。"""
    from pathlib import Path

    from casmi.pool import neutral_mass
    from casmi.spectra import Store

    root = Path(root)
    d = root / EXTRACTION_DIRS[extraction]
    q = (queries if queries is not None else pd.read_parquet(root / "data/processed/p002/queries.parquet").set_index("qid"))
    q = q[q["set"].isin(PANELS)]
    qs = pd.read_parquet(d / "query_spectra.parquet")
    qs = qs[qs["qid"].isin(q.index)]
    q = q.loc[sorted(qs["qid"].unique())]          # t101 / t102 は J-alt だけ
    meta = pd.read_parquet(root / "data/processed/train_meta.parquet",
                           columns=["adduct", "ionization_mode", "collision_energy_ev", "precursor_mz"])
    st = Store()
    m = meta.iloc[qs["row"].to_numpy()].reset_index(drop=True)
    qs = qs.reset_index(drop=True).assign(adduct=m["adduct"], pol=m["ionization_mode"], ce=m["collision_energy_ev"],
                                          nm=neutral_mass(m["precursor_mz"].to_numpy(), m["adduct"]),
                                          npk=np.diff(st.off)[qs["row"].to_numpy()])
    s = spectrum_axes(qs).reindex(q.index)
    # 候補 (窓) の性質: その抽出の候補表 (強制挿入行は数えない)
    cand = pd.read_parquet(d / "cand.parquet", columns=["qid", "pidx"])
    pool = pd.read_parquet(root / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["key", "j_group"])
    cand = cand[cand["qid"].isin(q.index) & (pool["j_group"].to_numpy()[cand["pidx"].to_numpy()] < 0)]
    nwin = cand.groupby("qid").size().reindex(q.index).fillna(0)
    rows = pd.read_parquet(root / "data/processed/splits/split_v2/rows.parquet", columns=["row", "fold"])
    groups = pd.read_parquet(root / "data/processed/splits/split_v2/groups.parquet", columns=["normalized_smiles", "metric_key"])
    tm = pd.read_parquet(root / "data/processed/train_meta.parquet", columns=["ingest_lib", "normalized_smiles"])
    tims_rows = tm["ingest_lib"].isin(TIMS_LIBS).to_numpy() & rows["fold"].isin(list("01234")).to_numpy()
    tims_keys = set(groups.set_index("normalized_smiles")["metric_key"].reindex(tm.loc[tims_rows, "normalized_smiles"].unique()))
    ck = cand.assign(key=pool["key"].to_numpy()[cand["pidx"].to_numpy()])
    has_tims = ck.assign(t=ck["key"].isin(tims_keys)).groupby("qid")["t"].any().reindex(q.index).fillna(False)
    s["tims_ref"] = np.where(has_tims, "timsTOF 参照あり", "なし")
    # 以下は正解構造の属性 (診断用)
    s["compound_class"] = [compound_class(t.split(",")[0]) for t in q["truth_smiles"]]
    pan = pd.read_parquet(root / "data/processed/splits/split_v2/panels.parquet")
    pan.index = pan["panel"] + ":" + pan["molecule_id"]
    gk = pd.read_parquet(root / "data/processed/splits/split_v2/groups.parquet", columns=["group_id", "np_score"])
    nps_by_group = gk.groupby("group_id")["np_score"].max()
    nps = q["group_id"].map(nps_by_group)       # 正解 (group) の NP_Score。queries の差し替えに追従する
    ceil = pd.read_parquet(root / "experiments/evidence/p002-ceiling/ceiling_molecules.parquet")
    ceil.index = ceil["panel"] + ":" + ceil["molecule_id"]
    # J-c1 は class 1 の模擬で、自構造は jc1_reference (学習ライブラリ側) として候補に入る (PROP-005 R10 と同じ規則)
    reach = ceil["in_natural"].reindex(q.index).fillna(False).astype(bool) | (q["set"] == "J-c1")
    s["reachability"] = np.where(reach, "候補に自然に入る", "入らない")
    edges = {} if edges is None else edges
    s["np_score"] = ""
    s["n_window"] = ""
    for p in PANELS:
        idx = q.index[q["set"] == p]
        if len(idx) == 0:
            continue
        e = edges.get(p, {})
        lab, e1 = tertile(nps.loc[idx], e.get("np_score"))
        s.loc[idx, "np_score"] = lab
        lab2, e2 = tertile(nwin.loc[idx], e.get("n_window"))
        s.loc[idx, "n_window"] = lab2.map({"低": "少", "中": "中", "高": "多"})
        edges[p] = {"np_score": e1, "n_window": e2}
    assert s.notna().all().all() and (s != "").all().all(), "層の割り当てに欠損"
    s["panel"] = q["set"]
    s["extraction"] = extraction
    return s, edges
