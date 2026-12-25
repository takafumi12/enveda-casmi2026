"""PROP-003 §2 #5-#9 / §3: 模擬組み込みの評価 (forward 類似度の表を入力に取る。外部コードは使わない)。

入力 fwd 表 (parquet): qid / pidx / model ∈ {ice, gl} / variant ∈ {main, decoy, adduct_swap} / sim (分子単位 = spectrum 平均、
予測失敗は NaN) / n_spec。variant=decoy は「候補 pidx の位置に decoy 構造の類似度を入れたもの」(故障注入 ii-a)。

規則 (事前登録 §2-3):
  - 並べ替え集合 = A の top-25 (cand_table.in_rerank)。正解が 26 位以下なら forward で救えない (rr は A のまま)
  - fwd z: model ごとに並べ替え集合内で z 化 (NaN は 0)、主 = ice / gl の z 平均 (R3)。単独は副
  - score = z(A) + λ·z(fwd)、同点は A の順位で解く。λ ∈ {0.25, 0.5, 1, 2}、J-alt で選んで J-np に・J-np で選んで J-alt に
  - 帰無: 並べ替え集合内で fwd z を候補間で permutation (200 回)
  - 判定層 = MSG 外 (正解が MSG に無い分子)。J-np の MSG 外 n < 30 なら J-np は符号のみ
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P003 = ROOT / "data/processed/p003"
LAMS = [0.25, 0.5, 1.0, 2.0]
K = 25
N_PERM = 200


def zwin(x: np.ndarray) -> np.ndarray:
    """窓内 z。NaN は 0、有効が 2 未満か分散 0 なら全 0。"""
    ok = np.isfinite(x)
    z = np.zeros(len(x))
    if ok.sum() >= 2:
        s = x[ok].std()
        if s > 0:
            z[ok] = (x[ok] - x[ok].mean()) / s
    return z


class Panel:
    """分子ごとの並べ替え集合を配列で持ち、λ と fwd z を与えると rr を返す。"""

    def __init__(self, ct: pd.DataFrame, mol: pd.DataFrame):
        self.mol = mol.reset_index(drop=True)
        self.groups = []
        rr_a = []
        rr_by = {}
        for qid, rank in zip(self.mol["qid"], self.mol["rank"]):
            rr_a.append(1.0 / rank if 1 <= rank <= K else 0.0)
        self.rr_a = np.array(rr_a)
        g = {k: v for k, v in ct[ct["in_rerank"]].groupby("qid")}
        for qid in self.mol["qid"]:
            v = g.get(qid)
            if v is None:
                self.groups.append(None)
                continue
            v = v.sort_values("a_pos")
            self.groups.append({"pidx": v["pidx"].to_numpy(), "za": zwin(v["a_score"].to_numpy(float)),
                                "truth": v["is_truth"].to_numpy(), "pos": v["a_pos"].to_numpy()})

    def fwd_z(self, fwd: dict, models=("ice", "gl")) -> list:
        """fwd = {model: {(qid, pidx): sim}} → 分子ごとの z 平均 (並べ替え集合の順)。"""
        out = []
        for qid, gr in zip(self.mol["qid"], self.groups):
            if gr is None:
                out.append(None)
                continue
            zs = [zwin(np.array([fwd[m].get((qid, p), np.nan) for p in gr["pidx"]], float)) for m in models]
            out.append(np.mean(zs, 0))
        return out

    def rr(self, zf: list, lam: float) -> np.ndarray:
        res = self.rr_a.copy()
        for i, (gr, z) in enumerate(zip(self.groups, zf)):
            if gr is None or z is None or not gr["truth"].any():
                continue
            s = gr["za"] + lam * z
            o = np.lexsort((gr["pos"], -s))           # score 降順、同点は A の順位
            r = int(np.flatnonzero(gr["truth"][o])[0]) + 1
            res[i] = 1.0 / r
        return res

    def harm(self, zf, lam):
        """hit1 から落ちた分子数 / 新たに hit1 になった分子数。"""
        new = self.rr(zf, lam)
        return int(((self.rr_a == 1) & (new < 1)).sum()), int(((self.rr_a < 1) & (new == 1)).sum())


def boot_ci(d, n=2000, seed=0):
    from casmi.metric import bootstrap_ci
    if len(d) == 0:
        return [float("nan"), float("nan")]
    return list(bootstrap_ci(np.asarray(d, float), n, seed))


def load_fwd(path: Path, variant: str):
    f = pd.read_parquet(path)
    f = f[f["variant"] == variant]
    return {m: {(q, int(p)): s for q, p, s in zip(g["qid"], g["pidx"], g["sim"])} for m, g in f.groupby("model")}


def evaluate(fwd_path: Path, out_path: Path, n_perm: int = N_PERM, models=("ice", "gl")):
    ct = pd.read_parquet(P003 / "cand_table.parquet")
    mol = pd.read_parquet(P003 / "mol_msg.parquet")
    sp = pd.read_parquet(P003 / "spectra_table.parquet")
    sp = sp[sp["covered"]]
    frac = (sp["n_ce"] == 0).groupby(sp["qid"]).mean()
    f_ = frac.reindex(mol["qid"]).to_numpy()
    ceil = pd.read_parquet(ROOT / "experiments/evidence/p002-ceiling/ceiling_molecules.parquet")
    nat = pd.Series(ceil["in_natural"].astype(bool).to_numpy(), index=(ceil["panel"] + ":" + ceil["molecule_id"]).to_numpy())
    assert mol["qid"].isin(nat.index).all(), "自然被覆フラグの欠落"
    mol["in_natural"] = nat.reindex(mol["qid"]).to_numpy()
    mol["ce_layer"] = np.select([f_ == 1, f_ == 0, (f_ > 0) & (f_ < 1)], ["missing", "known", "mixed"], "none")
    fwd = load_fwd(fwd_path, "main")
    assert set(models) <= set(fwd), f"model が揃わない: {set(fwd)}"
    n_fin = sum(np.isfinite(list(v.values())).sum() for v in fwd.values())
    assert n_fin > 0, "forward 類似度が全て NaN (配線切れ)"
    rng = np.random.default_rng(0)
    res = {"lams": LAMS, "panels": {}}
    P = {p: Panel(ct[ct["panel"] == p], mol[mol["panel"] == p]) for p in ["J-np", "J-alt"]}
    Z = {p: {"main": P[p].fwd_z(fwd, models), **{m: P[p].fwd_z(fwd, (m,)) for m in models}} for p in P}
    zkeys = ["main", *models]

    def layer_mask(pn, layer):
        m = P[pn].mol
        return {"all": np.ones(len(m), bool), "msg_out": ~m["in_msg"].to_numpy(), "msg_in": m["in_msg"].to_numpy(),
                **{f"msg_out_nn{b}": (~m["in_msg"] & (m["nn_band"] == b)).to_numpy() for b in ["<0.5", "0.5-0.8", "≥0.8"]},
                "judge": (m["in_natural"] & ~m["in_msg"]).to_numpy(),
                "forced_msg_out": (~m["in_natural"] & ~m["in_msg"]).to_numpy(),
                **{f"judge_nn{b}": (m["in_natural"] & ~m["in_msg"] & (m["nn_band"] == b)).to_numpy() for b in ["<0.5", "0.5-0.8", "≥0.8"]},
                **{f"judge_ce_{c}": (m["in_natural"] & ~m["in_msg"] & (m["ce_layer"] == c)).to_numpy() for c in ["missing", "known", "mixed"]},
                "msg_out_ce_missing": (~m["in_msg"] & (m["ce_layer"] == "missing")).to_numpy(),
                "msg_out_ce_known": (~m["in_msg"] & (m["ce_layer"] == "known")).to_numpy(),
                "msg_out_ce_mixed": (~m["in_msg"] & (m["ce_layer"] == "mixed")).to_numpy(),
                }[layer]

    layers = ["judge", "judge_nn<0.5", "judge_nn0.5-0.8", "judge_nn≥0.8", "judge_ce_missing", "judge_ce_known",
              "judge_ce_mixed", "forced_msg_out", "all", "msg_out", "msg_in", "msg_out_nn<0.5", "msg_out_nn0.5-0.8", "msg_out_nn≥0.8",
              "msg_out_ce_missing", "msg_out_ce_known", "msg_out_ce_mixed"]
    grid = {}
    for pn in P:
        grid[pn] = {}
        for zk in zkeys:
            for lam in LAMS:
                d = P[pn].rr(Z[pn][zk], lam) - P[pn].rr_a
                grid[pn][(zk, lam)] = d
    # λ 交差選択 (選択層 = MSG 外)
    sel = {}
    # 追記 (2026-10-03): 主判定は J-alt 主判定層内の 2-fold クロスフィット。記述用の層・故障注入・J-np の符号には
    # J-alt 主判定層全体で選んだ λ を使う。J-np 全層で選んだ λ は副
    jm = layer_mask("J-alt", "judge")
    sel["J-alt"] = sel["J-np"] = max(LAMS, key=lambda l: grid["J-alt"][("main", l)][jm].mean())
    lam_np_all = max(LAMS, key=lambda l: grid["J-np"][("main", l)].mean())
    folds = pd.read_parquet(P003 / "judge_folds.parquet").set_index("qid")["fold"]
    fj = folds.reindex(P["J-alt"].mol["qid"]).to_numpy()
    assert (np.isfinite(fj) == jm).all(), "judge_folds と主判定層が不一致"

    def crossfit(gd):
        """gd = {λ: 分子ごとの差}。fold f で選んだ λ を 1-f に適用し、差をつなげる。"""
        d = np.full(len(fj), np.nan); lam_used = {}
        for f in (0, 1):
            tr, te = jm & (fj == f), jm & (fj == 1 - f)
            lb = max(LAMS, key=lambda l: gd[l][tr].mean())
            d[te] = gd[lb][te]; lam_used[f"fit{f}->apply{1 - f}"] = lb
        return d[jm], lam_used

    cf_d, cf_lams = crossfit({l: grid["J-alt"][("main", l)] for l in LAMS})
    res["crossfit_judge"] = {"n_mol": int(jm.sum()), "n_eligible": int((jm & P["J-alt"].mol["has_covered"].to_numpy()).sum()),
                             "delta": float(cf_d.mean()), "ci95": boot_ci(cf_d), "lambdas": cf_lams}
    cf_null = []
    for _ in range(n_perm):
        zp = [None if z is None else rng.permutation(z) for z in Z["J-alt"]["main"]]
        gd = {l: P["J-alt"].rr(zp, l) - P["J-alt"].rr_a for l in LAMS}
        cf_null.append(float(crossfit(gd)[0].mean()))
    res["crossfit_judge"]["perm_null"] = {"q975": float(np.quantile(cf_null, 0.975)), "mean": float(np.mean(cf_null)), "n": n_perm}
    d_np = grid["J-alt"][("main", lam_np_all)][jm]
    res["secondary_lambda_from_J-np_all"] = {"lambda": lam_np_all, "delta_judge": float(d_np.mean()), "ci95": boot_ci(d_np)}
    for pn in P:
        lam = sel[pn]
        out = {"lambda_descriptive (J-alt 主判定層全体で選択)": lam, "layers": {}}
        for ly in layers:
            mk = layer_mask(pn, ly)
            d = grid[pn][("main", lam)][mk]
            out["layers"][ly] = {"n_mol": int(mk.sum()), "n_eligible": int((mk & P[pn].mol["has_covered"].to_numpy()).sum()), "mrr_a": float(P[pn].rr_a[mk].mean()) if mk.any() else None,
                                 "delta": float(d.mean()) if mk.any() else None, "ci95": boot_ci(d)}
        out["grid_msg_out"] = {f"{zk}@{lam_}": float(grid[pn][(zk, lam_)][layer_mask(pn, 'msg_out')].mean())
                               for zk in zkeys for lam_ in LAMS}
        out["grid_all"] = {f"{zk}@{lam_}": float(grid[pn][(zk, lam_)].mean()) for zk in zkeys for lam_ in LAMS}
        natv = P[pn].mol["in_natural"].to_numpy()
        dn = grid[pn][("main", lam)] * natv
        out["natural_mode_panel"] = {"n_mol": int(len(dn)), "mrr_a": float((P[pn].rr_a * natv).mean()),
                                     "delta": float(dn.mean()), "ci95": boot_ci(dn)}
        h = P[pn].harm(Z[pn]["main"], lam)
        out["hit1_lost"], out["hit1_gained"] = h
        # permutation 帰無 (主判定層)
        mk = layer_mask(pn, "judge")
        null = []
        for _ in range(n_perm):
            zp = [None if z is None else rng.permutation(z) for z in Z[pn]["main"]]
            null.append(float((P[pn].rr(zp, lam) - P[pn].rr_a)[mk].mean()))
        out["perm_null_judge"] = {"q975": float(np.quantile(null, 0.975)), "mean": float(np.mean(null)), "n": n_perm}
        res["panels"][pn] = out

    # 故障注入 (decoy / adduct_swap): 同じ λ で MSG 外・全層の差
    for v in ["decoy", "adduct_swap"]:
        try:
            fv = load_fwd(fwd_path, v)
        except Exception:
            fv = {}
        if not set(models) <= set(fv):
            res[f"fault_{v}"] = "missing"
            continue
        res[f"fault_{v}"] = {}
        for pn in P:
            zv = P[pn].fwd_z(fv, models)
            d = P[pn].rr(zv, sel[pn]) - P[pn].rr_a
            res[f"fault_{v}"][pn] = {ly: {"delta": float(d[layer_mask(pn, ly)].mean()), "ci95": boot_ci(d[layer_mask(pn, ly)])}
                                     for ly in ["judge", "all", "msg_out", "msg_in"]}

    # 予測失敗率 (正解 vs 誤答、予測対象 spectrum を持つ分子のみ)
    f = pd.read_parquet(fwd_path)
    f = f[f["variant"] == "main"]
    lab = ct[["qid", "pidx", "is_truth"]].drop_duplicates()
    f = f.merge(lab, on=["qid", "pidx"], how="inner")
    elig = set(mol.loc[mol["has_covered"], "qid"])
    f = f[f["qid"].isin(elig)]
    fail = {}
    for m, g in f.groupby("model"):
        a = ~np.isfinite(g.loc[g["is_truth"], "sim"].to_numpy())
        b = ~np.isfinite(g.loc[~g["is_truth"], "sim"].to_numpy())
        rng2 = np.random.default_rng(1)
        diffs = [rng2.choice(a, len(a)).mean() - rng2.choice(b, len(b)).mean() for _ in range(2000)]
        fail[m] = {"truth": float(a.mean()), "wrong": float(b.mean()),
                   "diff_ci95": [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))]}
    res["fail_rate"] = fail

    # 副: L4-noref の正解 vs 誤答 1 位の勝率 (主 fwd の z 平均で)
    pair = {}
    for pn in P:
        w = []
        for i, (gr, z) in enumerate(zip(P[pn].groups, Z[pn]["main"])):
            row = P[pn].mol.iloc[i]
            if gr is None or z is None or not row["L4_noref"] or row["in_msg"] or not row["in_natural"] or not row["has_covered"]:
                continue
            t = np.flatnonzero(gr["truth"])
            if len(t) == 0:
                continue
            zt, z1 = z[t[0]], z[0]
            w.append(1.0 if zt > z1 else 0.5 if zt == z1 else 0.0)
        pair[pn] = {"n": len(w), "win": float(np.mean(w)) if w else None, "ci95": boot_ci(w)}
    res["pair_win_L4noref_judge"] = pair
    json.dump(res, open(out_path, "w"), ensure_ascii=False, indent=1)
    return res


def decide(res: dict) -> dict:
    """§3 の事前登録規則 (主判定層 = J-alt の自然被覆内 ∩ MSG 外、λ は層内 2-fold クロスフィット — 追記 2026-10-03)。"""
    cf, jn = res["crossfit_judge"], res["panels"]["J-np"]
    if cf["n_eligible"] < 30:
        return {"J-alt_n": cf["n_eligible"], "gate0": "undecidable (J-alt n<30)"}
    n_np = jn["layers"]["judge"]["n_eligible"]
    np_layer = "judge" if n_np >= 30 else "all"
    np_sign = (jn["layers"][np_layer]["delta"] or 0) > 0
    c1 = cf["ci95"][0] > 0
    c2 = cf["delta"] > cf["perm_null"]["q975"]
    return {"J-alt_n": cf["n_eligible"], "J-np_n_judge": n_np, "J-alt_ci_excludes_0_pos": bool(c1), "J-alt_gt_perm_q975": bool(c2),
            "J-np_rule": "judge-layer sign" if n_np >= 30 else "n<30: all-layer sign (楽観側)", "J-np_same_sign": bool(np_sign),
            "gate0_pass_before_wiring_checks": bool(c1 and c2 and np_sign)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fwd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--models", default="ice,gl")
    a = ap.parse_args()
    r = evaluate(Path(a.fwd), Path(a.out), a.n_perm, tuple(a.models.split(",")))
    r["models"] = a.models
    r["decision"] = decide(r)
    json.dump(r, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(r["decision"], ensure_ascii=False, indent=1))
