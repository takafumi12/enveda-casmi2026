#!/usr/bin/env python3
"""PROP-002: A の query 表 (panel 分子 + ranker 学習用の fold 分子) を作る。

出力 (data/processed/p002/):
  queries.parquet        qid / set (panel 名 or "train") / molecule_id / group_id / fold / query_lib / truth_smiles / n_spectra
  query_spectra.parquet  qid / row
学習分子は fold 0-4 の group から抽出 (T-iso と J の group は除く)。抽出規則は split_v2 の panel と同じ:
  適格 spectrum = test の 10 adduct・|precursor_error_ppm| ≤ 10・label 衝突でない (timsTOF は base peak ≥ 1000)、
  1 分子 = (構造, query lib) — lib は適格 spectrum 最多の lib、k は lognormal(中央 3, σ 0.668)、≤16。
fold ごとに timsTOF query の分子 N_TIMS、非 timsTOF query の分子 N_OTHER (NP 層を半数まで優先)。

参照モード `mode` (§2.1 #3、司令決定 10-02):
  c2 = 自分の構造を library 参照から除く (J-np / J-e180 / J-alt / T-iso と学習分子の半分)
  c1 = 自分の構造の **query と別 lib の** spectrum を library 参照に残す (J-c1 と学習分子の半分)
学習分子の c1/c2 は seed 固定 (MODE_SEED) で**実効** 50/50 (分子数)。c1 は「自構造の別 lib 参照を持つ」分子に限る
(旧版は全体を 50/50 に割り、c1 の 79% が別 lib 参照を持たず実効 ~10% だった)。比率は test 配分が非公開のための事前固定の中立値 (根拠なし)。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.metric import strip_stereo_smiles  # noqa: E402
from casmi.pool import ADDUCT_SHIFT, SPLIT_DIR  # noqa: E402

SEED = 20261003
TIMS = ["enveda-180", "enveda-np-examples"]
N_TIMS, N_OTHER = 1500, 3000
K_MED, K_SIGMA, K_MAX = 3.0, 0.668, 16
OUT = ROOT / "data" / "processed" / "p002"
MODE_SEED = 20261004


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    panels = pd.read_parquet(SPLIT_DIR / "panels.parquet")
    ps = pd.read_parquet(SPLIT_DIR / "panel_spectra.parquet")
    rows = pd.read_parquet(SPLIT_DIR / "rows.parquet")
    ex = pd.read_parquet(SPLIT_DIR / "excluded_rows.parquet")
    g = pd.read_parquet(SPLIT_DIR / "groups.parquet", columns=["group_id", "normalized_smiles", "np_layer"])
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                           columns=["row", "adduct", "precursor_error_ppm", "base_peak_intensity", "normalized_smiles"])
    meta_pol = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "ionization_mode"])

    # ---- panel 分子
    pq = panels.assign(qid=panels["panel"] + ":" + panels["molecule_id"], set=panels["panel"])
    pq = pq.merge(rows[["group_id", "fold"]].drop_duplicates("group_id"), on="group_id", how="left")
    pspec = pq[["qid", "molecule_id"]].merge(ps, on="molecule_id")[["qid", "row"]]

    # ---- 学習分子
    r = rows.merge(meta, on="row")
    elig = (r["adduct"].isin(list(ADDUCT_SHIFT)) & (r["precursor_error_ppm"].abs() <= 10.0)
            & ~r["label_conflict"] & ~r["row"].isin(ex["row"]) & r["fold"].isin(list("01234")))
    tims = r["ingest_lib"].isin(TIMS)
    elig &= ~tims | (r["base_peak_intensity"].fillna(0) >= 1000.0)
    tiso_g = set(panels.loc[panels["panel"] == "T-iso", "group_id"])
    r = r[elig & ~r["group_id"].isin(tiso_g)].copy()
    r["tims"] = r["ingest_lib"].isin(TIMS)
    npl = g.drop_duplicates("group_id").set_index("group_id")["np_layer"]
    mols, spec = [], []
    for f in "01234":
        rf = r[r["fold"] == f]
        for is_tims, n_target in [(True, N_TIMS), (False, N_OTHER)]:
            sub = rf[rf["tims"] == is_tims]
            cnt = sub.groupby(["group_id", "ingest_lib"]).size().reset_index(name="n")
            cnt = cnt.sort_values(["group_id", "n", "ingest_lib"], ascending=[True, False, True]) \
                .drop_duplicates("group_id")
            gids = cnt["group_id"].to_numpy()
            is_np = npl.reindex(gids).fillna(False).to_numpy(bool)
            n_np = min(int(is_np.sum()), n_target // 2)
            pick = np.concatenate([rng.choice(gids[is_np], n_np, replace=False),
                                   rng.choice(gids[~is_np], n_target - n_np, replace=False)])
            lib_of = dict(zip(cnt["group_id"], cnt["ingest_lib"]))
            ks = np.clip(np.rint(rng.lognormal(np.log(K_MED), K_SIGMA, len(pick))).astype(int), 1, K_MAX)
            by = sub.groupby("group_id")
            for gid, k in zip(sorted(pick.tolist()), ks):
                cand = by.get_group(gid)
                cand = cand[cand["ingest_lib"] == lib_of[gid]].sort_values("row")
                take = cand.iloc[np.sort(rng.choice(len(cand), min(int(k), len(cand)), replace=False))]
                truth = sorted({strip_stereo_smiles(s) for s in take["normalized_smiles"]})
                assert all(truth)
                qid = f"train:{'t' if is_tims else 'o'}{gid:06d}"
                mols.append({"qid": qid, "set": "train", "molecule_id": qid.split(":")[1], "group_id": gid,
                             "fold": f, "query_lib": lib_of[gid], "truth_smiles": ",".join(truth),
                             "n_spectra": len(take)})
                spec.extend({"qid": qid, "row": int(x)} for x in take["row"])
    tq = pd.DataFrame(mols)
    assert not tq["qid"].duplicated().any()
    pq["mode"] = np.where(pq["set"] == "J-c1", "c1", "c2")

    # ---- c1/c2 の割り当て (実効 50/50、司令決定 10-02 checkpoint ②)
    # c1 の母集団 = 「自構造の別 lib の参照 (fold 0-4・excluded 除く・query と同じ極性) を持つ」分子。
    # 抽出済みの学習分子では該当が ~21% しかない (旧版は全体を 50/50 に割り、実効 c1 は ~10%) ので、
    # 該当分子を fold ごとに追加抽出して c1 = c2 = N_MODE にそろえ、c2 は非該当の抽出済み分子から選ぶ。
    mrng = np.random.default_rng(MODE_SEED)
    pol_of = meta_pol.set_index("row")["ionization_mode"]
    ref = rows[rows["fold"].isin(list("01234")) & ~rows["row"].isin(ex["row"])][["row", "group_id", "ingest_lib"]]
    ref = ref.assign(pol=pol_of.reindex(ref["row"]).to_numpy())
    ref_libpol = ref.groupby("group_id")[["ingest_lib", "pol"]].apply(lambda d: set(zip(d["ingest_lib"], d["pol"])))
    spec_df = pd.DataFrame(spec)
    qpol = spec_df.assign(pol=pol_of.reindex(spec_df["row"]).to_numpy()).groupby("qid")["pol"].agg(set)

    def eligible(gid, lib, pols):
        return any(l != lib and p in pols for l, p in ref_libpol.get(gid, set()))

    tq["c1_ok"] = [eligible(g_, l_, qpol[q_]) for g_, l_, q_ in zip(tq["group_id"], tq["query_lib"], tq["qid"])]
    n_mode = len(tq) // 2
    base_c1 = tq[tq["c1_ok"]]
    need = n_mode - len(base_c1)
    extra_m, extra_s = [], []
    if need > 0:
        used = set(tq["group_id"]) | tiso_g
        rr = r[~r["group_id"].isin(used)]
        per_fold = [need // 5 + (1 if i < need % 5 else 0) for i in range(5)]
        for f, nf in zip("01234", per_fold):
            rf = rr[rr["fold"] == f]
            cnt = rf.groupby(["group_id", "ingest_lib"]).size().reset_index(name="n")
            # query lib 候補 = 別 lib に同極性の参照がある (lib, 極性) を持つもの
            ok = []
            pols_gl = rf.assign(pol=pol_of.reindex(rf["row"]).to_numpy()).groupby(["group_id", "ingest_lib"])["pol"].agg(set)
            for (gid, lib), ps_ in pols_gl.items():
                if eligible(gid, lib, ps_):
                    ok.append((gid, lib))
            okdf = pd.DataFrame(ok, columns=["group_id", "ingest_lib"]).merge(cnt, on=["group_id", "ingest_lib"])
            okdf = okdf.sort_values(["group_id", "n", "ingest_lib"], ascending=[True, False, True]).drop_duplicates("group_id")
            assert len(okdf) >= nf, f"fold {f}: c1 該当の追加候補 {len(okdf)} < {nf}"
            pick = okdf.iloc[np.sort(mrng.choice(len(okdf), nf, replace=False))]
            ks = np.clip(np.rint(mrng.lognormal(np.log(K_MED), K_SIGMA, len(pick))).astype(int), 1, K_MAX)
            by = rf.groupby("group_id")
            for (gid, lib), k in zip(pick[["group_id", "ingest_lib"]].itertuples(index=False), ks):
                cand = by.get_group(gid)
                cand = cand[cand["ingest_lib"] == lib].sort_values("row")
                # 別 lib に参照がある極性の spectrum だけを query に使う
                okp = {p for l, p in ref_libpol.get(gid, set()) if l != lib}
                cand = cand[pol_of.reindex(cand["row"]).isin(okp).to_numpy()]
                take = cand.iloc[np.sort(mrng.choice(len(cand), min(int(k), len(cand)), replace=False))]
                truth = sorted({strip_stereo_smiles(x) for x in take["normalized_smiles"]})
                is_tims = lib in TIMS
                qid = f"train:{'t' if is_tims else 'o'}{gid:06d}"
                extra_m.append({"qid": qid, "set": "train", "molecule_id": qid.split(":")[1], "group_id": gid,
                                "fold": f, "query_lib": lib, "truth_smiles": ",".join(truth), "n_spectra": len(take),
                                "c1_ok": True})
                extra_s.extend({"qid": qid, "row": int(x)} for x in take["row"])
    c2_pool = tq[~tq["c1_ok"]].sort_values("qid")
    c2 = c2_pool.iloc[np.sort(mrng.choice(len(c2_pool), n_mode, replace=False))]
    tq = pd.concat([base_c1.assign(mode="c1"), pd.DataFrame(extra_m).assign(mode="c1"), c2.assign(mode="c2")],
                   ignore_index=True).sort_values("qid").reset_index(drop=True)
    assert not tq["qid"].duplicated().any()
    spec = [x for x in spec if x["qid"] in set(tq["qid"])] + extra_s
    print(f"c1: 抽出済みの該当 {len(base_c1):,} + 追加 {len(extra_m):,} / c2: {len(c2):,} (非該当 {len(c2_pool):,} から)")
    cols = ["qid", "set", "molecule_id", "group_id", "fold", "query_lib", "truth_smiles", "n_spectra", "mode"]
    q = pd.concat([pq[cols], tq[cols]], ignore_index=True)
    qs = pd.concat([pspec, pd.DataFrame(spec)], ignore_index=True)
    assert not qs["row"].isin(ex["row"]).any(), "excluded_rows が query に混入"
    q.to_parquet(out / "queries.parquet", index=False)
    qs.to_parquet(out / "query_spectra.parquet", index=False)
    print(q.groupby(["set", "mode"]).agg(n=("qid", "size"), spec=("n_spectra", "mean")))


if __name__ == "__main__":
    main()
