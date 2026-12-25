"""PROP-093 起案時の前提の数え (記述、重みを使わない)。

1. panel (MB116・E180 1,572) の正解が train (= engine 2 の類縁の参照 library) に入っているか (metric key、label_keys.parquet)
2. 分子ごとの極性の構成 (負イオンだけの分子の数 = 腕 a2 の対象) — J-np (np-examples)・MB116・E180
3. engine 2 の代表 spectrum の数の上限 (構造の数: 全体・正・負) = MS2DS で埋め込む本数の見積
4. J-np・E180 の兄弟 (PROP-048 の定義、train の構造との Tc 最大 ≥ 0.7) の有無の数
出力: experiments/evidence/p093-prep/prep.json
--review (設計レビュー B2・R2・R7 の数え) → experiments/evidence/p093-prep/prep_review.json:
5. J-np の分子数を metric key で数え直す (R7)
6. J-np の正解が MS2DS の学習に入っている割合の代理 (B2): metric key が train の gnps・massbank・mona・pluskal_ms2 (MSnLib)
   のどれかの行にあるか (主の代理 = MS2DS の学習元 4 つ)。上側の代理として riken・msdial・spectraverse を足した版も
7. E180・MB116 の正解が pool_v1 の ±10 ppm 窓 (spectrum ごとの中性質量の窓の和集合、casmi.pool.MassIndex) に入る数 (R2)
--v5 (承認メモ v5 の「学習外の構造 ≥ 2,000」の代理) → experiments/evidence/p093-prep/prep_v5.json:
8. train の構造のうち、MS2DS の学習元の代理 (gnps・massbank・mona・pluskal_ms2、上側 + riken・msdial・spectraverse) に
   無い構造の数と、その spectrum の装置
--v5r2 (設計レビュー R2 の B1・R7) → experiments/evidence/p093-prep/prep_v5r2.json:
9. 学習外の代理の構造の spectrum の adduct の構成、test の 10 種 (casmi.pool.ADDUCT_SHIFT) に絞った後の構造・spectrum の数、
   np-examples の adduct の配分 (重みの目標)、e180np (split_v2 の j_layer) の学習外の構造の数
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p093_prep.py [--review | --v5 | --v5r2]
"""
from __future__ import annotations

import json
import os

import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.realpath(os.path.join(ROOT, "data"))
PAN = os.path.join(DATA, "processed/p033/panels")
OUT = os.path.join(ROOT, "experiments/evidence/p093-prep")


def polarity_mix(df: pd.DataFrame, key: str) -> dict:
    g = df.groupby(key).ionization_mode.agg(lambda s: "+".join(sorted(set(s))))
    return {k: int(v) for k, v in g.value_counts().items()}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    lk = pd.read_parquet(os.path.join(DATA, "processed/label_keys.parquet"), columns=["metric_key"])
    train_keys = set(lk.metric_key.dropna())
    assert len(train_keys) > 200_000, "train の metric key が読めていない"
    out: dict = {"train_metric_keys": len(train_keys)}

    tr = pq.read_table(os.path.join(DATA, "raw/train.parquet"),
                       columns=["inchikey14", "ionization_mode", "ingest_lib"]).to_pandas()
    assert len(tr) > 2_000_000
    out["train_rows"] = len(tr)
    out["reps_upper"] = {"all": int(tr.inchikey14.nunique()),
                         "pos": int(tr[tr.ionization_mode == "positive"].inchikey14.nunique()),
                         "neg": int(tr[tr.ionization_mode == "negative"].inchikey14.nunique())}
    out["reps_upper"]["sum"] = sum(out["reps_upper"].values())
    npx = tr[tr.ingest_lib == "enveda-np-examples"]
    out["J-np"] = {"n_mol": int(npx.inchikey14.nunique()), "n_spec": len(npx),
                   "polarity": polarity_mix(npx, "inchikey14")}

    sib = pd.read_parquet(os.path.join(DATA, "processed/p048/sib.parquet"))
    tm = pd.read_parquet(os.path.join(DATA, "processed/p048/tasks_meta.parquet"), columns=["k", "panel", "molecule_id"])
    for name, dirs in (("MB116", ["mb116"]), ("E180", ["e180_400", "e180_rest1172"])):
        te = pd.concat([pd.read_parquet(os.path.join(PAN, d, "test.parquet"), columns=["molecule_id", "ionization_mode"])
                        for d in dirs])
        tru = pd.concat([pd.read_parquet(os.path.join(PAN, d, "truth.parquet")) for d in dirs])
        assert len(tru) == te.molecule_id.nunique() > 0
        rec = {"n_mol": len(tru), "truth_in_train": int(tru.key.isin(train_keys).sum()),
               "polarity": polarity_mix(te, "molecule_id")}
        if name == "E180":
            s = tm[tm.panel == "E180"].merge(sib[["k", "tc_max"]], on="k")
            assert set(s.molecule_id) == set(tru.molecule_id), "兄弟の表と E180 の分子が食い違う"
            rec["sib_tc_max_ge_0.7"] = int((s.tc_max >= 0.7).sum())
        out[name] = rec
    s = tm[tm.panel == "J-np"].merge(sib[["k", "tc_max"]], on="k")
    assert len(s) == 250
    out["J-np"]["sib_tc_max_ge_0.7"] = int((s.tc_max >= 0.7).sum())
    json.dump(out, open(os.path.join(OUT, "prep.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


MS2DS_LIBS = ("gnps", "massbank", "mona", "pluskal_ms2")
UPPER_LIBS = MS2DS_LIBS + ("riken", "msdial", "spectraverse")


def review() -> None:
    import sys
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from casmi.pool import MassIndex, neutral_mass

    lk = pd.read_parquet(os.path.join(DATA, "processed/label_keys.parquet"), columns=["normalized_smiles", "metric_key"])
    k_of = dict(zip(lk.normalized_smiles, lk.metric_key))
    tr = pq.read_table(os.path.join(DATA, "raw/train.parquet"), columns=["normalized_smiles", "ingest_lib"]).to_pandas()
    tr["key"] = tr.normalized_smiles.map(k_of)
    assert tr.key.notna().mean() > 0.99, "train の metric key の引き当てが少ない"
    libs_of = tr.dropna(subset=["key"]).groupby("key").ingest_lib.agg(lambda x: frozenset(x))
    jk = sorted(set(tr.loc[tr.ingest_lib == "enveda-np-examples", "key"].dropna()))
    assert len(jk) > 200
    out: dict = {"J-np": {"n_mol_metric_key": len(jk)}}
    ls = libs_of.reindex(jk)
    main_l = ls.map(lambda f: bool(f & set(MS2DS_LIBS)))
    up_l = ls.map(lambda f: bool(f & set(UPPER_LIBS)))
    only_np = ls.map(lambda f: f == frozenset({"enveda-np-examples"}))
    out["J-np"]["ms2ds_learned_proxy"] = {"in_4libs": int(main_l.sum()), "not_in_4libs": int((~main_l).sum()),
                                          "in_upper7": int(up_l.sum()), "not_in_upper7": int((~up_l).sum()),
                                          "only_np_examples": int(only_np.sum()),
                                          "by_lib": {l: int(ls.map(lambda f, l=l: l in f).sum()) for l in UPPER_LIBS}}
    # 兄弟 (p048、molecule_id = 構造) と学習外の交差
    sib = pd.read_parquet(os.path.join(DATA, "processed/p048/sib.parquet"))
    tm = pd.read_parquet(os.path.join(DATA, "processed/p048/tasks_meta.parquet"), columns=["k", "panel", "tsmi"])
    jt = tm[tm.panel == "J-np"].merge(sib[["k", "tc_max"]], on="k")
    jt["key"] = jt.tsmi.map(k_of)
    if jt.key.notna().all():
        jt["learned"] = jt.key.map(dict(zip(jk, main_l.values)))
        out["J-np"]["not_learned_x_sib"] = {"sib": int(((jt.learned == False) & (jt.tc_max >= 0.7)).sum()),  # noqa: E712
                                            "nosib": int(((jt.learned == False) & (jt.tc_max < 0.7)).sum())}  # noqa: E712
    else:
        out["J-np"]["not_learned_x_sib"] = f"tsmi の key 引き当て欠け {int(jt.key.isna().sum())}"

    pool = pd.read_parquet(os.path.join(DATA, "processed/candidate_db/pool_v1/pool.parquet"), columns=["key", "mass"])
    idx = MassIndex(pool)
    keys = pool.key.to_numpy()
    tm2 = pd.read_parquet(os.path.join(DATA, "processed/p048/tasks_meta.parquet"), columns=["k", "panel", "molecule_id"])
    sibE = dict(zip(tm2[tm2.panel == "E180"].merge(sib[["k", "tc_max"]], on="k").molecule_id,
                    tm2[tm2.panel == "E180"].merge(sib[["k", "tc_max"]], on="k").tc_max >= 0.7))
    for name, dirs in (("MB116", ["mb116"]), ("E180", ["e180_400", "e180_rest1172"])):
        te = pd.concat([pd.read_parquet(os.path.join(PAN, d, "test.parquet"), columns=["molecule_id", "precursor_mz", "adduct"])
                        for d in dirs])
        tru = pd.concat([pd.read_parquet(os.path.join(PAN, d, "truth.parquet")) for d in dirs]).set_index("molecule_id")
        te["m"] = neutral_mass(te.precursor_mz.to_numpy(), te.adduct.tolist())
        inwin, inpool, nwin = {}, {}, []
        for mid, g in te.groupby("molecule_id"):
            w = idx.window(g.m.to_numpy())
            nwin.append(len(w))
            inwin[mid] = tru.at[mid, "key"] in set(keys[w])
        pk = set(keys)
        for mid in tru.index:
            inpool[mid] = tru.at[mid, "key"] in pk
        rec = {"n_mol": len(tru), "truth_in_pool_v1": int(sum(inpool.values())), "truth_in_window": int(sum(inwin.values())),
               "window_size_median": float(np.median(nwin))}
        if name == "E180":
            assert set(sibE) == set(tru.index)
            rec["truth_in_window_nosib"] = int(sum(v for m, v in inwin.items() if not sibE[m]))
            rec["truth_in_window_sib"] = int(sum(v for m, v in inwin.items() if sibE[m]))
        out[name] = rec
    json.dump(out, open(os.path.join(OUT, "prep_review.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


def v5() -> None:
    lk = pd.read_parquet(os.path.join(DATA, "processed/label_keys.parquet"), columns=["normalized_smiles", "metric_key"])
    tr = pq.read_table(os.path.join(DATA, "raw/train.parquet"),
                       columns=["normalized_smiles", "ingest_lib", "instrument_type"]).to_pandas()
    tr["key"] = tr.normalized_smiles.map(dict(zip(lk.normalized_smiles, lk.metric_key)))
    assert tr.key.notna().mean() > 0.99
    libs = tr.dropna(subset=["key"]).groupby("key").ingest_lib.agg(frozenset)
    out4 = libs[libs.map(lambda f: not (f & set(MS2DS_LIBS)))]
    out7 = libs[libs.map(lambda f: not (f & set(UPPER_LIBS)))]
    sub = tr[tr.key.isin(set(out7.index))]
    out = {"train_structures": len(libs), "not_in_4libs": len(out4), "not_in_upper7": len(out7),
           "not_in_upper7_by_lib": {k: int(v) for k, v in pd.Series([l for f in out7 for l in f]).value_counts().items()},
           "not_in_upper7_spectra": len(sub),
           "not_in_upper7_instrument": {str(k): int(v) for k, v in sub.instrument_type.value_counts().head(5).items()}}
    json.dump(out, open(os.path.join(OUT, "prep_v5.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


def v5r2() -> None:
    import sys
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from casmi.pool import ADDUCT_SHIFT
    test10 = set(ADDUCT_SHIFT)
    assert len(test10) == 10
    g = pd.read_parquet(os.path.join(DATA, "processed/splits/split_v2/groups.parquet"),
                        columns=["normalized_smiles", "metric_key", "j_layer", "np_score"])
    tr = pq.read_table(os.path.join(DATA, "raw/train.parquet"),
                       columns=["normalized_smiles", "ingest_lib", "adduct"]).to_pandas()
    tr = tr.merge(g, on="normalized_smiles", how="left")
    assert tr.metric_key.notna().mean() > 0.99
    tr = tr.rename(columns={"metric_key": "key"})
    libs = tr.dropna(subset=["key"]).groupby("key").ingest_lib.agg(frozenset)
    out7 = set(libs[libs.map(lambda f: not (f & set(UPPER_LIBS)))].index)
    e = tr[tr.key.isin(out7)]
    ad = e.adduct.astype(str)
    in10 = ad.isin(test10)
    e10 = e[in10]
    npx = tr[tr.ingest_lib == "enveda-np-examples"].adduct.astype(str).value_counts(normalize=True)
    e180np = set(g.loc[g.j_layer == "e180np", "metric_key"].dropna())
    out = {"learned_out_structures": len(out7), "learned_out_spectra": len(e),
           "adduct_top": {k: int(v) for k, v in ad.value_counts().head(12).items()},
           "dimer_spectra": int(ad.str.startswith("[2M").sum()),
           "in_test10_spectra": int(in10.sum()), "in_test10_structures": int(e10.key.nunique()),
           "in_test10_adduct": {k: int(v) for k, v in e10.adduct.astype(str).value_counts().items()},
           "np_examples_adduct_share": {k: round(float(v), 4) for k, v in npx.head(10).items()},
           "e180np_structures": len(e180np), "e180np_learned_out": len(e180np & out7),
           "e180np_learned_out_in_test10": int(e10[e10.key.isin(e180np)].key.nunique()),
           "np_score_q": {str(q): round(float(e10.drop_duplicates("key").np_score.quantile(q)), 3) for q in (0.25, 0.5, 0.75, 0.9)}}
    json.dump(out, open(os.path.join(OUT, "prep_v5r2.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    import sys as _s
    if "--review" in _s.argv:
        review()
    elif "--v5r2" in _s.argv:
        v5r2()
    elif "--v5" in _s.argv:
        v5()
    else:
        main()
