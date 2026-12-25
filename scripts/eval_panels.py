#!/usr/bin/env python3
"""評価プロトコル v2 (PROP-005) の共通採点 CLI。全 PROP がこの出力で主・副指標を報告する。

入力 (分子 × 候補表 = parquet、列 qid / key / pos / source。source は候補源名か "forced"):
  --arm  EXTRACTION:SEED:PATH   評価する arm (抽出 seed × ranker seed ごとに 1 ファイル、繰り返し指定)
  --base EXTRACTION:SEED:PATH   paired 比較のベースライン (arm と同じ (抽出, seed) の組をそろえる)
  --extra-source NAME:KIND:PATH arm で候補源を増やした場合の追加分 (parquet、列 key = metric key)。
                                KIND = structure_db | spectral_derived (spectral_derived は J 構造を自動で除く)
  --queries                     query 表 (既定 data/processed/p002/queries.parquet)
ベースラインの候補源 = 学習 fold (spectral_derived) + COCONUT 2026-10 (structure_db)。J-c1 だけ jc1_reference の構造を
class1_reference として被覆に足す (R-2 R10)。

集計の既定 (R-2 B6、司令決定): 判定の単位 = ranker seed ごとの「抽出 seed すべてで出した paired 差の抽出平均」。
床 (p005-noise-floor-v2) も同じ単位。出力には seed ごとの値と seed 平均を並べる。
出力 (--out): eval_v2.json — panel 別の主・副・参考指標、損失分解、paired 差 (利得・希釈・固定被覆の副の差)

  .venv/bin/python scripts/eval_panels.py --arm t0:0:data/processed/p005_cands/t0/cands_s0.parquet ... --out experiments/evidence/p005-gate-v2/
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.evalv2 import (FORCED, Source, aggregate_over_extractions, boot_ci, coverage_keys,  # noqa: E402
                          forced_reference, loss_decomposition, paired, panel_metrics, ranks_from_candidates,
                          rr_from_rank)

SPLIT = ROOT / "data/processed/splits/split_v2"
NAT_PANELS = ["J-alt", "J-np", "J-c1"]
REF_PANELS = ["J-e180"]       # 参考 (強制挿入の mrr_given_c、前処理系の相対比較専用)


def baseline_sources() -> tuple[list[Source], set]:
    """A v2 の候補源 + J-c1 用の class1_reference。J 構造の key も返す。"""
    g = pd.read_parquet(SPLIT / "groups.parquet", columns=["metric_key", "fold", "group_id"])
    j_keys = set(g.loc[g["fold"] == "J", "metric_key"])
    train = frozenset(g.loc[g["fold"].isin(list("01234")), "metric_key"])
    coco = frozenset(pd.read_parquet(ROOT / "data/processed/candidate_db/coconut_2026-10.parquet", columns=["key"])["key"])
    jc1 = pd.read_parquet(SPLIT / "jc1_reference.parquet", columns=["group_id"])
    jc1_keys = frozenset(g.loc[g["group_id"].isin(jc1["group_id"]), "metric_key"])
    return [Source("train_folds", "spectral_derived", train), Source("coconut_2026-10", "structure_db", coco),
            Source("jc1_reference", "class1_reference", jc1_keys)], j_keys


def parse_runs(specs) -> dict:
    out = {}
    for s in specs or []:
        e, seed, path = s.split(":", 2)
        assert (e, int(seed)) not in out, f"重複した (抽出, seed): {s}"
        out[(e, int(seed))] = pd.read_parquet(path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--base", action="append", default=None)
    ap.add_argument("--extra-source", action="append", default=[])
    ap.add_argument("--base-has-extra", action="store_true",
                    help="ベースラインも追加候補源を含む (例 PROP-017: 基準 R0 = PROP-016 の PubChem 差し込み済みの arm)。base の被覆と宣言に extra を足す")
    ap.add_argument("--queries", default=str(ROOT / "data/processed/p002/queries.parquet"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ledger-id", default=None, help="strata json の ledger_id (既定 = --strata-id)。ダッシュボードはこれで ledger 行を引く")
    ap.add_argument("--reconstructed", default=None, help="遡って作り直した arm ならその理由 (ダッシュボードに印)")
    ap.add_argument("--leak", default=None, help="評価にリークを含むならその内容 (例 'MSG 内を含む')。ダッシュボードに印")
    ap.add_argument("--base-id", default=None, help="paired のベースラインの ledger id (ダッシュボードに表示)")
    ap.add_argument("--scoring", default=None, choices=["seeds", "bag5"],
                    help="arm の採点方式: seeds = ranker seed ごとに採点して平均 (旧方式、1 本ずつ) / bag5 = seed 0-4 の score 平均を 1 つの "
                         "ranker として採点 (判定方式 v3)。既定は run の seed 数から推定 (ダッシュボードの列見出しの印)")
    ap.add_argument("--strata-id", default=None,
                    help="層別の結果を experiments/strata/<id>.json に保存 (ledger id。PROP-009)。層は抽出ごとの data/processed/strata/strata_v1_<抽出>.parquet (scripts/p009_build_strata.py)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    q = pd.read_parquet(a.queries).set_index("qid")
    srcs, j_keys = baseline_sources()
    coco = next(s for s in srcs if s.name == "coconut_2026-10")
    extra = []
    for spec in a.extra_source:
        name, kind, path = spec.split(":", 2)
        s = Source(name, kind, frozenset(pd.read_parquet(path, columns=["key"])["key"]))
        if kind == "structure_db":  # metric key でない列を渡すと被覆の増分 0 で「tie」になる (R-2 R17)
            assert len(s.keys & coco.keys) > 0, f"追加候補源 {name} の key が COCONUT と 1 件も重ならない (metric key か?)"
        extra.append(s)
    declared_base = {s.name for s in srcs}
    declared_arm = declared_base | {s.name for s in extra}
    covers = {p: (coverage_keys(srcs, j_keys, p)[0], coverage_keys(srcs + extra, j_keys, p)[0]) for p in NAT_PANELS}
    removed = coverage_keys(srcs + extra, j_keys, "J-alt")[1]
    assert removed.get("train_folds", 0) == 0, "学習 fold に J 構造が残っている (split の破損)"
    res = {"sources": {s.name: {"kind": s.kind, "n_keys": len(s.keys)} for s in srcs + extra},
           "j_removed_from_spectral_derived": removed, "aggregation": "ranker seed ごとに抽出 seed 平均 (B6)"}

    def ranks_of(c, panel, cover, declared):
        return ranks_from_candidates(c, q, panel, cover, declared)

    arms, bases = parse_runs(a.arm), parse_runs(a.base)
    # ---- arm 単体
    rep = defaultdict(dict)
    # 層別用: (抽出, seed) → 分子ごとの rr・arm の被覆・ベースラインの被覆・paired 差・ベースライン被覆上の paired 差
    mol_rr, mol_cov, mol_base, mol_d, mol_dfix = (defaultdict(dict) for _ in range(5))
    for (e, s), c in sorted(arms.items()):
        for p in NAT_PANELS:
            if not c["qid"].isin(q.index[q["set"] == p]).any():
                continue
            base_cov, arm_cov = covers[p]
            r = ranks_of(c, p, arm_cov, declared_arm)
            m = panel_metrics(q, r, arm_cov, base_cov, p)
            rep[p][f"{e}:{s}"] = {k: v for k, v in m.items() if k not in ("table", "fixed", "rr_raw")}
            mol_rr[p][(e, s)] = m["table"]["rr"]
            mol_cov[p][(e, s)] = m["table"]["covered"]                                    # arm 自身の被覆
            mol_base[p][(e, s)] = pd.Series(m["fixed"], index=m["table"].index)          # ベースラインの被覆 (R-1 R2)
            rep[p][f"{e}:{s}"]["ci"] = boot_ci(m["table"]["rr"].to_numpy(), rng)
            rep[p][f"{e}:{s}"]["decomposition"] = loss_decomposition(m["table"])
        for p in REF_PANELS:
            if not c["qid"].isin(q.index[q["set"] == p]).any():
                continue
            from casmi.evalv2 import truth_rank_from_candidates
            r = truth_rank_from_candidates(c[c["qid"].isin(q.index[q["set"] == p])], q[q["set"] == p])
            fr = forced_reference(q, r, p)
            rep[p][f"{e}:{s}"] = {"mrr_given_c_forced": fr["mrr_given_c_forced"]}
    summ = {}
    for p, runs in rep.items():
        key = "natural_mrr25" if p in NAT_PANELS else "mrr_given_c_forced"
        by_seed = defaultdict(list)
        for es, v in runs.items():
            by_seed[int(es.split(":")[1])].append(v[key])
        seed_means = {s: float(np.mean(v)) for s, v in sorted(by_seed.items())}
        summ[p] = {"metric": key, "by_run": {es: v[key] for es, v in runs.items()},
                   "seed_extraction_mean": seed_means, "mean": float(np.mean(list(seed_means.values())))}
        if p in NAT_PANELS:
            summ[p]["mrr_given_c_fixed_mean"] = float(np.mean([v["mrr_given_c_fixed"] for v in runs.values()]))
            summ[p]["coverage"] = float(np.mean([v["coverage"] for v in runs.values()]))
    res["arm"] = {"runs": rep, "summary": summ}
    # ---- paired
    if bases:
        assert set(bases) == set(arms), "paired は arm と base の (抽出, seed) の組をそろえる"
        pr = {}
        for p in NAT_PANELS:
            per_seed = defaultdict(dict)
            for (e, s) in sorted(arms):
                ca, cb = bases[(e, s)], arms[(e, s)]
                if not cb["qid"].isin(q.index[q["set"] == p]).any():
                    continue
                base_cov, arm_cov = covers[p]
                if a.base_has_extra:
                    base_cov = arm_cov
                ra = ranks_of(ca, p, base_cov, declared_arm if a.base_has_extra else declared_base)
                rb = ranks_of(cb, p, arm_cov, declared_arm)
                per_seed[s][e] = paired(q, ra, rb, base_cov, arm_cov, p, seed=s)
                mol_d[p][(e, s)] = pd.Series(per_seed[s][e]["d"], index=q.index[q["set"] == p])
                mol_dfix[p][(e, s)] = pd.Series(per_seed[s][e]["d_fixed_full"], index=q.index[q["set"] == p])
            if not per_seed:
                continue
            agg = {s: aggregate_over_extractions(v, rng) for s, v in per_seed.items()}
            pr[p] = {"by_seed": agg, "mean_diff": float(np.mean([v["diff"] for v in agg.values()])),
                     "mean_fixed_mrr_given_c_diff": float(np.mean([v.get("fixed_mrr_given_c_diff", np.nan)
                                                                   for v in agg.values()]))}
        for p in REF_PANELS:
            per_seed = []
            for (e, s) in sorted(arms):
                from casmi.evalv2 import truth_rank_from_candidates
                qq = q[q["set"] == p]
                ca, cb = bases[(e, s)], arms[(e, s)]
                if not cb["qid"].isin(qq.index).any():
                    continue
                ra = truth_rank_from_candidates(ca[ca["qid"].isin(qq.index)], qq).to_numpy()
                rb = truth_rank_from_candidates(cb[cb["qid"].isin(qq.index)], qq).to_numpy()
                both = (ra > 0) & (rb > 0)
                d = (rr_from_rank(rb) - rr_from_rank(ra))[both]
                per_seed.append({"seed": s, "extraction": e, "diff": float(d.mean()), "diff_ci": boot_ci(d, rng)})
            if per_seed:
                pr[p] = {"mrr_given_c_forced_diff": per_seed}
        res["paired"] = pr
    if a.strata_id:  # 層別 (PROP-009): unit = (分子, 抽出)。spectrum 由来の層は抽出ごとに割り当てる (R-1 B1)
        from casmi.strata import AXES, STRATA_VERSION, json_safe, report, report_paired

        def units_of(store: dict, value: str, extra: dict | None = None) -> pd.DataFrame:
            """{(抽出, seed): 分子ごとの値} → 抽出ごとに seed で平均した unit 表 + その抽出の層。
            extra = {列名: 同じ形の store} を同じ unit に付ける (被覆は seed で変わらないので最初の seed の値)。"""
            out = []
            for e in sorted({e for e, _ in store}):
                vals = pd.concat([v for (ee, _), v in store.items() if ee == e], axis=1).mean(axis=1)
                st = pd.read_parquet(ROOT / f"data/processed/strata/strata_v1_{e}.parquet")
                st = st.loc[vals.index, [c for c in AXES]]
                u = st.assign(qid=vals.index, extraction=e, query_lib=q["query_lib"].reindex(vals.index).to_numpy(),
                              **{value: vals.to_numpy()})  # query_lib = 主ライブラリ (ライブラリで揃えた値に使う — R-2 B1)
                for col, ex in (extra or {}).items():
                    xs = [v for (ee, _), v in ex.items() if ee == e]
                    u[col] = (pd.concat(xs, axis=1).mean(axis=1) if col.startswith("d") else xs[0]).reindex(vals.index).to_numpy()
                out.append(u.reset_index(drop=True))
            return pd.concat(out, ignore_index=True)

        exs = sorted({e for e, _ in arms})
        sres = {"id": a.strata_id, "ledger_id": a.ledger_id or a.strata_id, "strata_version": STRATA_VERSION,
                "mode": "natural", "extractions": exs, "reconstructed": a.reconstructed, "leak": a.leak,
                "aggregation": "unit = (分子, 抽出)。抽出ごとに seed の rr (paired は差) を平均し、その抽出の層で集計 (spectrum 由来の層は抽出ごと)。CI は分子クラスタ bootstrap",
                "runs": sorted(f"{e}:{s}" for e, s in arms), "panels": {},
                "base_id": a.base_id if bases else None,
                "scoring": a.scoring or ("seeds" if len({s for _, s in arms}) > 1 else "single")}
        for p in mol_rr:
            # mrr_given_c はベースラインの被覆集合に固定 (covered = ベースライン)。arm 自身の被覆は covered_arm
            # (= 被覆の増分を別欄に出す)。ベースライン無しの単体評価では両者は同じ候補源 (R-1 R2)
            u = units_of(mol_rr[p], "rr", {"covered": mol_base[p], "covered_arm": mol_cov[p]})
            sres["panels"][p] = report(u)
            if mol_d.get(p):
                sres["panels"][p]["paired"] = report_paired(units_of(mol_d[p], "d", {"d_fixed": mol_dfix[p]}))
            # 分子ごとの値 (全 run = 抽出 × seed の平均。判定の単位と同じ)。ダッシュボードの class 配分シナリオの CI
            # (J-c1 と J-alt を独立に分子 bootstrap して合成) に使う
            rr_m = pd.concat(list(mol_rr[p].values()), axis=1).mean(axis=1)
            sres["panels"][p]["mol"] = {"qid": rr_m.index.tolist(), "rr": rr_m.round(6).tolist()}
            if mol_d.get(p):
                d_m = pd.concat(list(mol_d[p].values()), axis=1).mean(axis=1).reindex(rr_m.index)
                sres["panels"][p]["mol"]["d"] = d_m.round(6).tolist()
        import os
        # 出力先は CASMI_STRATA_DIR で差し替え可 (既存 json との一致の照合用 — scripts/p010_backfill_mol.py)
        sd = Path(os.environ.get("CASMI_STRATA_DIR", ROOT / "experiments/strata"))
        sd.mkdir(parents=True, exist_ok=True)
        json.dump(json_safe(sres), open(sd / f"{a.strata_id}.json", "w"), ensure_ascii=False, indent=1, allow_nan=False)
        res["strata_file"] = os.path.relpath(sd / f"{a.strata_id}.json", ROOT)
        print("strata →", res["strata_file"])
        # ダッシュボードを作り直す (PROP-009 追加要望。失敗しても採点は止めない。CASMI_NO_REGEN=1 で止める)
        if os.environ.get("CASMI_NO_REGEN") != "1":
            import subprocess
            g = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_dashboard.py")], capture_output=True, text=True)
            print(g.stdout.strip() if g.returncode == 0 else f"WARN: gen_dashboard 失敗: {g.stderr.strip()[-300:]}")

    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k not in ("d", "d_fixed", "table")}
        if isinstance(o, (np.floating,)):
            return float(o)
        return o
    json.dump(strip(res), open(out / "eval_v2.json", "w"), ensure_ascii=False, indent=1, default=float)
    for p, v in summ.items():
        print(p, v["metric"], "mean", round(v["mean"], 4), "seed 別 (抽出平均)", {k: round(x, 4) for k, x in v["seed_extraction_mean"].items()})
    if bases:
        for p, v in res["paired"].items():
            print("paired", p, {k: (round(x, 4) if isinstance(x, float) else "…") for k, x in v.items()})


if __name__ == "__main__":
    main()
