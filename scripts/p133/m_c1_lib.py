"""PROP-133 改訂 7 の数え (CPU、数十秒): 設計レビュー 6 巡目 M3 の材料。

roles_v1 (凍結) の C1 の候補を、C1 の器 h_c1 (問いの library を丸ごと隠し、別の library の写しでない参照だけ残す) で
C1 になるか (= 別の library の写しでない参照 n_nc_other > 0) で数え直す。あわせて「問いだけ外す」構造で、
前段 (up1) が学んだ行 (spectra.excl == '') が問いと同じ library か別の library かを数える (K6 の +0.127 の中の
「前段が問いの library を知る」分の大きさの見込み)。EV1.C1・FC1.C1 も同じ数えで並べる。

K6 の分け (記述、線なし): p134-up の K6 の分子ごとの表 (data/processed/p134/k56/k6_{old,up1}.parquet、Q の fz の窓の中の順位) で、
差の差 (up1 の query − struct) − (old の query − struct) の MRR を (a) 全部 (p134-up の +0.127 の再現) (b) h_c1 で C1 になる構造だけ
(c) nlib = 1 だけ (d) h_c1 で C1 になる問いだけの側を「前段が問いと同じ library の行を学んだ (≥ 1) / 学んでいない (0)」で分け、
構造ごとの側は (b) の全部と比べる。分子の bootstrap 2,000 回 (半分ごとに独立に引く、seed 0)。

出力: experiments/evidence/p133-g6/c1_lib_counts.json (構造の数と分位だけ。key・SMILES は書かない)

改訂 8 (設計レビュー 7 巡目 M1・n1、ledger p133-g7): (e) 「問いの library に、問いの行 (r95 の qrows) と写し (copy_rows) 以外の
行が無い」選別を問いだけの側と構造ごとの側の両方に同じ式で掛け (構造ごとの側の行は前段が学んでいないが、選別は構造の性質として揃える)、
選別後の両側で K6 の差の差を数える。分母は K6 の表 (roles_v1 の C1 の候補 2,333) に揃え、r95 から取り直した 2,342 との差 9 を記録する。
選別した 2 集合の偏り (NP_Score・nlib・n_nc_other・問いの本数) も並べる。出力は --out (既定 p133-g7)、g6 の evidence は書き換えない。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/p134"))
from roles import WK  # noqa: E402

RV = ROOT / "data/processed/splits/roles_v1"
OUT = ROOT / "experiments/evidence/p133-g7/c1_sel_counts.json"  # g6 の版は commit eee607e6 の evidence


def q(s: pd.Series) -> dict:
    s = s.astype(float)
    return {"n": int(len(s)), "q25": float(s.quantile(.25)), "q50": float(s.median()), "q75": float(s.quantile(.75)),
            "share_0": float((s == 0).mean()), "share_le10": float((s <= 10).mean())}


def main() -> None:
    s = pd.read_parquet(RV / "structs.parquet", columns=["group_id", "role", "holdout", "layer0", "source", "nlib", "np_score"])
    sp = pd.read_parquet(RV / "spectra.parquet", columns=["group_id", "library", "excl"])
    r95 = pd.read_parquet(Path(WK) / "r95.parquet")
    assert len(s) > 270_000 and len(sp) > 2_500_000 and len(r95) > 20_000
    CNT: dict = {}
    out: dict = {"src": "roles_v1 (凍結、p134-roles) の structs・spectra と roles_alloc の r95", "rule": "C1 の器 h_c1 = n_nc_other > 0"}

    # 1) HOLDX の C1 の候補 (roles_alloc の ok_q('holdx') = n_nc_other + n_nc_same > 0、MSG の当たりは HOLDX に 0)
    hx = s[s.source.str.startswith("holdx", na=False) & (s.source != "holdx_e180")]
    rh = r95[r95.pool == "holdx"].drop_duplicates("group_id")[["group_id", "n_nc_other", "n_nc_same", "qrows", "copy_rows"]]
    m = hx.merge(rh, on="group_id", how="left").fillna({"n_nc_other": 0, "n_nc_same": 0})
    assert m.qrows.notna().all(), "HOLDX に r95 の qrows が無い構造"
    c = m[(m.n_nc_other + m.n_nc_same) > 0].copy()
    assert len(c) > 2000, len(c)
    c["hc1_ok"] = c.n_nc_other > 0
    out["holdx_c1cand"] = {
        "n": int(len(c)),
        "by_holdout_hc1ok": {f"{h}|{ok}": int(v) for (h, ok), v in c.groupby(["holdout", "hc1_ok"]).size().items()},
        "by_holdout_nlib1": {h: int(v) for h, v in c[c.nlib == 1].groupby("holdout").size().items()},
        "by_source_holdout_hc1ok": {f"{a}|{h}|{ok}": int(v) for (a, h, ok), v in c.groupby(["source", "holdout", "hc1_ok"]).size().items()},
        "n_nc_other_q_hc1ok": {h: q(d.n_nc_other) for h, d in c[c.hc1_ok].groupby("holdout")},
    }

    # 2) 問いだけ外す構造の、前段が学んだ行の library (問いと同じ / 別)
    def learned_split(gids: set, tag: str) -> dict:
        x = sp[sp.group_id.isin(gids)]
        qlib = x[x.excl == "query"].groupby("group_id").library.agg(lambda v: set(v))
        assert len(qlib) > 0, f"{tag}: 問いの行が 0"
        lr = x[x.excl == ""].copy()
        lr["same"] = [lib in qlib.get(g, set()) for g, lib in zip(lr.group_id, lr.library)]
        cnt = lr.groupby(["group_id", "same"]).size().unstack(fill_value=0).reindex(qlib.index, fill_value=0)
        for col in (True, False):
            if col not in cnt.columns:
                cnt[col] = 0
        CNT[tag] = cnt
        return {"n_struct": int(len(qlib)), "n_qlib_gt1": int((qlib.map(len) > 1).sum()),
                "learned_same_lib": q(cnt[True]), "learned_other_lib": q(cnt[False]),
                "share_struct_with_same_lib_learned": float((cnt[True] > 0).mean())}

    qside = c[(c.holdout == "query")]
    out["learned_lib"] = {
        "holdx_query_all": learned_split(set(qside.group_id), "holdx_query_all"),
        "holdx_query_hc1ok": learned_split(set(qside.group_id[qside.hc1_ok]), "holdx_query_hc1ok"),
        "holdx_query_nlib1": learned_split(set(qside.group_id[qside.nlib == 1]), "holdx_query_nlib1"),
    }
    for role, src_ in (("dev", "np_examples"), ("dev", "dev_np_c1"), ("final", None)):
        d = s[(s.role == role) & (s.layer0 == "C1")]
        if src_:
            d = d[d.source == src_]
        tag = f"{role}_{src_ or 'fc1'}_C1"
        out["learned_lib"][tag] = learned_split(set(d.group_id), tag)
    # 3) K6 の分け
    K6 = ROOT / "data/processed/p134/k56"
    rr = {a: pd.read_parquet(K6 / f"k6_{a}.parquet").set_index("group_id") for a in ("old", "up1")}
    assert len(rr["up1"]) == 2333 and (rr["up1"].index == rr["old"].index).all()
    rr = {a: 1.0 / d["rank"].astype(float) for a, d in rr.items()}
    hold = pd.read_parquet(K6 / "k6_up1.parquet").set_index("group_id").holdout
    ok = c.set_index("group_id").hc1_ok.reindex(hold.index)
    nl1 = c.set_index("group_id").nlib.reindex(hold.index) == 1
    assert ok.notna().sum() > 2300, ok.notna().sum()
    same = CNT["holdx_query_hc1ok"][True].reindex(hold.index)
    rng = np.random.default_rng(0)

    def dd(qmask, smask) -> dict:
        qi, si = np.where(qmask.values)[0], np.where(smask.values)[0]
        d_up = rr["up1"].values - rr["old"].values
        pt = float(d_up[qi].mean() - d_up[si].mean())
        bs = [d_up[rng.choice(qi, len(qi))].mean() - d_up[rng.choice(si, len(si))].mean() for _ in range(2000)]
        return {"n_query": int(len(qi)), "n_struct": int(len(si)), "dd_mrr": pt,
                "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                "up1_mrr_query": float(rr["up1"].values[qi].mean()), "up1_mrr_struct": float(rr["up1"].values[si].mean())}

    hq, hs = hold == "query", hold == "struct"
    out["K6_split"] = {
        "all": dd(hq, hs),
        "hc1_ok": dd(hq & (ok == True), hs & (ok == True)),
        "nlib1": dd(hq & nl1, hs & nl1),
        "hc1_ok_query_samelib_learned_ge1": dd(hq & (ok == True) & (same > 0), hs & (ok == True)),
        "hc1_ok_query_samelib_learned_0": dd(hq & (ok == True) & (same == 0), hs & (ok == True)),
    }

    # 4) 改訂 8 (7 巡目 M1): 同じ選別を両側に。「問いの library の行 − qrows − copy_rows」が 0 の構造
    lib = sp.library.values  # sp は row 順 (row == 位置、下で assert)
    assert (sp.index.values == np.arange(len(sp))).all()
    gid_rows = sp.groupby("group_id").indices
    def other_in_qlib(r) -> int:
        qr = np.asarray(r.qrows, np.int64); cp = set(int(v) for v in r.copy_rows)
        ql = set(lib[qr].tolist()); qs = set(qr.tolist())
        rows = gid_rows.get(r.group_id, np.zeros(0, np.int64))
        return int(sum(1 for x in rows if lib[x] in ql and int(x) not in qs and int(x) not in cp))
    c["n_other_qlib"] = [other_in_qlib(r) for r in c.itertuples()]
    c["n_q"] = c.qrows.map(len)
    c["sel"] = c.n_other_qlib == 0
    # 問いだけの側では「前段が問いの library を学んだ行 = 0」と同じ集合のはず (g6 の 549)
    qq = c[(c.holdout == "query") & c.hc1_ok]
    assert ((qq.sel) == (CNT["holdx_query_hc1ok"][True].reindex(qq.group_id).values == 0)).all(), "問いだけの側の選別が g6 の 549 と食い違う"
    k6ids = set(hold.index)
    c["in_k6"] = c.group_id.isin(k6ids)
    sel = c.set_index("group_id").sel.reindex(hold.index)
    def bias(d: pd.DataFrame) -> dict:
        return {"n": int(len(d)), "np_score": q(d.np_score), "nlib": q(d.nlib), "n_nc_other": q(d.n_nc_other), "n_q": q(d.n_q),
                "share_nlib1": float((d.nlib == 1).mean())}
    ck = c[c.in_k6]
    out["sym_selection"] = {
        "denominator": {"r95_c1cand": int(len(c)), "k6_table": int(len(k6ids)), "r95_not_in_k6": int((~c.in_k6).sum()),
                         "r95_not_in_k6_by_source_holdout": {f"{a}|{h}": int(v) for (a, h), v in c[~c.in_k6].groupby(["source", "holdout"]).size().items()},
                         "k6_not_in_r95": int(len(k6ids - set(c.group_id)))},
        "hc1_ok_by_holdout_k6": {h: int(v) for h, v in ck[ck.hc1_ok].groupby("holdout").size().items()},
        "hc1_ok_sel_by_holdout_k6": {h: int(v) for h, v in ck[ck.hc1_ok & ck.sel].groupby("holdout").size().items()},
        "hc1_ok_sel_by_holdout_r95": {h: int(v) for h, v in c[c.hc1_ok & c.sel].groupby("holdout").size().items()},
        "bias_k6": {f"{h}|sel={sv}": bias(d) for (h, sv), d in ck[ck.hc1_ok].groupby(["holdout", "sel"])},
        "K6": {
            "query_sel_vs_struct_all": dd(hq & (ok == True) & (sel == True), hs & (ok == True)),
            "query_sel_vs_struct_sel": dd(hq & (ok == True) & (sel == True), hs & (ok == True) & (sel == True)),
            "query_nosel_vs_struct_nosel": dd(hq & (ok == True) & (sel == False), hs & (ok == True) & (sel == False)),
            "query_all_vs_struct_all_k6": dd(hq & (ok == True), hs & (ok == True)),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
