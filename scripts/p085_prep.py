"""PROP-085 起案時の前提の算術 (記述、計算ジョブなし。保存物を読むだけ)。

本線 p071 の全段の再生 (PROP-076 の保存物) で、PubChem 経路の 25 本 (cell 11 の生の出力 = 提出 NB で engine 2 より前に作れる版) を
engine 2 に採点させる施策 (2 票目) の前提を数える。
  (1) 層ごとの「正解が PubChem の 25 本の何位にあるか」と、その分子の今の最終 RR・失っている RR (= 届きうる得の上限)
  (2) PubChem の 25 本が engine 2 の pool (COCONUT ∪ 新 BIO ∪ train) と PCL (PROP-084) にどれだけ重なるか
      (= 新しく engine 2 の窓に入る本数、084 と重なる分)
  (3) 失った 1 位 (105 分子) と PubChem 2-25 位の分子で、最終 1 位の誤答が train の構造 (= engine 2 の library に spectrum がある) か
      (= engine 2 が正解を誤答より上に置けるかの事前の見立て)
  (4) MB116 の engine 2 での正解の順位 (pool の中の正解を engine 2 が何位に置くか = q の参考) と昇格の数 (損の通り道)
  (5) PROP-083 の到達 7 分子の PubChem の順位 (k で届くか)
  (6) 雑音の形: PROP-083 の腕の分子ごとの差の SD と MDE80 (= 2.8·SD/√n、engine の list を変えたときの揺れの下限)
key は casmi.metric.metric_key (主 rdkit 2026.3.3)。
出力: experiments/evidence/p085-prep/prep.json
usage: CASMI_MAX_WORKERS=12 scripts/run_limited.sh --cores 12 .venv/bin/python scripts/p085_prep.py
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from casmi.metric import metric_key, rdkit_version_ok  # noqa: E402

P = os.path.join(ROOT, "data/processed")
EV = os.path.join(ROOT, "experiments/evidence/p085-prep")
PAN = {"mb116": "p042/local/mb116", "e180_400": "p042/local/e180_400_ref", "e180_rest1172": "p042/local/e180_rest1172_ref"}
NW = int(os.environ.get("CASMI_MAX_WORKERS", "8"))


def _mk(s):
    return metric_key(s) if isinstance(s, str) else None


def keys_of(smis):
    smis = sorted(set(smis))
    with get_context("spawn").Pool(NW) as pool:
        return dict(zip(smis, pool.map(_mk, smis, chunksize=64)))


def grp(d):
    return np.where(d.panel == "mb116", np.where(d.pep.astype(str) == "True", "MB116_pep", "MB116_nonpep"),
                    np.where(d.has_mh, "E180_MH", "E180_noMH"))


def bucket(r):
    if pd.isna(r):
        return "none"
    r = int(r)
    return "1" if r == 1 else ("2-5" if r <= 5 else ("6-10" if r <= 10 else ("11-25" if r <= 25 else ">25")))


def main():
    assert rdkit_version_ok()
    out = {}
    per = pd.read_parquet(os.path.join(ROOT, "experiments/evidence/p076-funnel/per_molecule.parquet"))
    assert len(per) == 1688, len(per)
    per["grp"] = grp(per)
    per["rr"] = np.where(per.r_post.notna(), 1 / per.r_post, 0.0)
    # (1) 正解の PubChem の順位 (cell 15 後 = c15、生 = raw) × 今の最終
    for col in ("r_pc_c15", "r_pc_raw"):
        t = per.assign(b=per[col].map(bucket)).groupby(["grp", "b"]).agg(
            n=("molecule_id", "size"), rr_sum=("rr", "sum"), lost=("rr", lambda x: float((1 - x).sum())),
            promoted=("promoted", "sum"), sib=("sib", lambda x: int((x.astype(str) == "True").sum())))
        out[f"truth_rank_{col}"] = {f"{g}|{b}": {k: (round(float(v), 2) if isinstance(v, float) else int(v)) for k, v in r.items()}
                                    for (g, b), r in t.iterrows()}
    mh = per[(per.grp == "E180_MH")]
    lost105 = mh[(mh.r_pc_c15 == 1) & (mh.r_post != 1)]
    assert len(lost105) == 105, len(lost105)   # PROP-079 の 105 と同じ定義
    out["lost105"] = {"n": 105, "lost_rr": round(float((1 - lost105.rr).sum()), 2),
                      "r_post": {str(k): int(v) for k, v in lost105.r_post.value_counts(dropna=False).sort_index().items()},
                      "promoted": int(lost105.promoted.sum()), "gate": lost105.gate.value_counts().to_dict(),
                      "sib": int((lost105.sib.astype(str) == "True").sum())}
    # (2) PubChem の 25 本と engine 2 の pool・PCL の重なり
    coco = set(pd.read_parquet(f"{P}/p071/db/keys_coco.parquet").mk.dropna())
    bio = set(pd.read_parquet(f"{P}/p071/db/keys_new.parquet").mk.dropna())
    pcl = set(pd.read_parquet(f"{P}/p084/keys_pcl.parquet").mk.dropna())
    train = set(pd.read_parquet(f"{P}/label_keys.parquet", columns=["metric_key"]).metric_key.dropna())
    assert min(len(coco), len(bio), len(pcl), len(train)) > 0
    e2 = coco | bio | train
    rows, post_top = [], {}
    for pan, w in PAN.items():
        pc = json.load(open(os.path.join(P, w, "kroot/kaggle/working/pc_lists.json")))
        v = pd.read_parquet(f"{P}/p076/replay/{pan}/p076_variants.parquet")
        post = v[v.variant == "post"].set_index("molecule_id").smiles
        assert len(pc) and len(post)
        K = keys_of([s for x in pc.values() for s in x["pc"]] + [s.split(";")[0] for s in post])
        for m, x in pc.items():
            assert len(x["pc"]) > 0, m
            for r, s in enumerate(x["pc"], 1):
                k = K[s]
                rows.append(dict(panel=pan, molecule_id=m, r=r, key=k, in_e2=k in e2, in_pcl=k in pcl))
        for m, s in post.items():
            k = K[s.split(";")[0]]
            post_top[(pan, m)] = dict(top_train=k in train, top_coco=k in coco, top_bio=k in bio)
    d = pd.DataFrame(rows)
    assert d.key.notna().mean() > 0.99, d.key.isna().mean()
    d["g"] = np.where(d.panel == "mb116", "MB116", "E180")
    out["pc_overlap"] = {}
    for g, x in d.groupby("g"):
        out["pc_overlap"][g] = dict(
            n_mol=int(x.molecule_id.nunique()), n_cand=len(x), frac_in_e2_pool=round(float(x.in_e2.mean()), 4),
            frac_in_pcl=round(float(x.in_pcl.mean()), 4), new_to_e2_per_mol_median=float((~x.in_e2).groupby(x.molecule_id).sum().median()),
            new_to_e2_after_084_per_mol_median=float((~(x.in_e2 | x.in_pcl)).groupby(x.molecule_id).sum().median()))
    tk = d.merge(per[per.panel != "mb116"][["panel", "molecule_id", "r_pc_raw"]], left_on=["panel", "molecule_id", "r"],
                 right_on=["panel", "molecule_id", "r_pc_raw"])
    out["e180_truth_in_pc25"] = {"n": len(tk), "in_pcl": int(tk.in_pcl.sum()), "in_e2_pool": int(tk.in_e2.sum())}
    # (3) 最終 1 位の誤答が train の構造か
    pt = pd.DataFrame.from_dict(post_top, orient="index")
    pt.index.names = ["panel", "molecule_id"]
    q = per.merge(pt.reset_index(), on=["panel", "molecule_id"])
    assert len(q) == len(per)
    qmh = q[q.grp == "E180_MH"]

    def top_src(x):
        return {"n": len(x), "final_top1_in_train": int(x.top_train.sum()), "in_coco": int(x.top_coco.sum()), "in_bio": int(x.top_bio.sum())}
    out["final_top1_source"] = {"lost105": top_src(qmh[(qmh.r_pc_c15 == 1) & (qmh.r_post != 1)]),
                                "E180_MH_pc2_25": top_src(qmh[qmh.r_pc_c15 >= 2]), "E180_MH_all": top_src(qmh),
                                "MB116_all": top_src(q[q.panel == "mb116"]),
                                "MB116_promoted_final1": top_src(q[(q.panel == "mb116") & q.promoted & (q.r_post == 1)])}
    # (4) MB116 の engine 2 での正解の順位 (pool の中)
    mb = per[per.panel == "mb116"]
    out["mb116_truth_e2_rank"] = {g: {str(k): int(v) for k, v in pd.cut(x.r_eng, [0, 1, 2, 5, 10, 40]).value_counts(dropna=False).sort_index().items()}
                                  for g, x in mb.groupby("grp")}
    out["mb116_promoted"] = {g: int(x.promoted.sum()) for g, x in mb.groupby("grp")}
    out["e180_truth_in_e2_list"] = int(per[per.panel != "mb116"].r_eng.notna().sum())
    # (5) PROP-083 の到達 7 分子
    dec = json.load(open(os.path.join(ROOT, "experiments/evidence/p083-g0/decompose.json")))
    out["p083_reach7"] = [{k: r[k] for k in ("molecule_id", "r_n6", "r_n20", "r_pc_c15")} for r in dec["n20"]["new_reach"]]
    # (6) 雑音の形 (PROP-083 の腕)
    d83 = pd.read_parquet(os.path.join(ROOT, "experiments/evidence/p083-g0/per_molecule.parquet"))
    d83["grp"] = grp(d83)
    out["noise_p083"] = {f"{g}:{a}": {"n": len(x), "sd": round(float(x[f"d_{a}"].std()), 4),
                                      "mde80": round(2.8 * float(x[f"d_{a}"].std()) / np.sqrt(len(x)), 4),
                                      "moved": int((x[f"d_{a}"] != 0).sum())}
                         for g, x in d83.groupby("grp") for a in ("n12", "n20")}
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, "prep.json"), "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
