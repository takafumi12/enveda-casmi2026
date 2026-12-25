"""PROP-071 gate 0 (engine 2 の段、記述): BIO old / new の engine 2 の 40 本 list を panel ごとに比べる。

- identity control: old の list == PROP-042 の保存物 (本線の再生の入力、p059 と同じ) を分子ごとに文字列で
- 変化: list が変わる分子・1 位が変わる分子 (= rank2 の x1 が変わる)・list に入る/出る metric key (BIO 由来か)
- 正解: engine 2 の list の中の正解の順位 (casmi.metric の key)、old → new で上がる / 下がる / 入る / 出る
出力: experiments/evidence/p071-gate0/e2_cmp.json・e2_per_molecule.parquet
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p071_e2cmp.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import metric_key, rdkit_version_ok  # noqa: E402

P = ROOT / "data/processed"
EV = ROOT / "experiments/evidence/p071-gate0"
PANELS = {"mb116": "mb116", "e180_400": "e180_400_ref", "e180_rest1172": "e180_rest1172_ref",
          "jnp": None, "jc1": None}   # J は設計レビュー B2 (b): p042 の保存物が無いので identity は数えない
WK = "kroot/kaggle/working"
A = P / "kaggle_assets/casmi26-p026-b420-assets"


def _mk(s):
    return s, (metric_key(s) if isinstance(s, str) else None)


def rank(keys, t):
    return keys.index(t) + 1 if t in keys else None


def main():
    assert rdkit_version_ok()
    bio_old = set(map(str, pickle.load(open(A / "chebi-lipidmaps-casmi26/bio_meta.pkl", "rb"))["smiles"]))
    bio_new = set(map(str, pickle.load(open(ROOT / "data/external/sergiomalv_chebi_lmsd/bio_meta.pkl", "rb"))["smiles"]))
    L, T = {}, {}
    for pan, ref in PANELS.items():
        f = {a: P / f"p071/e2/{a}/{pan}/eng_lists.json" for a in ("old", "new")}
        if not all(x.exists() for x in f.values()):
            print("skip", pan, flush=True)
            continue
        L[pan] = {a: json.load(open(x)) for a, x in f.items()}
        L[pan]["p042"] = json.load(open(P / "p042/local" / ref / WK / "eng_lists.json")) if ref else L[pan]["old"]
        tp = (P / "p033/panels" / pan if ref else P / "p071/panels" / pan) / "truth.parquet"
        T[pan] = dict(zip(*pd.read_parquet(tp)[["molecule_id", "key"]].astype(str).values.T))
    uniq = sorted({s for d in L.values() for a in ("old", "new") for v in d[a].values() for s in v["smiles"]})
    with get_context("spawn").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 8))) as p:
        km = dict(p.map(_mk, uniq, chunksize=64))
    rows, summ = [], {}
    for pan, d in L.items():
        mids = sorted(d["old"])
        assert set(d["new"]) == set(mids) == set(T[pan]), pan
        ic = [m for m in mids if d["old"][m] != d["p042"].get(m)]
        for m in mids:
            o, n = d["old"][m]["smiles"], d["new"][m]["smiles"]
            ko, kn = [km[s] for s in o], [km[s] for s in n]
            t = T[pan][m]
            ro, rn = rank(ko, t), rank(kn, t)
            rows.append(dict(panel=pan, molecule_id=m, changed=o != n, top1_changed=ko[:1] != kn[:1],
                             top1_new_is_newbio=bool(n) and n[0] in bio_new, top1_old_is_oldbio=bool(o) and o[0] in bio_old,
                             n_keys_in=len(set(kn) - set(ko)), n_keys_out=len(set(ko) - set(kn)),
                             n_newbio_in_list=sum(s in bio_new for s in n), n_oldbio_in_list=sum(s in bio_old for s in o),
                             truth_rank_old=ro, truth_rank_new=rn,
                             truth_top1_old=ro == 1, truth_top1_new=rn == 1))
        R = pd.DataFrame([r for r in rows if r["panel"] == pan])
        rro = R.truth_rank_old.map(lambda r: 1 / r if r == r and r else 0.0)
        rrn = R.truth_rank_new.map(lambda r: 1 / r if r == r and r else 0.0)
        up = int(((rrn - rro) > 1e-12).sum()); dn = int(((rro - rrn) > 1e-12).sum())
        summ[pan] = dict(n_mol=len(R), identity_old_vs_p042_mismatch=len(ic), identity_examples=ic[:5],
                         changed=int(R.changed.sum()), top1_changed=int(R.top1_changed.sum()),
                         top1_new_is_newbio=int(R.top1_new_is_newbio.sum()), top1_old_is_oldbio=int(R.top1_old_is_oldbio.sum()),
                         newbio_in_lists=int(R.n_newbio_in_list.sum()), oldbio_in_lists=int(R.n_oldbio_in_list.sum()),
                         truth_in_list_old=int(R.truth_rank_old.notna().sum()), truth_in_list_new=int(R.truth_rank_new.notna().sum()),
                         truth_top1_old=int(R.truth_top1_old.sum()), truth_top1_new=int(R.truth_top1_new.sum()),
                         eng_mrr_old=round(float(rro.mean()), 4), eng_mrr_new=round(float(rrn.mean()), 4),
                         eng_mrr_delta=round(float((rrn - rro).mean()), 4), truth_rr_up=up, truth_rr_down=dn)
        print(pan, json.dumps(summ[pan]), flush=True)
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(summ, open(EV / "e2_cmp.json", "w"), indent=1)
    pd.DataFrame(rows).to_parquet(EV / "e2_per_molecule.parquet", index=False)


if __name__ == "__main__":
    main()
