"""PROP-093: mixer の学習 query の抽出 (§2「学習 query」・設計レビュー R2 B1・B3・R2・R6・R7)。

- 構造: MS2DS の学習外 (data/processed/p093/ms2ds_train_keys.parquet の key に無い、metric key で照合)。取得前は代理
  (comp train の gnps・massbank・mona・pluskal_ms2・riken・msdial・spectraverse に無い構造) で作り、meta に membership=proxy と書く
  → 取得後に --membership real で作り直す (学習に使うのは real だけ、proxy は配線の検査用)
- 手元の検証データの構造 (J-np = np-examples・MB116・E180 panel) を key で除く
- spectrum: test の 10 種の adduct (casmi.pool.ADDUCT_SHIFT) だけ (二量体を除く)。np-examples の adduct 配分 (学習側に 0 本の adduct を
  除いて正規化) に合わせ、構造ごとに 1-2 本を重要度の重みで選ぶ
- e180np (split_v2 の j_layer) の学習外は全部、残りは NP score の順位の 2 乗に比例して抽出、計 N_STRUCT 構造
- 構造の半分 (key の hash) は「同じ構造の参照を残す」(class 1 の模擬、R2)。残す側の query は構造の中で peak の最も多い行を避ける
  (代表と同じ spectrum の自明な一致を減らす。残りは pairs の段で数えて除く)
- scaffold (Murcko、RDKit 2026.3.3) の hash で fold 0-4 (R6)。fold 0 = 記録用の hold-out
出力: data/processed/p093/queries_<membership>.parquet (row = train の行番号, key, ik14, adduct, keep_same, fold, np_score, e180np)
      experiments/evidence/p093-queries/queries_<membership>.json
usage: scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p093_queries.py --membership proxy
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.realpath(os.path.join(ROOT, "data"))
OUTD = os.path.join(DATA, "processed/p093")
EV = os.path.join(ROOT, "experiments/evidence/p093-queries")
N_STRUCT = 6000
N_SPEC = 9000
SEED = 93
UPPER_LIBS = {"gnps", "massbank", "mona", "pluskal_ms2", "riken", "msdial", "spectraverse"}


def h01(s: str, salt: str) -> float:
    return int(hashlib.sha256((salt + s).encode()).hexdigest()[:12], 16) / float(16 ** 12)


def wshuffle(df: pd.DataFrame, w, seed: int) -> pd.DataFrame:
    """重みつきの非復元の並び (Efraimidis-Spirakis: −log(u)/w の小さい順)"""
    u = np.random.default_rng(seed).random(len(df))
    return df.iloc[np.argsort(-np.log(u) / np.asarray(w, float), kind="mergesort")]


def scaffold(smi: str) -> str:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return "PARSE_FAIL:" + smi
    try:
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    except Exception:
        s = ""
    return s or "ACYCLIC"


def main(membership: str) -> None:
    from casmi.pool import ADDUCT_SHIFT
    test10 = set(ADDUCT_SHIFT)
    g = pd.read_parquet(os.path.join(DATA, "processed/splits/split_v2/groups.parquet"),
                        columns=["normalized_smiles", "metric_key", "j_layer", "np_score"])
    tr = pq.read_table(os.path.join(DATA, "raw/train.parquet"),
                       columns=["normalized_smiles", "inchikey14", "ingest_lib", "adduct", "num_peaks"]).to_pandas()
    tr["row"] = np.arange(len(tr))
    tr = tr.merge(g, on="normalized_smiles", how="left").rename(columns={"metric_key": "key"})
    assert tr.row.is_unique and tr.key.notna().mean() > 0.99
    libs = tr.dropna(subset=["key"]).groupby("key").ingest_lib.agg(frozenset)
    if membership == "proxy":
        out_keys = set(libs[libs.map(lambda f: not (f & UPPER_LIBS))].index)
    else:
        mk = pd.read_parquet(os.path.join(OUTD, "ms2ds_train_keys.parquet"))
        assert len(mk) > 10_000, "ms2ds_train_keys が小さい"
        out_keys = set(libs.index) - set(mk.key)
    # 手元の検証データの構造を除く
    val = set(tr.loc[tr.ingest_lib == "enveda-np-examples", "key"].dropna())
    for d in ("mb116", "e180_400", "e180_rest1172"):
        val |= set(pd.read_parquet(os.path.join(DATA, "processed/p033/panels", d, "truth.parquet")).key)
    out_keys -= val
    q = tr[tr.key.isin(out_keys) & tr.adduct.astype(str).isin(test10)].copy()
    assert len(q) > 10_000, len(q)
    # 構造の抽出: e180np は全部、残りは NP score の順位の 2 乗に比例
    st = q.drop_duplicates("key")[["key", "normalized_smiles", "np_score", "j_layer"]].reset_index(drop=True)
    st["e180np"] = st.j_layer == "e180np"
    rng = np.random.default_rng(SEED)
    must = st[st.e180np]
    rest = st[~st.e180np].copy()
    r = rest.np_score.rank(pct=True).fillna(0.0).to_numpy()
    p = r ** 2; p = p / p.sum()
    n_rest = N_STRUCT - len(must)
    pick = rng.choice(len(rest), size=n_rest, replace=False, p=p)
    sel = pd.concat([must, rest.iloc[pick]]).reset_index(drop=True)
    # spectrum の選択: adduct ごとに目標本数 = np-examples の配分 (学習外の構造にある adduct で正規化) × N_SPEC。
    # まず選んだ構造の spectrum から、足りない adduct は他の学習外の構造 (NP score の順位の 2 乗の重み) からも取る
    npx = tr.loc[tr.ingest_lib == "enveda-np-examples", "adduct"].astype(str).value_counts(normalize=True)
    avail_all = q.adduct.astype(str).value_counts()
    tgt = npx[npx.index.isin(avail_all.index)]; tgt = tgt / tgt.sum()
    q["keep_same"] = [h01(k, "keep") < 0.5 for k in q.key]
    q["is_max"] = q.groupby("key").num_peaks.transform("max") == q.num_peaks
    q["n_in_struct"] = q.groupby("key").row.transform("size")
    # 残す側は構造の中で peak の最も多い行 (代表になりやすい) を避ける (他に行があれば)
    q = q[~(q.keep_same & q.is_max & (q.n_in_struct > 1))]
    rank_np = st.set_index("key").np_score.rank(pct=True).fillna(0.0) ** 2
    q["w_np"] = q.key.map(rank_np).fillna(0.0) + 1e-9
    selk = set(sel.key)
    # 段 1: 選んだ構造 (e180np を全部含む) から 1 本ずつ。adduct は重要度の重み (目標の配分 / その構造群での配分) で選ぶ
    qa_sel = q[q.key.isin(selk)].copy()
    av = qa_sel.adduct.astype(str).value_counts(normalize=True)
    qa_sel["w_imp"] = qa_sel.adduct.astype(str).map((tgt / av.reindex(tgt.index)).to_dict()).fillna(0.0) + 1e-12
    first = wshuffle(qa_sel, qa_sel.w_imp, SEED).drop_duplicates("key")
    chosen = [first]
    n_now = first.adduct.astype(str).value_counts()
    # 段 2: adduct ごとの不足分を、まだ選んでいない spectrum から足す (選んだ構造 → 足りなければ他の学習外の構造、NP の重み)。1 構造 3 本まで
    used = set(first.row)
    cnt = first.key.value_counts().to_dict()
    for a, share in tgt.items():
        need = int(round(share * N_SPEC)) - int(n_now.get(a, 0))
        if need <= 0:
            continue
        qa = q[(q.adduct.astype(str) == a) & ~q.row.isin(used)]
        for part in (qa[qa.key.isin(selk)], qa[~qa.key.isin(selk)]):
            if need <= 0 or not len(part):
                continue
            part = wshuffle(part, part.w_np, SEED)
            take = []
            for r_, k_ in zip(part.row, part.key):
                if cnt.get(k_, 0) >= 3:
                    continue
                take.append(r_); cnt[k_] = cnt.get(k_, 0) + 1; used.add(r_)
                if len(take) >= need:
                    break
            chosen.append(part[part.row.isin(set(take))]); need -= len(take)
    out = pd.concat(chosen).drop_duplicates("row")
    stx = st.set_index("key")
    out["e180np"] = out.key.map(stx.e180np).fillna(False).astype(bool)
    keys_u = sorted(set(out.key))
    smi_u = [stx.at[k, "normalized_smiles"] for k in keys_u]
    with Pool(int(os.environ.get("CASMI_MAX_WORKERS", "8"))) as mp:
        scf = mp.map(scaffold, smi_u, chunksize=200)
    fold = {k: int(h01(sc, "scaf") * 5) for k, sc in zip(keys_u, scf)}
    out["fold"] = out.key.map(fold)
    out = out[["row", "key", "inchikey14", "adduct", "ingest_lib", "keep_same", "fold", "np_score", "e180np"]]
    out = out.sort_values("row").reset_index(drop=True)
    os.makedirs(OUTD, exist_ok=True)
    out.to_parquet(os.path.join(OUTD, f"queries_{membership}.parquet"), index=False)
    os.makedirs(EV, exist_ok=True)
    rep = dict(membership=membership, n_out_keys=len(out_keys), n_val_excluded=len(val), n_struct=int(out.key.nunique()),
               n_spectra=len(out), n_e180np=int(out[out.e180np].key.nunique()), keep_same_struct=int(out[out.keep_same].key.nunique()),
               fold_struct=out.drop_duplicates("key").fold.value_counts().sort_index().to_dict(),
               adduct_share=out.adduct.astype(str).value_counts(normalize=True).round(4).to_dict(),
               target_share=tgt.round(4).to_dict(), lib=out.ingest_lib.value_counts().to_dict(),
               np_score_q=out.drop_duplicates("key").np_score.quantile([0.25, 0.5, 0.75]).round(3).to_dict(),
               n_scaffold=len(set(scf)), n_struct_outside_sel=int(len(set(out.key) - selk)),
               max_spec_per_struct=int(out.groupby("key").size().max()))
    json.dump(rep, open(os.path.join(EV, f"queries_{membership}.json"), "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--membership", choices=["proxy", "real"], required=True)
    main(ap.parse_args().membership)
