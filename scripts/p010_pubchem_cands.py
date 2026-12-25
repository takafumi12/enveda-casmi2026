#!/usr/bin/env python3
"""PROP-010 §2.1: query ごとの PubChem 候補 (2 段の絞り込み)。

順序は固定: 質量窓 (±10 ppm、PROP-006 の索引) → 前段: A の FPNet (ECFP4 2048) の対数尤度で窓の行を並べ上位 K1 行
→ 後段: その K1 行に 6,930 bit FP と A' の FPNet (自前 4 本) の対数尤度 → 後段の順に metric key を遅延計算し、A' の候補
(自然被覆の pool 窓) と重複する key・リスト内の重複 key を飛ばして上位 K 本 (電荷 0 の表記を優先)。
metric key は 1 構造 ~16 ms (tautomer 正規化) なので、後段の後にだけ計算する (前段で K1 本の key を歩くと 1 分子 ~30 s)。
logits の規則は A / A' と同じ OOF: J は 2 half の平均、学習行・T-alt は自 group と逆の half 1 本
(A: group_id の偶奇、A': casmi.oof.oof_half(group_id, 0) — salt 0 では同じ)。
A' の候補の key (重複除去に使う):
  J panel   : pool 窓から強制挿入行 (j_group ≥ 0) を除く。J-c1 の jc1_reference 行は残す (p006_a_lists と同じ)
  学習・T-alt: pool 窓から自 group の構造のうち COCONUT に無いものを除く (fold 内自然被覆、PROP-006 §2.4)

  CASMI_P002_DIR=data/processed/p010/talt scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p010_pubchem_cands.py \\
      --k1 2000 --k 100 --a-logits-dir data/processed/p010/talt --out data/processed/p010/pc/talt_t0.parquet
出力 (分子 × K1 × 候補): qid / k1 / prow (索引の行) / smiles / key / charge / mass / s1 / r1 (前段の行順位) / s2 /
  r2 (M1 の候補の順位 1..K) / is_truth。--k1 に複数を渡すと k1 ごとの表 (key の計算は共有)。
加えて分子ごとの記録 (窓の件数・時間・正解の位置) を <out>.mol.parquet に。
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.channels.pubfp import N_BITS_PUB, _fp_one  # noqa: E402
from casmi.fp import N_BITS, ecfp4_bits, loglik  # noqa: E402
from casmi.metric import metric_key  # noqa: E402
from casmi.oof import oof_half  # noqa: E402
from casmi.pool import neutral_mass, truth_keyset  # noqa: E402
from casmi.pubchem import IDX_DIR, PubChemIndex, skeleton  # noqa: E402

P002 = Path(os.environ["CASMI_P002_DIR"])
POOL_DIR = ROOT / "data/processed/candidate_db/pool_v1"
SPLIT = ROOT / "data/processed/splits/split_v2"
G = {}


def a_prime_keys(q: pd.DataFrame) -> dict:
    """qid → A' の (自然被覆の) 候補 {key: SMILES} (SMILES は骨格の前選別に使う)。"""
    pool = pd.read_parquet(POOL_DIR / "pool.parquet", columns=["pidx", "key", "j_group", "smiles"])
    key, jg, psmi = pool["key"].to_numpy(), pool["j_group"].to_numpy(), pool["smiles"].to_numpy()
    g = pd.read_parquet(SPLIT / "groups.parquet", columns=["metric_key", "group_id"])
    own = g.groupby("group_id")["metric_key"].apply(set).to_dict()
    coco = set(pd.read_parquet(ROOT / "data/processed/candidate_db/coconut_2026-10.parquet", columns=["key"])["key"])
    jc1 = pd.read_parquet(SPLIT / "jc1_reference.parquet", columns=["group_id"])
    jc1_keys = set(g.loc[g["group_id"].isin(jc1["group_id"]), "metric_key"])
    cand = pd.read_parquet(P002 / "cand.parquet", columns=["qid", "pidx"])
    cand = cand[cand["qid"].isin(q.index)]
    out = {}
    for qid, d in cand.groupby("qid"):
        k = key[d["pidx"].to_numpy()]
        info = q.loc[qid]
        if info["set"].startswith("J-"):
            forced = jg[d["pidx"].to_numpy()] >= 0
            keep = ~forced | ((info["set"] == "J-c1") & pd.Series(k).isin(jc1_keys).to_numpy())
        else:
            o = own.get(int(info["group_id"]), set())
            keep = np.array([(kk not in o) or (kk in coco) for kk in k])
        out[qid] = dict(zip(k[keep], psmi[d["pidx"].to_numpy()][keep]))
    return out


def walk(order, rows_smi, rows_charge, ak, a_skel, kk, keycache, skelcache):
    """後段の順 (order = 窓内の行の添字) に、A' と重複・リスト内重複を飛ばして上位 kk 本。
    metric key は「重原子の骨格」(casmi.pubchem.skeleton) が A' の候補かリスト内の候補と一致した行にだけ計算する
    (同じ key ⇒ 同じ骨格、の必要条件。PROP-006 §6.1 で例外 0 件)。骨格が一致しない行は key を見ずに採る —
    採否は key を全部計算した場合と同じ。採った行の key は後で計算する (post_keys、提出時は不要なので時間を分けて測る)。
    同じ key の荷電種が先に来たら、後から来た電荷 0 の表記に差し替える (順位は先着の位置)。"""
    lst, seen, lskel = [], {}, {}

    def key_of(i):
        if i not in keycache:
            keycache[i] = metric_key(rows_smi[i])
        return keycache[i]

    for i in order:
        if i not in skelcache:
            skelcache[i] = skeleton(rows_smi[i])
        sk = skelcache[i]
        if sk is None:
            continue
        if sk not in a_skel and sk not in lskel:
            if len(lst) >= kk:
                break
            lskel.setdefault(sk, []).append(len(lst))
            lst.append([int(i), None, int(rows_charge[i])])
            continue
        k = key_of(i)
        if k is None or k in ak:
            continue
        for j in lskel.get(sk, []):           # 同じ骨格のリスト内の候補の key を遅延計算して登録
            if lst[j][1] is None:
                lst[j][1] = key_of(lst[j][0])
                seen.setdefault(lst[j][1], j)
        if k in seen:
            j = seen[k]
            if lst[j][2] != 0 and rows_charge[i] == 0:
                lst[j] = [int(i), k, 0]   # 表記 (行) だけ電荷 0 に差し替え、順位は先着の位置
            continue
        if len(lst) >= kk:
            break
        seen[k] = len(lst)
        lskel.setdefault(sk, []).append(len(lst))
        lst.append([int(i), k, int(rows_charge[i])])
    return lst


def post_keys(lst, rows_smi, keycache):
    """骨格だけで採った行の key を計算する。key が None の行 (公式 key の計算不能) は除く。"""
    out = []
    for i, k, c in lst:
        if k is None:
            if i not in keycache:
                keycache[i] = metric_key(rows_smi[i])
            k = keycache[i]
        if k is not None:
            out.append((i, k, c))
    return out


def work(task):
    qid, masses, LA, LP, truth_smiles = task
    ix, k1s, kk = G["ix"], G["k1s"], G["k"]
    t = {"qid": qid}
    t0 = time.perf_counter()
    w = ix.window(masses)
    smi = ix.smiles(w)
    t["window_n"] = len(w)
    # 前段: A の FPNet (ECFP4) で窓の行を並べ、上位 max(K1) 行 (key は計算しない)
    bits, ok = np.zeros((len(w), N_BITS), bool), np.zeros(len(w), bool)
    for i, s in enumerate(smi):
        b = ecfp4_bits(s)
        if b is not None:
            bits[i], ok[i] = b, True
    s1 = np.stack([loglik(LA[j], bits) for j in range(len(LA))], 1).mean(1) if len(w) else np.zeros(0)
    s1 = np.where(ok, s1, -np.inf)
    o1 = np.lexsort((w, -s1))
    o1 = o1[np.isfinite(s1[o1])][:max(k1s)]
    r1 = np.zeros(len(w), np.int64)
    r1[o1] = np.arange(1, len(o1) + 1)
    t["t_stage1"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    # 後段: A' の FPNet (6,930 bit) で前段の行を採点
    sel = G["bits_pub"]
    B = np.zeros((len(o1), N_BITS_PUB), bool)
    for j, i in enumerate(o1):
        f = _fp_one(smi[i])
        assert f is not None, f"{qid}: 6,930 bit FP 不能 {smi[i]}"
        B[j] = f[sel].astype(bool)
    s2r = np.stack([loglik(LP[j], B) for j in range(len(LP))], 1).mean(1) if len(o1) else np.zeros(0)
    s2 = np.full(len(w), -np.inf)
    s2[o1] = s2r
    t["t_stage2"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    ak_smi = G["akeys"].get(qid, {})
    ak, truth = set(ak_smi), truth_keyset(truth_smiles)
    a_skel = {skeleton(x) for x in ak_smi.values()} - {None}
    charge = np.asarray(ix.charge[w]) if len(w) else np.zeros(0)
    cache, scache, dfs, t_post, n_post = {}, {}, [], 0.0, 0
    for k1 in k1s:
        cand = o1[r1[o1] <= k1]
        order = cand[np.lexsort((r1[cand], -s2[cand]))]
        lst = walk(order, smi, charge, ak, a_skel, kk, cache, scache)
        tp = time.perf_counter()
        n0 = len(cache)
        lst = post_keys(lst, smi, cache)
        t_post += time.perf_counter() - tp
        n_post += len(cache) - n0
        df = pd.DataFrame({"qid": qid, "k1": k1, "prow": w[[x[0] for x in lst]] if lst else np.zeros(0, np.int64),
                           "smiles": [smi[x[0]] for x in lst],
                           "key": [x[1] for x in lst], "charge": [x[2] for x in lst],
                           "mass": np.asarray(ix.mass[w[[x[0] for x in lst]]], float) if lst else np.zeros(0),
                           "s1": [s1[x[0]] for x in lst], "r1": [int(r1[x[0]]) for x in lst],
                           "s2": [s2[x[0]] for x in lst], "r2": np.arange(1, len(lst) + 1)})
        df["is_truth"] = df["key"].isin(truth)
        hit = df[df["is_truth"]]
        t[f"truth_r2_k1_{k1}"] = int(hit["r2"].min()) if len(hit) else 0
        t[f"list_n_k1_{k1}"] = len(df)
        dfs.append(df)
    t["t_walk"] = time.perf_counter() - t0 - t_post   # 提出時に掛かる分 (骨格 + 衝突した行の key)
    t["t_post_keys"] = t_post                          # 採った行の key (手元の採点用。提出時は不要)
    t["n_keys_walk"] = len(cache) - n_post
    t["n_keys"] = len(cache)
    return pd.concat(dfs, ignore_index=True), t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k1", default="1000", help="前段の行数。カンマ区切りで複数 (G0-4 の比較、行に k1 列)")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--sets", default="", help="カンマ区切りで set を限定")
    ap.add_argument("--a-logits-dir", required=True, help="A の FPNet logits (fpnet_h{0,1}_logits.npy / fpnet_logit_rows.npy) の dir")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--qids", default="", help="分子を限定する (カンマ区切り。作り直しの差し替え用)")
    ap.add_argument("--qids-file", default="", help="分子を限定する (1 行 1 qid のファイル。PROP-017 の学習 fold の表)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 16)))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_start = time.time()
    q = pd.read_parquet(P002 / "queries.parquet").set_index("qid")
    if a.sets:
        q = q[q["set"].isin(a.sets.split(","))]
    if a.qids:
        q = q.loc[a.qids.split(",")]
    if a.qids_file:
        q = q.loc[[x for x in open(a.qids_file).read().split() if x]]
    if a.limit:
        q = q.iloc[:a.limit]
    qs = pd.read_parquet(P002 / "query_spectra.parquet")
    qs_pos = qs.reset_index(drop=True).groupby("qid").indices
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "precursor_mz", "adduct"])
    m_of = pd.Series(neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"]), index=meta["row"])
    AD = Path(a.a_logits_dir)
    lrows = np.load(AD / "fpnet_logit_rows.npy")
    lpos = pd.Series(np.arange(len(lrows)), index=lrows)
    LA = [np.load(AD / f"fpnet_h{h}_logits.npy", mmap_mode="r") for h in (0, 1)]
    LP = [np.load(P002 / f"logits_h{h}.npy", mmap_mode="r") for h in (0, 1)]
    assert all(len(x) == len(qs) for x in LP), "A' の logits の行数が query_spectra と違う"
    bits_pub = np.load(ROOT / "data/processed/p008/public/coco/fp_bits.npy")
    assert len(bits_pub) == N_BITS_PUB
    k1s = sorted(int(x) for x in a.k1.split(","))
    G.update(ix=PubChemIndex(os.environ.get("P006_IDX", IDX_DIR)), k1s=k1s, k=a.k,
             bits_pub=bits_pub, akeys=a_prime_keys(q))
    tasks = []
    for qid, info in q.iterrows():
        p = qs_pos[qid]
        rows = qs["row"].to_numpy()[p]
        pa = lpos.reindex(rows).to_numpy()
        assert not np.isnan(pa).any(), f"{qid}: A の FPNet logits が無い"
        pa = pa.astype(np.int64)
        if info["set"].startswith("J-"):
            la = (LA[0][pa].astype(np.float32) + LA[1][pa].astype(np.float32)) / 2
            lp = (LP[0][p].astype(np.float32) + LP[1][p].astype(np.float32)) / 2
        else:
            h = int(oof_half(info["group_id"], 0))
            la, lp = LA[1 - h][pa].astype(np.float32), LP[1 - h][p].astype(np.float32)
        tasks.append((qid, m_of.reindex(rows).to_numpy(), la, lp, info["truth_smiles"]))
    print(f"分子 {len(tasks):,} / K1 {a.k1} / K {a.k}", flush=True)
    dfs, recs = [], []
    with get_context("fork").Pool(a.workers) as pool:
        for i, (df, t) in enumerate(pool.imap_unordered(work, tasks, chunksize=1)):
            dfs.append(df)
            recs.append(t)
            if i % 500 == 0:
                print(f"  {i:,}/{len(tasks):,} {time.time() - t_start:.0f}s", flush=True)
    out = pd.concat(dfs, ignore_index=True)
    mol = pd.DataFrame(recs)
    assert (mol[f"list_n_k1_{k1s[-1]}"] > 0).mean() > 0.9, "PubChem の候補がほぼ空 (配線を疑う)"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)
    mol.to_parquet(str(a.out).replace(".parquet", ".mol.parquet"), index=False)
    tt = mol[["t_stage1", "t_stage2", "t_walk"]].sum(1)
    print(f"候補 {len(out):,} 行 / 1 分子の秒 p50 {tt.median():.2f} p99 {tt.quantile(.99):.2f} / "
          f"全体 {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
