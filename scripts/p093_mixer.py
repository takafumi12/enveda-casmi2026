"""PROP-093: mixer (query ごとの順位学習、LightGBM lambdarank) の学習・OOF の分位写像・ゲートの境目・自己テストの資産 (§2・R2 R3・R5・R6・B2・B4)。

- 正解の段階 = round(Tc × 10) (0-10)、group = (query spectrum, 窓の index)、評価 = NDCG@10
- 記録用の hold-out = scaffold の fold 0 (fold 1-4 で学習した模型で読む。得の証拠には引用しない、止める線は「明らかに cosine より悪い」だけ)
- 分位写像: 5 fold (scaffold) の OOF の点で、各 group の mixer の上位 N の点の分布 → cosine の上位 N の cosine の分布 (N = 本線の近傍の数 200)
- 本番の mixer = 全部の group で同じ設定で学習した 1 本。OOF の点と本番の点の分位の差を記録する
- ゲートの境目 = J-np (np-examples の 1,184 本、ラベルを使わない) の推定誤差 e の 25 / 75 百分位
- 自己テスト (C8): 既知の spectrum 8 本の埋め込み・e と、hold-out の組 64 行の mixer の点・写した重み・g を保存
出力: data/processed/p093/assets[_stub]/{p093_meta.json, mixer.txt, qmap.json, gate.json, selftest.npz}
      experiments/evidence/p093-mixer/<tag>.json (hold-out の記録)
usage: scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p093_mixer.py --pairs proxy_stub_lim300 --emb stub
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p093_lib as X  # noqa: E402

DATA = os.path.realpath(os.path.join(ROOT, "data"))
OUTD = os.path.join(DATA, "processed/p093")
EV = os.path.join(ROOT, "experiments/evidence/p093-mixer")
N_NEIGH = 200          # 本線の近傍の数 (eng_runner の E.CFG.N_ANALOG = 200)
PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], learning_rate=0.05, num_leaves=31,
              min_data_in_leaf=50, feature_fraction=0.9, lambdarank_truncation_level=20, verbose=-1, seed=93,
              deterministic=True, force_row_wise=True)
N_ROUNDS = 300
CAT = [X.FEATS.index("ref_lib")]


def grp_sizes(gid):
    _, cnt = np.unique(gid, return_counts=True)
    assert (np.diff(gid) >= 0).all(), "gid が並んでいない"
    return cnt


def fit(Xa, lab, gid, threads):
    import lightgbm as lgb
    ds = lgb.Dataset(Xa, lab, group=grp_sizes(gid), categorical_feature=CAT, free_raw_data=False)
    return lgb.train(dict(PARAMS, num_threads=threads), ds, num_boost_round=N_ROUNDS)


def ndcg10(score, lab, gid):
    out = []
    for g in np.unique(gid):
        k = gid == g
        s, r = score[k], lab[k]
        o = np.argsort(-s, kind="mergesort")[:10]
        gains = (2.0 ** r[o] - 1) / np.log2(np.arange(2, len(o) + 2))
        ideal = np.sort(r)[::-1][:10]
        ig = ((2.0 ** ideal - 1) / np.log2(np.arange(2, len(ideal) + 2))).sum()
        out.append(gains.sum() / ig if ig > 0 else np.nan)
    return np.array(out)


def topn_maxtc(score, y, gid, n=N_NEIGH):
    out = []
    for g in np.unique(gid):
        k = gid == g
        o = np.argsort(-score[k], kind="mergesort")[:n]
        out.append(y[k][o].max())
    return np.array(out)


def top_dist(score, gid, n=N_NEIGH):
    v = []
    for g in np.unique(gid):
        s = score[gid == g]
        v.append(np.sort(s)[::-1][:n])
    return np.concatenate(v)


def jnp_specs():
    t = pq.read_table(os.path.join(DATA, "raw/train.parquet"),
                      columns=["ingest_lib", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "ionization_mode"],
                      filters=[("ingest_lib", "==", "enveda-np-examples")]).to_pandas()
    assert len(t) > 1000, len(t)
    specs = []
    for r in t.itertuples():
        a_ = np.asarray(r.ms2_mzs, np.float32); b_ = np.asarray(r.ms2_normalized_intensities, np.float32)
        k_ = a_ <= float(r.precursor_mz) + 2.0
        a_, b_ = a_[k_], b_[k_]
        specs.append((a_, b_ / b_.max() if len(b_) and b_.max() > 0 else b_))
    pols = np.where(t.ionization_mode.astype(str) == "positive", 1.0, -1.0)
    return specs, t.precursor_mz.to_numpy(np.float64), pols


def main(pairs_tag: str, emb: str) -> None:
    t0 = time.time()
    threads = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
    X.ST.clear(); X.ST.update(active=False, stub=(emb == "stub"), ms2ds_dir=os.path.join(OUTD, "ms2ds"))
    z = np.load(os.path.join(OUTD, f"pairs_{pairs_tag}.npz"))
    assert list(z["feats"]) == X.FEATS, "特徴の並びが p093_lib と違う"
    Xa, y, gid, qi = z["X"], z["y"], z["gid"], z["qi"]
    lab = np.clip(np.rint(y * 10), 0, 10).astype(np.int32)
    qs = pd.read_parquet(os.path.join(OUTD, f"pairs_{pairs_tag}_q.parquet"))
    fold = qs.fold.to_numpy()[qi]
    # 記録用の hold-out (fold 0)
    tr_, ho = fold != 0, fold == 0
    mA = fit(Xa[tr_], lab[tr_], gid[tr_], threads)
    sA = mA.predict(Xa[ho])
    c, m = Xa[ho, 0], Xa[ho, 1]
    rec = dict(n_pairs=int(len(y)), n_group=int(len(np.unique(gid))), n_ho_group=int(len(np.unique(gid[ho]))))
    for nm, sc in (("mixer", sA), ("cos", c), ("ms2ds", m)):
        rec[f"ndcg10_{nm}"] = float(np.nanmean(ndcg10(sc, lab[ho], gid[ho])))
        mt = topn_maxtc(sc, y[ho], gid[ho])
        rec[f"top{N_NEIGH}_maxtc_{nm}_median"] = float(np.median(mt)); rec[f"top{N_NEIGH}_maxtc_{nm}_mean"] = float(mt.mean())
    # e の 4 分位ごと (R1)
    eq = Xa[ho, X.FEATS.index("e_q")]
    gg = gid[ho]
    ge = pd.Series(eq).groupby(gg).first()
    qcut = pd.qcut(ge.rank(method="first"), 4, labels=False)
    by_e = {}
    nd_m = pd.Series(ndcg10(sA, lab[ho], gg), index=np.unique(gg)); nd_c = pd.Series(ndcg10(c, lab[ho], gg), index=np.unique(gg))
    for qq in range(4):
        ids = qcut.index[qcut == qq]
        by_e[f"q{qq}"] = dict(n=len(ids), ndcg10_mixer=float(nd_m.reindex(ids).mean()), ndcg10_cos=float(nd_c.reindex(ids).mean()))
    rec["by_e_quartile"] = by_e
    rec["worse_than_cos"] = bool(rec["ndcg10_mixer"] < rec["ndcg10_cos"] or
                                 rec[f"top{N_NEIGH}_maxtc_mixer_median"] < rec[f"top{N_NEIGH}_maxtc_cos_median"])
    print(f"[mixer] hold-out {json.dumps({k: v for k, v in rec.items() if k != 'by_e_quartile'})} ({time.time()-t0:.0f}s)", flush=True)
    # OOF (scaffold 5 fold) → 分位写像
    oof = np.zeros(len(y))
    for f in range(5):
        k = fold == f
        mf = fit(Xa[~k], lab[~k], gid[~k], threads)
        oof[k] = mf.predict(Xa[k])
    ps = np.linspace(0, 1, 201)
    xs = np.quantile(top_dist(oof, gid), ps)
    ys = np.quantile(top_dist(Xa[:, 0], gid), ps)        # cosine の上位 N の cosine の分布
    xs = np.maximum.accumulate(xs + np.arange(len(xs)) * 1e-9)
    # 本番の mixer
    mF = fit(Xa, lab, gid, threads)
    sF = mF.predict(Xa)
    rec["final_vs_oof_score_q"] = dict(oof=np.quantile(top_dist(oof, gid), [0.1, 0.5, 0.9]).round(4).tolist(),
                                       final=np.quantile(top_dist(sF, gid), [0.1, 0.5, 0.9]).round(4).tolist())
    # ゲートの境目: J-np の query spectrum の e (ラベルを使わない)
    specs, precs, pols = jnp_specs()
    e_j = X.est_err(specs, precs, pols)
    lo, hi = float(np.quantile(e_j, 0.25)), float(np.quantile(e_j, 0.75))
    if hi <= lo:
        hi = lo + 1e-6
    gj = X.gate(e_j, lo, hi)
    rec["gate"] = dict(lo=lo, hi=hi, jnp_spec_p_gpos=float((gj > 0).mean()), jnp_spec_mean_g=float(gj.mean()),
                       train_q_e_q=np.quantile(Xa[:, X.FEATS.index("e_q")], [0.25, 0.5, 0.75]).round(5).tolist(),
                       jnp_e_q=np.quantile(e_j, [0.25, 0.5, 0.75]).round(5).tolist())
    # 資産
    adir = os.path.join(OUTD, "assets_stub" if emb == "stub" else "assets")
    os.makedirs(adir, exist_ok=True)
    if emb != "stub":     # 実行時に読む MS2DS の重み・設定と参照の前計算を資産に置く (attach は P093_DIR/ms2ds と P093_DIR/ref_emb.npz を読む)
        import shutil
        os.makedirs(os.path.join(adir, "ms2ds"), exist_ok=True)
        for f in ("encoder.pt", "evaluator.pt", "settings.json", "evaluator_settings.json"):
            shutil.copyfile(os.path.join(OUTD, "ms2ds", f), os.path.join(adir, "ms2ds", f))
        shutil.copyfile(os.path.join(OUTD, "ms2ds", "ref_emb.npz"), os.path.join(adir, "ref_emb.npz"))
    mF.save_model(os.path.join(adir, "mixer.txt"))
    json.dump(dict(xs=xs.tolist(), ys=ys.tolist()), open(os.path.join(adir, "qmap.json"), "w"))
    json.dump(dict(lo=lo, hi=hi, src="J-np query spectra e (25/75 pct)"), open(os.path.join(adir, "gate.json"), "w"))
    # 自己テスト: J-np の 8 本と hold-out の組 64 行 (読み直した mixer の点で保存)
    import lightgbm as lgb
    mR = lgb.Booster(model_file=os.path.join(adir, "mixer.txt"))
    sel = np.linspace(0, len(specs) - 1, 8).astype(int)
    st_specs = [specs[i] for i in sel]
    st_emb = X.embed(st_specs, precs[sel], pols[sel]); st_err = X.est_err(st_specs, precs[sel], pols[sel])
    Xst = Xa[np.flatnonzero(ho)[:64]]
    sc = mR.predict(Xst)
    qm = dict(xs=xs, ys=ys)
    np.savez(os.path.join(adir, "selftest.npz"), mz=np.array([s[0] for s in st_specs], dtype=object),
             it=np.array([s[1] for s in st_specs], dtype=object), prec=precs[sel], pol=pols[sel], emb=st_emb, err=st_err,
             X=Xst, score=sc, w=X.qmap_apply(sc, qm), g=X.gate(st_err, lo, hi))
    meta = dict(stub=(emb == "stub"), pairs=pairs_tag, feats=X.FEATS, k_union=X.K_UNION, n_neigh=N_NEIGH, params=PARAMS,
                n_rounds=N_ROUNDS, lightgbm=lgb.__version__, created=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(meta, open(os.path.join(adir, "p093_meta.json"), "w"), indent=1)
    os.makedirs(EV, exist_ok=True)
    json.dump(dict(rec, meta=meta), open(os.path.join(EV, f"{pairs_tag}.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[mixer] 資産 {adir} ({time.time()-t0:.0f}s)", flush=True)
    print(json.dumps(rec, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--emb", choices=["stub", "real"], required=True)
    a = ap.parse_args()
    main(a.pairs, a.emb)
