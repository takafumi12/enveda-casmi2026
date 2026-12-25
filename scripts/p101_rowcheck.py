"""PROP-101 gate 0 (b) と K-fold の対応表: 回収版 make_ranker3.py の build の組み立てを手元の engine 2 の材料に当て、
rank_train.npz の dataset A の行と照合する。あわせて J-np の分子 ↔ ranker の group の対応表 (group_map.json) を作る。

make_ranker3 の build(): cache の (候補・library の類似 lv・類縁 an[:80]・MetFrag) → rankfeat.rank_features(cfp, lv, afp, sims, logits, frag)。
cache (c2_np_recs2.pkl 等) は公開されていないので、p101_runner.py --dump が jnp_c1 (= c1) / jnp_c2 (= c2) で保存した
engine 2 の材料で置き換える。FP の 12 列 (15-20・25-30) は照合しない (logits=None。engine 2 の z で組んだ値は記述)。
  照合 (費用の目安, p101-g0-rule): 類縁 80 本、正解の行の候補の集合に依らない 9 列を A の同じ M の 250 group の正解の行と L∞ で比べ、
    最小 ≤ 1e-3 かつ 2 番目 > 1e-3 で「一致」。r = 一致 / 250。
  対応表 (K-fold 用、判定の量ではない): ranker (a) = A の group (c1 → M0・c2 → M1、類縁 80 か 200 のどちらかで一致、c1・c2 で食い違えば捨てる)。
    ranker (b) = Q=0 の group (base block の 31 列。c1 → S0・c2 → S1、類縁 80 か 200)。同じ group に 2 分子が当たれば捨てる。
  回収版のコードは repo の外 (data/external/cubres_enveda_casmi/) にあり、ファイルの path から読み込む (import 経路に足さない)。
  `python -I` で起動すること (台帳: 照合のみ・提出物に入れない)。
usage: scripts/run_limited.sh --cores 8 .venv/bin/python -I scripts/p101_rowcheck.py
出力: experiments/evidence/p101-g0/rowcheck.json・group_map.json
"""
import importlib.util
import json
import os
import pickle
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.realpath(os.path.join(ROOT, "data"))
sys.path.insert(0, os.path.join(ROOT, "src"))
RANKFEAT = os.path.join(DATA, "external/cubres_enveda_casmi/repo/reproduction/legacy-v2/ranker_lineage/original_sources/rankfeat.py")
ASSETS = os.path.join(DATA, "processed/kaggle_assets/casmi26-p026-b420-assets")
PV_NPZ = os.path.join(ASSETS, "casmi26-ranker-features/rank_train.npz")
OURS_NPZ = os.path.join(ASSETS, "casmi26-simulated-ranker-rows/sim_rank_rows_nofp.npz")
OUT = os.path.join(DATA, "processed/p101")
P093 = os.path.join(DATA, "processed/p093/diag")
EV = os.path.join(ROOT, "experiments/evidence/p101-g0")
COLS_FIXED = [0, 4, 5, 9, 10, 11, 12, 13, 21]          # 候補の集合に依らない列 (正解の行で照合)
COLS_SETDEP = [1, 2, 3, 6, 7, 8, 14, 22, 23, 24]       # 候補の集合に依る列 (記述)
COLS_FP = list(range(15, 21)) + list(range(25, 31))    # FP の 12 列 (記述、engine 2 の z)
TOL = 1e-3
N_A = 250


def _mk(s):
    from casmi.metric import metric_key
    try:
        return metric_key(s)
    except Exception:
        return None


def _nearest(V, v):
    import numpy as np
    d = np.abs(V - v[None, :]).max(1)
    o = np.argsort(d)
    return int(o[0]), float(d[o[0]]), float(d[o[1]])


def main():
    import numpy as np
    import pandas as pd
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    assert sys.flags.isolated, "python -I で起動する"
    spec = importlib.util.spec_from_file_location("cubres_rankfeat", RANKFEAT)
    rf = importlib.util.module_from_spec(spec); spec.loader.exec_module(rf)
    assert rf.N_FEAT == 31 and rf.N_ANALOG == 80
    z = np.load(PV_NPZ)
    X, Y, M, G = z["X"], z["Y"], z["M"], z["G"]
    zo = np.load(OURS_NPZ, allow_pickle=True)
    Xo, Yo, So, Go, Qo = zo["X"], zo["Y"], zo["S"], zo["G"], zo["Q"]
    res = {"rankfeat": RANKFEAT, "tol": TOL, "cols_fixed": COLS_FIXED}
    gmap = {"pv": {}, "ours": {}, "pv_by_comp": {}, "ours_by_comp": {}}
    for name, m in (("jnp_c1", 0), ("jnp_c2", 1)):
        D = {d["mid"]: d for d in pickle.load(open(os.path.join(OUT, name, "base", "rows_dump.pkl"), "rb"))}
        Fz = {d["mid"]: d for d in pickle.load(open(os.path.join(OUT, name, "base", "feats.pkl"), "rb"))}
        tr = pd.read_parquet(os.path.join(P093, name, "comp", "truth.parquet")).set_index("molecule_id")
        allsmi = sorted({s for d in Fz.values() for s in d["smiles"]})
        with Pool(len(os.sched_getaffinity(0))) as p:
            km = dict(zip(allsmi, p.map(_mk, allsmi, chunksize=256)))
        selA = (Y == 1) & (M == m) & (G < N_A)
        gA = G[selA]; XA = X[selA]
        VA = XA[:, COLS_FIXED]
        nA = {int(g): int(((G == g) & (M == m)).sum()) for g in np.unique(gA)}
        VB = X[(Y == 1) & (M == m) & (G >= N_A)][:, COLS_FIXED]
        selO = (Yo == 1) & (Qo == 0) & (So == m)
        gO = Go[selO]; VO = Xo[selO][:, :31][:, COLS_FIXED]
        rows = []
        for mid, d in D.items():
            t = tr.at[mid, "key"] if mid in tr.index else None
            ks = [km[s] for s in Fz[mid]["smiles"]]
            if t is None or t not in ks:
                rows.append(dict(mid=mid, truth_in_cand=False)); continue
            ti = ks.index(t)
            cfp = np.unpackbits(d["cfp"], axis=1)[:, :d["nbits"]]
            afp = np.unpackbits(d["afp"], axis=1)[:, :d["nbits"]] if d["afp"] is not None else None
            xs = {na: rf.rank_features(cfp, d["lib"], afp[:na] if afp is not None else None, d["asim"][:na], None, d["frag"])
                  for na in (80, 200)}   # 80 = make_ranker3 の build、200 = 本線 engine 2 の推論
            x = xs[80]
            i, best, second = _nearest(VA, x[ti, COLS_FIXED])
            dB = np.abs(VB - x[ti, COLS_FIXED][None, :]).max(1)
            g = int(gA[i])
            row = dict(mid=mid, truth_in_cand=True, nc=len(ks), best=best, second=second, g=g, nc_npz=nA[g], minB=float(dB.min()),
                       match=bool(best <= TOL and second > TOL))
            row.update({f"c{c}": float(abs(VA[i, j] - x[ti, c])) for j, c in enumerate(COLS_FIXED)})
            row.update({f"s{c}": float(abs(XA[i, c] - x[ti, c])) for c in COLS_SETDEP})
            row.update({f"f{c}": float(abs(XA[i, c] - Fz[mid]["Xp"][ti, c])) for c in COLS_FP})   # 記述: engine 2 の z で組んだ FP 列
            mp_pv = mp_o = None
            for na in (80, 200):   # 対応表: 80 か 200 のどちらかで一意に一致
                i2, b2, s2 = _nearest(VA, xs[na][ti, COLS_FIXED])
                if mp_pv is None and b2 <= TOL and s2 > TOL:
                    mp_pv = int(gA[i2])
                i3, b3, s3 = _nearest(VO, xs[na][ti, COLS_FIXED])
                if mp_o is None and b3 <= TOL and s3 > TOL:
                    mp_o = int(gO[i3])
            row.update(map_pv=mp_pv, map_ours=mp_o)
            rows.append(row)
            if mp_pv is not None:
                gmap["pv_by_comp"].setdefault(mid, {})[name] = mp_pv
            if mp_o is not None:
                gmap["ours_by_comp"].setdefault(mid, {})[name] = mp_o
        df = pd.DataFrame(rows)
        df.to_parquet(os.path.join(OUT, f"rowcheck_{name}.parquet"), index=False)
        tic = df[df.truth_in_cand]
        mt = tic[tic.match]
        res[name] = dict(n=len(D), truth_in_cand=int(df.truth_in_cand.sum()), match=int(tic.match.sum()), rate=round(float(tic.match.sum()) / 250, 4),
                         best_median=round(float(tic.best.median()), 5), best_q90=round(float(tic.best.quantile(0.9)), 5),
                         minB_median=round(float(tic.minB.median()), 5), closer_to_A_than_B=int((tic.best < tic.minB).sum()),
                         unique_g_among_match=int(mt.g.nunique()), nc_equal_among_match=int((mt.nc == mt.nc_npz).sum()),
                         col_match_rate={f"c{c}": round(float((tic[f"c{c}"] <= TOL).mean()), 4) for c in COLS_FIXED},
                         setdep_match_rate_among_match={f"s{c}": (round(float((mt[f"s{c}"] <= TOL).mean()), 4) if len(mt) else None) for c in COLS_SETDEP},
                         fp_match_rate_among_match={f"f{c}": (round(float((mt[f"f{c}"] <= 1e-2).mean()), 4) if len(mt) else None) for c in COLS_FP},
                         mapped_pv=int(tic.map_pv.notna().sum()), mapped_ours=int(tic.map_ours.notna().sum()))
        print(name, json.dumps(res[name]), flush=True)
    res["rate_mean"] = round((res["jnp_c1"]["rate"] + res["jnp_c2"]["rate"]) / 2, 4)
    # 対応表の確定: pv は c1・c2 の group が同じ (A1・A2 は G を共有) なら採る、片方だけならその値、食い違いは捨てる
    for mid, v in gmap["pv_by_comp"].items():
        vals = set(v.values())
        if len(vals) == 1:
            gmap["pv"][mid] = vals.pop()
    for mid, v in gmap["ours_by_comp"].items():
        gmap["ours"][mid] = sorted(set(v.values()))
    cnt = {}
    for g in gmap["pv"].values():
        cnt[g] = cnt.get(g, 0) + 1
    gmap["pv"] = {m_: g for m_, g in gmap["pv"].items() if cnt[g] == 1}   # 同じ group に 2 分子が当たったら両方捨てる
    allg = [g for gs in gmap["ours"].values() for g in gs]
    dup = {g for g in allg if allg.count(g) > 1}
    gmap["ours"] = {m_: gs for m_, gs in gmap["ours"].items() if not (set(gs) & dup)}
    gmap["mids"] = sorted(set(gmap["pv"]) | set(gmap["ours"]))
    res["map"] = dict(pv=len(gmap["pv"]), ours=len(gmap["ours"]), both=len(set(gmap["pv"]) & set(gmap["ours"])))
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, "rowcheck.json"), "w"), indent=1)
    json.dump(gmap, open(os.path.join(EV, "group_map.json"), "w"), indent=1)
    print(json.dumps(res["map"]), "rate_mean", res["rate_mean"], flush=True)


if __name__ == "__main__":
    main()
