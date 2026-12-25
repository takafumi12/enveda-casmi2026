"""PROP-136 段 1: R_m (測る版) の模擬の問いの構造・前駆体の ppm・参照から外す行を決める (論点 2 の仕様の表、.venv、CPU)。

仕様 (PROP §論点 2 の表、p136-rule の値の前に固定した規則):
  構造     = roles_v2 の練習問題 (role sim) のうち構造ごと外した側 (holdout struct、excl_keys に居る 9,979 構造) だけ。
             問いだけ外した側 (1,191) は使わない。入口で `roles.assert_sealed_queries` (EV1・FC1 と key・塊・Tc ≥ 0.85 の近傍 0 件)
  規模     = Ahmed の 4 fold と同じ 5,350 構造。NP と合成の比を Ahmed の fold の名 (np・nplib・plusk 対 syn、~7:3) に合わせ、
             こちらは NP_Score (roles の np_score > 0 を NP) で分けて
             seed 固定 (SEED) で層ごとに引く。源ごとの数・library 2 つ以上の割合・timsTOF の行の割合を Ahmed の fold と並べて記録
  問い     = その構造の train の行 (up1 が学んでいない行だけ = row_excl が全部 True、を assert)
  ppm      = 練習問題の構造ごと外した側 (9,979 構造) の timsTOF の行の precursor_error_ppm (|ppm| < 8、Ahmed の lib 9 と同じ切り)
  参照 L   = simulate_v1ctx.py の P136_SIM_MODE=m (up1 の外す行 row_excl を常に隠す。c1 だけ問いの library 以外の自分の行を戻し、
             hinj (δ_O の H の c1) と同じく写し R95 (照合の点 ≥ 0.95 か peak の写し) は戻さない。本数の上限は hinj に無いので置かない)

出力: data/processed/p136/tab_m/sim_m/{sids.txt,ppm_pool.npy,queries.parquet}、evidence experiments/evidence/p136-s1/sim_m_queries.json
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p136/sim_m_queries.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from casmi import roles  # noqa: E402

DATA = Path("/path/to/enveda/data")
P = (DATA / "processed" / "p136").resolve()
SPEC = P / "spec_cache"
OUT = P / "tab_m" / "sim_m"
EV = REPO / "experiments" / "evidence" / "p136-s1"
SIM_FOLDS = ["np", "nplib", "syn", "plusk"]
N_Q = 5350
SEED = 136


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def describe(sids, st, meta_sid, tims_row, nlib_of, np_of):
    sids = np.asarray(sids, np.int64)
    keys = st.key.to_numpy()[sids]
    nps = np.array([np_of.get(k, np.nan) for k in keys])
    m = np.isin(meta_sid, sids)
    has_tims = np.zeros(len(st), bool)
    has_tims[np.unique(meta_sid[tims_row])] = True
    return dict(n=int(len(sids)), np_score_gt0=float(np.nanmean(nps > 0)), np_score_nan=int(np.isnan(nps).sum()),
                nlib_ge2=float(np.mean(nlib_of[sids] >= 2)), n_rows=int(m.sum()),
                tims_row_share=float(tims_row[m].mean()), struct_with_tims=float(has_tims[sids].mean()))


def main():
    st = pd.read_parquet(SPEC.parent / "work_s" / "train_structs.parquet", columns=["sid", "key"])
    assert (st.sid.to_numpy() == np.arange(len(st))).all()
    rs = roles._structs()
    full = pd.read_parquet(roles.RV / "structs.parquet", columns=["key", "np_score", "smiles_orig"])
    np_of = dict(zip(full.key, full.np_score))
    sm_of = dict(zip(full.key, full.smiles_orig))
    sp = pd.read_parquet(roles.RV / "spectra.parquet", columns=["row", "instrument_type", "tims", "excl"])
    meta = pd.read_parquet(SPEC / "spec_meta.parquet", columns=["sid", "lib", "precursor_error_ppm"])
    assert len(sp) == len(meta) and (sp.row.to_numpy() == np.arange(len(sp))).all()
    rx = np.load(P / "work_m" / "row_excl.npy")
    assert rx.dtype == bool and len(rx) == len(meta) and int(rx.sum()) == int((sp.excl != "").sum()) == 121666
    meta_sid = meta.sid.to_numpy()
    itype = sp.instrument_type.astype(str).str.lower()
    tims_row = itype.str.contains("tims").to_numpy() | sp.tims.to_numpy().astype(bool)
    nlib_of = meta.groupby("sid").lib.nunique().reindex(np.arange(len(st)), fill_value=0).to_numpy()

    # ---- 構造ごと外した側の練習問題 9,979 → train の sid
    prac = rs[(rs.role == "sim") & (rs.holdout == "struct")]
    assert len(prac) == 9979, len(prac)
    ek = roles.excl_keys()
    assert set(prac.key) <= ek, "練習問題の構造ごとの側が excl_keys に居ない"
    k2s = st.groupby("key").sid.apply(list).to_dict()
    miss = [k for k in prac.key if k not in k2s]
    multi = {k: k2s[k] for k in prac.key if len(k2s.get(k, [])) > 1}
    prac = prac[prac.key.isin(k2s)].copy()
    # 同じ key の sid が複数あるときは spectrum の多い sid を代表に (Ahmed の問いは sid の単位。他の sid の行は row_excl で隠れたまま)
    nspec = np.bincount(meta_sid, minlength=len(st))
    prac["sid"] = [max(k2s[k], key=lambda s: (nspec[s], -s)) for k in prac.key]
    prac["np_score"] = prac.key.map(np_of)
    prac["nlib"] = nlib_of[prac.sid.to_numpy()]
    prac = prac[nspec[prac.sid.to_numpy()] > 0].reset_index(drop=True)

    # ---- Ahmed の 4 fold
    sp_a = pd.read_parquet(SPEC / "split.parquet")
    a_sids = np.sort(sp_a[sp_a.fold.isin(SIM_FOLDS)].sid.to_numpy())
    assert len(a_sids) == N_Q
    a_np = np.array([np_of.get(k, np.nan) for k in st.key.to_numpy()[a_sids]])
    a_fold = sp_a.set_index("sid").fold.reindex(a_sids).to_numpy()
    # NP と合成の比は Ahmed の fold の名で数える (np・nplib・plusk = NP、syn = 合成、~7:3)。こちらの側は fold が無いので NP_Score > 0 で分ける
    # (仕様の表の「NP と合成の比 (~7:3) に NP_Score で合わせて」。Ahmed の 4 fold 自身の NP_Score > 0 の割合は記述に残す)
    share_np = float(np.mean(a_fold != "syn"))
    n_np = int(round(share_np * N_Q))
    a_np_by_fold = {f: dict(n=int((a_fold == f).sum()), np_score_gt0=float(np.nanmean(a_np[a_fold == f] > 0))) for f in SIM_FOLDS}

    # ---- 層ごとに seed 固定で引く (NP_Score > 0 と ≤ 0)
    rng = np.random.default_rng(SEED)
    is_np = (prac.np_score > 0).to_numpy()
    i_np, i_sy = np.flatnonzero(is_np), np.flatnonzero(~is_np)
    assert len(i_np) >= n_np and len(i_sy) >= N_Q - n_np, (len(i_np), len(i_sy), n_np)
    pick = np.sort(np.r_[rng.choice(i_np, n_np, replace=False), rng.choice(i_sy, N_Q - n_np, replace=False)])
    Q = prac.iloc[pick].reset_index(drop=True)
    sids = np.sort(Q.sid.to_numpy())
    assert len(set(sids)) == N_Q

    # ---- 問いの spectrum は up1 が学んでいない行だけ (構造ごと外した構造は全行 row_excl)
    rows_q = np.flatnonzero(np.isin(meta_sid, sids))
    assert rx[rows_q].all(), "問いの構造の行に up1 が学んだ行がある"
    # ---- 封印 (EV1・FC1 と塊・近傍 0 件)
    seal = roles.assert_sealed_queries(set(Q.key), where="p136 R_m sim queries", smiles={k: sm_of[k] for k in Q.key if k in sm_of})

    # ---- ppm の pool: 9,979 構造の timsTOF の行
    prow = np.isin(meta_sid, prac.sid.to_numpy()) & tims_row
    pp = meta.precursor_error_ppm.to_numpy()[prow]
    pp = pp[np.isfinite(pp) & (np.abs(pp) < 8)]
    assert len(pp) > 1000, len(pp)
    l9 = meta.precursor_error_ppm.to_numpy()[meta.lib.to_numpy() == 9]
    l9 = l9[np.abs(l9) < 8]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sids.txt").write_text("".join(f"{s}\n" for s in sids))
    np.save(OUT / "ppm_pool.npy", pp.astype(np.float64))
    Q[["sid", "key", "source", "np_score", "nlib", "cluster"]].to_parquet(OUT / "queries.parquet", index=False)
    q5 = lambda x: [round(float(v), 3) for v in np.percentile(x, [5, 25, 50, 75, 95])]
    info = dict(
        rule="論点 2 の仕様の表 (p136-rule)", seed=SEED, n_practice_struct=9979, n_practice_with_sid=int(len(prac)),
        keys_without_sid=len(miss), keys_multi_sid=len(multi),
        ahmed=describe(a_sids, st, meta_sid, tims_row, nlib_of, np_of) | dict(fold_counts=sp_a[sp_a.fold.isin(SIM_FOLDS)].fold.value_counts().to_dict(),
                                                                              np_share_by_fold_name=share_np, np_score_by_fold=a_np_by_fold),
        r_m=describe(sids, st, meta_sid, tims_row, nlib_of, np_of) | dict(source_counts=Q.source.value_counts().to_dict(), n_np_target=n_np),
        practice_all=describe(prac.sid.to_numpy(), st, meta_sid, tims_row, nlib_of, np_of) | dict(source_counts=prac.source.value_counts().to_dict()),
        ppm=dict(r_m_pool_n=int(len(pp)), r_m_q=q5(pp), ahmed_lib9_n=int(len(l9)), ahmed_lib9_q=q5(l9),
                 r_m_lib_counts=pd.Series(meta.lib.to_numpy()[prow]).value_counts().to_dict()),
        timsTOF_def="instrument_type に 'tims' を含む行 ∪ roles の tims 列",
        m14_1=("c1 で戻す行の上限: hinj (scripts/p134/hinj.py の h_c1) に本数の上限は無く、正解の構造の行を戻して問いの library の行と "
               "写し R95 (p122・p123 の extra) を隠し直すだけ。R_m の c1 も同じ: 問いの library 以外の自分の行を全部戻し、同じ極性・library の窓の "
               "R95 (照合の点 ≥ 0.95 か peak の写し) を除く。窓の写しでない行が 0 本の c1 は問いにしない (p117 の SKIP_C1_MASS・SKIP_C1_COPY と同じ)。"
               "p117 の h_c1 の 10 本の上限 (C1_CAP) は旧の H′ の作りで hinj には無い"),
        m14_2=("NP と合成の比は Ahmed の fold の名 (np・nplib・plusk 対 syn = 72:28) に合わせ、こちらは NP_Score > 0 で分けた。"
               "Ahmed の 4 fold 自身の NP_Score > 0 は 40% (syn 1%・plusk 14%・nplib 61%・np 87%) で、NP_Score の割合では合わない (要確認、記述)"),
        query_rows=int(len(rows_q)), query_rows_all_row_excl=True, sealed=seal,
        files=dict(sids_sha256=sha(OUT / "sids.txt"), ppm_sha256=sha(OUT / "ppm_pool.npy"), row_excl_sha256=sha(P / "work_m" / "row_excl.npy")),
    )
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "sim_m_queries.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=int))
    print(json.dumps(info, ensure_ascii=False, default=int))


if __name__ == "__main__":
    main()
