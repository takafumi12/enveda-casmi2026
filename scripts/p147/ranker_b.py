"""PROP-147 段 2 (§2.1・§2.4): B の割りの OOF の ranker_m_b{k}。C の学習の行 (H・hx) に R_m の ranker の点 (e1_raw) を付けるとき、
その行の構造 (と塊・Tc ≥ 0.85 の近傍) を学んだ ranker を当てないために、B の割り (data/processed/p147/fit_b/b_split.parquet、
H ∪ hx ∪ R_m の構造を塊 ∪ ECFP4 Tc ≥ 0.85 の連結で成分にし sha256 で 5 つに割った物、fit_b.py --stage split) の割りごとに学び直す。

割り k の ranker の学習の問い = R_m の模擬の構造 (tab_m/sim_m/queries.parquet の 5,350) のうち B の割り k に居ない構造の問い。
成分は塊と Tc ≥ 0.85 の辺で閉じているので、割り k の構造に塊・Tc で当たる模擬の構造は全部割り k に居る (stage folds で
H・hx の割り k の構造との塊の一致・Tc ≥ 0.85 を数え直して 0 を assert)。学習の器・引数は scripts/p136/ranker_oof_m.sh と同じ
(train_v4_ranker.main、ctxlib.load_meta_all だけ外す sid を落とす包みに束縛し直す)。

  --stage folds  (.venv、rdkit 2026.3.3) → data/processed/p147/ranker_b/{folds.json,excl_<k>.txt}、evidence experiments/evidence/p147-s2/ranker_b_folds.json
  --stage train --fold k (.venv_p136、cwd = tab_m の根) → data/processed/p147/ranker_b/ranker_m_b<k>.{pkl,json}
  chain: scripts/p147/ranker_b.sh
"""
import argparse, hashlib, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.path.realpath(REPO / "data"))
OUT = DATA / "processed" / "p147" / "ranker_b"
SPLIT = DATA / "processed" / "p147" / "fit_b" / "b_split.parquet"
SQ = DATA / "processed" / "p136" / "tab_m" / "sim_m" / "queries.parquet"
EV = REPO / "experiments" / "evidence" / "p147-s2"
K = 5


def stage_folds():
    sys.path.insert(0, str(REPO / "src"))
    import numpy as np
    import pandas as pd
    from rdkit import DataStructs
    from casmi import metric, roles
    assert metric.rdkit_version_ok()
    OUT.mkdir(parents=True, exist_ok=True)
    b = pd.read_parquet(SPLIT)
    assert b.key.is_unique and len(b) == 8580
    fold = dict(zip(b.key, b.fold.astype(int)))
    sq = pd.read_parquet(SQ)
    sq["sid"] = sq.sid.astype(int)
    assert sq.sid.is_unique and len(sq) == 5350
    miss = set(sq.key) - set(fold)
    assert not miss, ("模擬の構造が B の割りに居ない", len(miss))
    sq["b"] = sq.key.map(fold)
    st = roles._all_structs().drop_duplicates("key").set_index("key")
    cl_of = st.cluster.to_dict()
    # 学習の行の側 (H・hx) の構造: b_split の src に H か hx を含む key
    lt = b[b.src.str.contains("H|hx")]
    # SMILES は fit_b.stage_split と同じ源 (H = p096 の正解、hx = p133 の panel の正解、模擬 = 台帳の smiles_orig)
    smi = {}
    for p in (DATA / "processed/p096/panels/h/truth.parquet", DATA / "processed/p133/hx/panel/truth.parquet"):
        t = pd.read_parquet(p, columns=["key", "smiles"])
        for kk, s in zip(t.key, t.smiles):
            smi.setdefault(kk, s)
    for kk in sq.key:
        smi.setdefault(kk, st.smiles_orig[kk])
    lt_m = lt[lt.key.isin(smi)]
    assert len(lt_m) == len(lt), ("学習の行の構造の SMILES が無い", len(lt) - len(lt_m))
    fps_l = roles._fps([smi[k] for k in lt_m.key]); fps_s = roles._fps([smi[k] for k in sq.key])
    excl, why = {}, {}
    for k in range(K):
        e = (sq.b == k).values
        excl[k] = sorted(sq.sid[e].tolist())
        # 閉じの確かめ: 割り k の学習の行の構造と塊・Tc ≥ 0.85 で当たる模擬の構造が、学習に残る側 (b != k) に 0
        lk = lt_m[lt_m.fold == k]
        cls_k = {c for c in (cl_of.get(x) for x in lt[lt.fold == k].key) if isinstance(c, str)}
        keep = ~e
        by_cl = int((sq.cluster.isin(cls_k).values & keep).sum())
        ref = [fps_l[i] for i in np.flatnonzero(lt_m.fold.values == k)]
        by_tc = int(sum(max(DataStructs.BulkTanimotoSimilarity(fps_s[i], ref), default=0.0) >= roles.TC_SIB for i in np.flatnonzero(keep)))
        by_key = int((sq.key.isin(set(lt[lt.fold == k].key)).values & keep).sum())
        why[k] = dict(excl=int(e.sum()), keep=int(keep.sum()), leak_by_key=by_key, leak_by_cluster=by_cl, leak_by_tc=by_tc,
                      lt_structs=int((lt.fold == k).sum()), lt_structs_with_smiles=int(len(lk)))
        assert by_key == 0 and by_cl == 0 and by_tc == 0, ("割り k の近傍が学習に残る", k, why[k])
        (OUT / f"excl_{k}.txt").write_text("\n".join(map(str, excl[k])) + "\n")
        print(f"[p147 ranker_b] fold {k}", why[k], flush=True)
    res = dict(prop="PROP-147", id="p147-s2 ranker_m_b の割り",
               rule="割り k の ranker = R_m の模擬の構造のうち B の割り (fit_b/b_split.parquet) の割り k に居ない構造の問いで学ぶ。"
                    "成分 (塊 ∪ Tc ≥ 0.85) が閉じているので割り k の学習の行の構造の近傍は全部外れる (leak_* = 0 を assert)",
               sim_structs=int(len(sq)), folds=why,
               excl_sha={k: hashlib.sha256("\n".join(map(str, excl[k])).encode()).hexdigest()[:16] for k in range(K)},
               split_sha=hashlib.sha256(SPLIT.read_bytes()).hexdigest()[:16])
    json.dump(res, open(OUT / "folds.json", "w"), indent=1, ensure_ascii=False)
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / "ranker_b_folds.json", "w"), indent=1, ensure_ascii=False)


def stage_train(k: int, args_rest):
    sys.path.insert(0, os.path.join(os.getcwd(), "work/analysis/fe_v4"))
    import ctxlib
    import train_v4_ranker as T
    excl = set(int(x) for x in (OUT / f"excl_{k}.txt").read_text().split())
    orig = ctxlib.load_meta_all
    m0 = orig()
    n_all = int((m0.has_truth > 0).sum())
    n_drop = int(((m0.has_truth > 0) & m0.sid.astype(int).isin(excl)).sum())
    assert n_drop > 0, "外す群が 0 (割りの配線を疑う)"
    hit = set(m0.sid.astype(int)) & excl
    print(f"[p147 ranker_b] fold {k}: 外す構造 {len(excl)} (meta に居る {len(hit)})、正解を含む群 {n_all} → {n_all - n_drop}", flush=True)

    def load_meta_excl():
        m = orig()
        return m[~m.sid.astype(int).isin(excl)].reset_index(drop=True)

    ctxlib.load_meta_all = load_meta_excl
    T.ctxlib.load_meta_all = load_meta_excl
    out = str(OUT / f"ranker_m_b{k}.pkl")
    assert not os.path.exists(out), f"{out} が既にある"
    sys.argv = ["train_v4_ranker.py"] + args_rest + ["--out", out]
    T.main()
    j = json.load(open(out.replace(".pkl", ".json")))
    assert j["n_groups"] == n_all - n_drop, ("群の数が合わない", j["n_groups"], n_all - n_drop)
    j["p147_b"] = dict(fold=k, excl_structs=len(excl), excl_in_meta=len(hit), groups_all=n_all, groups_dropped=n_drop)
    json.dump(j, open(out.replace(".pkl", ".json"), "w"), indent=1)
    print(f"[p147 ranker_b] fold {k} OK groups {j['n_groups']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["folds", "train"])
    ap.add_argument("--fold", type=int)
    a, rest = ap.parse_known_args()
    if a.stage == "folds":
        stage_folds()
    else:
        stage_train(a.fold, [x for x in rest if x != "--no_lock"])
