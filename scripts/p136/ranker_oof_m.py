"""PROP-136 段 1 (§2.1): R_m の ranker の塊の OOF。C の学習の問い (H) の守りの量に R_m の ranker の 1 位を付けるとき、
H の問いと同じ塊の模擬の問いで学んだ ranker を当てないために、C の割り (p117_score.h_queries の兄弟の塊 cid、
f = crc32(cid) % 5 = p123_fit.h_table と同じ割り、新しく作らない) の割りごとに ranker を学び直す。

割り k の ranker の学習の問い = R_m の模擬の問い (tab_m/sim_m の 5,350 構造) のうち、H の割り k の分子の正解の構造に
  (1) metric key が同じ (2) roles の塊 (cluster) が同じ (3) ECFP4 (r2・2048) の Tc ≥ 0.85 (roles.TC_SIB、p110_panel.clusters の線)
のどれにも当たらない構造の問い (塊の近傍を学習から外す。1 つの模擬の構造が複数の割りに当たるときは、その全部の割りで外す)。
H の正解の構造は p096/panels/h/truth.parquet (key が 2 つの分子は 2 行とも)。学習の器・引数は s1_sim_chain.sh の Step 4 と同じ
(train_v4_ranker.main をそのまま呼び、ctxlib.load_meta_all だけ外す sid を落とす包みに束縛し直す。Ahmed のコードは変えない)。

段:
  --stage folds  (.venv、rdkit 2026.3.3): 割りの表 → data/processed/p136/ranker/oof_m/folds.json・excl_<k>.txt、
                 evidence experiments/evidence/p136-s1/ranker_oof_m_folds.json
  --stage train --fold k (.venv_p136、cwd = tab_m の根、FE_SIM・FE_CTX・FE_FEATS は chain が渡す):
                 → data/processed/p136/ranker/oof_m/ranker_m_f<k>.{pkl,json}。入口で群の数 = 全体 − 外す群 を assert
  chain: scripts/p136/ranker_oof_m.sh
"""
import argparse
import json
import os
import sys
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.path.realpath(REPO / "data"))
P = DATA / "processed" / "p136"
OUT = P / "ranker" / "oof_m"
EV = REPO / "experiments" / "evidence" / "p136-s1"
K = 5


def stage_folds():
    sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "src"))
    import numpy as np
    import pandas as pd
    from rdkit import DataStructs
    from casmi import metric, roles
    import p117_score as S
    assert metric.rdkit_version_ok()
    OUT.mkdir(parents=True, exist_ok=True)
    Q, rep = S.h_queries()
    Q["molecule_id"] = Q.molecule_id.astype(str)
    Q["f"] = Q.cid.map(lambda c: zlib.crc32(str(c).encode()) % K)
    assert Q.groupby("molecule_id").f.nunique().max() == 1, "同じ分子が別の割り"
    fmol = Q.groupby("molecule_id").f.first()
    tr = pd.read_parquet(DATA / "processed/p096/panels/h/truth.parquet")
    tr["molecule_id"] = tr.molecule_id.astype(str)
    tr = tr[tr.molecule_id.isin(fmol.index)].copy()
    assert set(tr.molecule_id) == set(fmol.index), "H の問いの分子が正解の表に居ない"
    tr["f"] = tr.molecule_id.map(fmol)
    st = roles._all_structs()
    cl_of = dict(zip(st.key, st.cluster))
    sq = pd.read_parquet(P / "tab_m/sim_m/queries.parquet")
    sq["sid"] = sq.sid.astype(int)
    assert sq.sid.is_unique and len(sq) == 5350
    smi_s = dict(zip(st.key, st.smiles_orig))
    miss = set(sq.key) - set(smi_s)
    assert not miss, ("模擬の構造の SMILES が台帳に無い", len(miss))
    fps_s = roles._fps([smi_s[k] for k in sq.key])
    fps_h = roles._fps(tr.smiles.astype(str).tolist())
    hf = tr.f.values
    excl, why = {}, {}
    for k in range(K):
        hk = tr[tr.f == k]
        keys_k = set(hk.key)
        cls_k = set(c for c in (cl_of.get(x) for x in hk.key) if isinstance(c, str))
        ref = [fps_h[i] for i in np.flatnonzero(hf == k)]
        e_key = sq.key.isin(keys_k).values
        e_cl = sq.cluster.isin(cls_k).values
        e_tc = np.array([max(DataStructs.BulkTanimotoSimilarity(f, ref), default=0.0) >= roles.TC_SIB for f in fps_s])
        e = e_key | e_cl | e_tc
        excl[k] = sorted(sq.sid[e].tolist())
        why[k] = dict(h_mols=int(hk.molecule_id.nunique()), h_keys=len(keys_k), h_clusters=len(cls_k),
                      excl=int(e.sum()), by_key=int(e_key.sum()), by_cluster=int(e_cl.sum()), by_tc=int(e_tc.sum()),
                      only_tc=int((e_tc & ~e_key & ~e_cl).sum()))
        (OUT / f"excl_{k}.txt").write_text("\n".join(map(str, excl[k])) + "\n")
    nf = pd.Series(0, index=sq.sid.values)
    for k in range(K):
        nf.loc[excl[k]] += 1
    res = dict(rule="C の割り f = crc32(cid) % 5 (p117_score.h_queries の兄弟の塊、p123_fit.h_table と同じ)。割り k の ranker は "
                    "H の割り k の正解の構造と key・roles の塊・ECFP4 Tc ≥ 0.85 のどれかで当たる模擬の構造の問いを全部外して学ぶ",
               h_queries=dict(n_rows=int(len(Q)), n_mols=int(Q.molecule_id.nunique()), n_truth_rows=int(len(tr)),
                              mols_by_fold={int(a): int(b) for a, b in fmol.value_counts().sort_index().items()}),
               sim_structs=int(len(sq)), folds=why,
               n_folds_hit={int(a): int(b) for a, b in nf.value_counts().sort_index().items()},
               excl_sha={k: __import__("hashlib").sha256("\n".join(map(str, excl[k])).encode()).hexdigest()[:16] for k in range(K)})
    json.dump(res, open(OUT / "folds.json", "w"), indent=1, ensure_ascii=False)
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / "ranker_oof_m_folds.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def stage_train(k: int, args_rest):
    sys.path.insert(0, os.path.join(os.getcwd(), "work/analysis/fe_v4"))
    import ctxlib
    import train_v4_ranker as T
    excl = set(int(x) for x in (OUT / f"excl_{k}.txt").read_text().split())
    orig = ctxlib.load_meta_all
    m0 = orig()
    n_all = int(((m0.has_truth > 0)).sum())
    n_drop = int(((m0.has_truth > 0) & m0.sid.astype(int).isin(excl)).sum())
    assert n_drop > 0, "外す群が 0 (割りの配線を疑う)"
    hit = set(m0.sid.astype(int)) & excl
    print(f"[p136 oof] fold {k}: 外す構造 {len(excl)} (meta に居る {len(hit)})、正解を含む群 {n_all} → {n_all - n_drop}", flush=True)

    def load_meta_excl():
        m = orig()
        return m[~m.sid.astype(int).isin(excl)].reset_index(drop=True)

    ctxlib.load_meta_all = load_meta_excl
    T.ctxlib.load_meta_all = load_meta_excl
    out = str(OUT / f"ranker_m_f{k}.pkl")
    sys.argv = ["train_v4_ranker.py"] + args_rest + ["--out", out]
    T.main()
    j = json.load(open(out.replace(".pkl", ".json")))
    assert j["n_groups"] == n_all - n_drop, ("群の数が合わない", j["n_groups"], n_all - n_drop)
    j["p136_oof"] = dict(fold=k, excl_structs=len(excl), excl_in_meta=len(hit), groups_all=n_all, groups_dropped=n_drop)
    json.dump(j, open(out.replace(".pkl", ".json"), "w"), indent=1)
    print(f"[p136 oof] fold {k} OK groups {j['n_groups']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["folds", "train"])
    ap.add_argument("--fold", type=int)
    a, rest = ap.parse_known_args()
    if a.stage == "folds":
        stage_folds()
    else:
        stage_train(a.fold, [x for x in rest if x != "--no_lock"])
