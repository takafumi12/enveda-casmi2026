"""PROP-045 確認 2: 自提出の submission.csv の全候補を、公式 metric (live 版) で行・候補が 0 点 / 無効になる条件で検査する。

正解との一致の統計は取らない (可視 test は train の抜粋)。数えるのは「無効になりうる候補・行」の数だけ。

検査の 3 層:
  1. 提出全体が reject される条件 (列・空・NaN・id 重複・候補 0・候補 >25) と CSV の読み (カンマ・引用符・空白・BOM・id の欠落)
  2. 候補ごとの性質 (parse 不能・key 不能・InChIKey 空・多成分・電荷・stereo 表記・同位体・ワイルドカード・ラジカル・
     行内の key 重複・v13 key と live key の不一致・canonicalize の時間)
  3. end-to-end: 各行の k 位の候補を正解とした合成 solution を作り、**公式 score() をそのまま**通して行ごとに 1/k が返るかを見る
     (k より前の候補が行を 0 点にする経路があれば、ここで 1/k より小さい値として出る)。key が None の候補は正解にできないので除く

使い方:
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p045_sub_check.py [--e2e-max-rows N]
出力: experiments/evidence/p045/sub_check/{summary.json,per_file.csv,flagged_candidates.csv,e2e.json}
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "experiments/evidence"
OUT = EVID / "p045/sub_check"
LIVE_METRIC = EVID / "p045/metric_live/metric_live.py"  # Kaggle から pull した現行版 (RemoveStereochemistry 入り)
V13_METRIC = ROOT / "reference/metric/metric.py"  # 2026-10-02 vendored (編集禁止、読むだけ)

# 検査対象 (label, path, 種類)。kaggle = Kaggle 上の実行出力 (可視 400 分子)、local = 手元の公開 NB 実走 (外部 panel)
TARGETS = [
    # 攻め系統 (公開 NB の複製)
    ("atk_p026_b420_fullsmoke", "experiments/evidence/p026-fullsmoke/submission.csv", "kaggle"),
    ("atk_p029_b421_fullsmoke", "experiments/evidence/p029-b421-smoke/fullsmoke/submission.csv", "kaggle"),
    ("atk_p031_hus420_fullsmoke", "experiments/evidence/p031-fullsmoke/submission.csv", "kaggle"),
    ("atk_p033_v180_fullsmoke", "experiments/evidence/p033-fullsmoke/submission.csv", "kaggle"),
    ("atk_p033_v180_submit", "experiments/evidence/p033-submit/submission.csv", "kaggle"),
    ("atk_p033_a4b_commit12", "experiments/evidence/p033-a4/commit_b/submission.csv", "kaggle"),
    ("atk_p042_local_mb116", "data/processed/p042/local/mb116/kroot/kaggle/working/p042_variants.parquet:A+p4+q1q2", "local"),
    ("atk_p042_local_e180_400", "data/processed/p042/local/e180_400/kroot/kaggle/working/p042_variants.parquet:A+p4+q1q2", "local"),
    ("atk_p042_local_e180_rest", "data/processed/p042/local/e180_rest1172/kroot/kaggle/working/p042_variants.parquet:A+p4+q1q2", "local"),
    ("atk_p042_src_commit12", "data/processed/p045/kout/p042src/submission.csv", "kaggle"),
    # 規約系統 (自前)
    ("own_p035_s2gl_web", "experiments/evidence/p035-s2/kaggle_s2gl_web/submission.csv", "kaggle"),
    ("own_p035_s2pop", "experiments/evidence/p035-s2/kaggle_s2pop/submission.csv", "kaggle"),
    ("own_p035_c1", "experiments/evidence/p035-s1/kaggle_c1/submission.csv", "kaggle"),
    ("own_p035_c2", "experiments/evidence/p035-s1/kaggle_c2/submission.csv", "kaggle"),
    ("own_p039_c1d", "experiments/evidence/p039-kaggle-c1d/submission.csv", "kaggle"),
    ("own_p020_r1", "experiments/evidence/p020-r1-kaggle-run/submission.csv", "kaggle"),
    ("own_p020_f100", "experiments/evidence/p020-kaggle-run/submission.csv", "kaggle"),
    ("own_p017", "experiments/evidence/p017-kaggle-run/submission.csv", "kaggle"),
    ("own_p016", "experiments/evidence/p016-kaggle-run/submission.csv", "kaggle"),
    ("own_p014", "experiments/evidence/p014-kaggle-run/submission.csv", "kaggle"),
    ("own_p008", "experiments/evidence/p008-own-kaggle-run/submission.csv", "kaggle"),
    ("own_p002_v4", "experiments/evidence/p002-kaggle-run-v4/submission.csv", "kaggle"),
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.install_dependencies()
    return mod


_LIVE = _V13 = None


def _init():
    global _LIVE, _V13
    _LIVE = load_module(LIVE_METRIC, "metric_live")
    _V13 = load_module(V13_METRIC, "metric_v13")


def cand_props(smi: str) -> dict:
    """1 候補の性質。公式の関数 (live / v13) を直接呼ぶ。"""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    d = {"smiles": smi}
    t0 = time.perf_counter()
    d["key_live"] = _LIVE.canonicalize_smiles_to_ik14(smi)
    d["t_live"] = time.perf_counter() - t0
    d["key_v13"] = _V13.canonicalize_smiles_to_ik14(smi)
    d["comp"] = str(_LIVE.heavy_atom_composition(smi))
    mol = Chem.MolFromSmiles(smi)
    d["parse_ok"] = mol is not None
    d["stereo_mark"] = any(c in smi for c in "@/\\")
    d["space_inside"] = any(c.isspace() for c in smi)
    d["csv_char"] = ("," in smi) or ('"' in smi)
    if mol is None:
        d.update(n_frag=None, charged=None, net_charge=None, isotope=None, wildcard=None, radical=None,
                 explicit_h=None, key_neutral=None, n_heavy=None, inchikey_empty=None)
        return d
    d["n_frag"] = len(Chem.GetMolFrags(mol))
    ch = [a.GetFormalCharge() for a in mol.GetAtoms()]
    d["charged"] = any(c != 0 for c in ch)
    d["net_charge"] = int(sum(ch))
    d["isotope"] = any(a.GetIsotope() != 0 for a in mol.GetAtoms())
    d["wildcard"] = any(a.GetAtomicNum() == 0 for a in mol.GetAtoms())
    d["radical"] = any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms())
    d["explicit_h"] = any(a.GetAtomicNum() == 1 for a in mol.GetAtoms())
    d["n_heavy"] = mol.GetNumHeavyAtoms()
    try:
        ik = Chem.MolToInchiKey(mol)
        d["inchikey_empty"] = not ik
    except Exception:
        d["inchikey_empty"] = True
    # 電荷・多成分の候補が「中性・単成分の正解」と一致しうるか: 最大 fragment → 中和した形の live key と比べる
    if d["charged"] or d["n_frag"] > 1:
        try:
            m2 = rdMolStandardize.Uncharger().uncharge(rdMolStandardize.LargestFragmentChooser().choose(mol))
            d["key_neutral"] = _LIVE.canonicalize_smiles_to_ik14(Chem.MolToSmiles(m2))
        except Exception:
            d["key_neutral"] = None
    else:
        d["key_neutral"] = d["key_live"]
    return d


def read_target(path: str) -> tuple[pd.DataFrame, dict]:
    """CSV は Kaggle と同じく pd.read_csv の既定で読む。生バイトの癖も記録する。"""
    raw = {}
    if ":" in path:  # parquet:variant
        p, var = path.split(":", 1)
        v = pd.read_parquet(ROOT / p)
        df = v[v["variant"] == var][["molecule_id", "smiles"]].reset_index(drop=True)
        assert len(df) > 0, f"{path}: variant {var} が 0 行"
        return df, raw
    b = (ROOT / path).read_bytes()
    raw["bom"] = b.startswith(b"\xef\xbb\xbf")
    raw["crlf"] = b"\r\n" in b
    raw["header"] = b.split(b"\n", 1)[0].decode("utf-8", "replace").strip()
    df = pd.read_csv(ROOT / path)
    return df, raw


def split_guesses(s) -> list[str]:
    """公式と同じ分割 (str → ';' で split → strip → 空を捨てる)。"""
    return [c for c in (x.strip() for x in str(s).split(";")) if c]


def reject_checks(df: pd.DataFrame, test_ids: set | None) -> dict:
    r = {}
    r["cols_ok"] = {"molecule_id", "smiles"} <= set(df.columns)
    r["empty"] = len(df) == 0
    r["nan"] = int(df[["molecule_id", "smiles"]].isna().any(axis=1).sum()) if r["cols_ok"] else None
    r["dup_id"] = int(df["molecule_id"].duplicated().sum())
    ids = df["molecule_id"].astype(str)
    r["id_whitespace"] = int((ids != ids.str.strip()).sum())
    n = df["smiles"].map(lambda s: len(split_guesses(s)))
    r["rows_zero_guess"] = int((n == 0).sum())
    r["rows_over25"] = int((n > 25).sum())
    r["n_rows"] = len(df)
    r["guess_count_hist"] = {int(k): int(v) for k, v in n.value_counts().sort_index().items()}
    r["raw_semicolon_empty"] = int(df["smiles"].astype(str).str.contains(r";\s*;|^\s*;|;\s*$", regex=True).sum())
    if test_ids is not None:
        r["missing_ids"] = len(test_ids - set(ids))
        r["unknown_ids"] = len(set(ids) - test_ids)
    return r


def e2e(df: pd.DataFrame, props: dict, max_rows: int | None) -> dict:
    """k 位の候補を正解とする合成 solution で公式 live score() を回し、行ごとの値を期待値 1/k' と突き合わせる。

    k' = k 位と同じ live key を持つ最初の位置 (行内の key 重複があれば k' < k)。行ごとの値は、公式 module 内の
    np を「mean の引数を記録して本物の mean を返す」shim に差し替えて取る (公式のロジックには触れない)。
    """
    live = _LIVE
    sub_rows, sol_rows, expect = [], [], []
    rows = list(zip(df["molecule_id"].astype(str), df["smiles"]))
    if max_rows:
        rows = rows[:max_rows]
    for mid, s in rows:
        g = split_guesses(s)
        keys = [props[x]["key_live"] for x in g]
        for k, (gs, key) in enumerate(zip(g, keys), 1):
            if key is None:
                continue
            first = next(j for j, kk in enumerate(keys, 1) if kk == key)
            uid = f"{mid}#{k}"
            sub_rows.append((uid, s))
            sol_rows.append((uid, gs))
            expect.append(1.0 / first)
    sub = pd.DataFrame(sub_rows, columns=["molecule_id", "smiles"])
    sol = pd.DataFrame(sol_rows, columns=["molecule_id", "smiles"])
    sol["Usage"] = "Public"

    rec = {}

    class _NpShim:
        def __getattr__(self, a):
            return getattr(np, a)

        def mean(self, x, *a, **kw):
            rec["scores"] = list(x)
            return np.mean(x, *a, **kw)

    real_np = live.np
    live.np = _NpShim()
    try:
        t0 = time.perf_counter()
        total = live.score(sol, sub, "molecule_id")
        dt = time.perf_counter() - t0
    finally:
        live.np = real_np
    got = np.array(rec["scores"])
    exp = np.array(expect)
    assert len(got) == len(exp) > 0, "e2e: 合成行が 0 か、記録数が合わない"
    bad = np.flatnonzero(np.abs(got - exp) > 1e-12)
    return {
        "n_synthetic_rows": int(len(exp)),
        "score_mean": float(total),
        "expected_mean": float(exp.mean()),
        "n_mismatch": int(len(bad)),
        "mismatch_examples": [{"uid": sub_rows[i][0], "got": float(got[i]), "expected": float(exp[i])} for i in bad[:10]],
        "n_dup_shadowed": int((exp < 1.0 / np.array([int(u.split('#')[1]) for u, _ in sub_rows]) - 1e-12).sum()),
        "seconds": dt,
    }


def _e2e_job(label, df, props, max_rows):
    return label, e2e(df, props, max_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e-max-rows", type=int, default=None, help="e2e で使う行数の上限 (既定 全行)")
    ap.add_argument("--only", default=None, help="label の部分一致で絞る")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    _init()
    test_ids = set(pd.read_parquet(ROOT / "data/raw/test.parquet", columns=["molecule_id"])["molecule_id"].astype(str))
    assert len(test_ids) == 400, len(test_ids)

    targets = []
    for label, path, kind in TARGETS:
        if args.only and args.only not in label:
            continue
        p = ROOT / path.split(":")[0]
        if not p.exists():
            print(f"[skip] {label}: {path} が無い")
            continue
        df, raw = read_target(path)
        targets.append((label, path, kind, df, raw))
    assert targets, "検査対象が 0 件"

    uniq = sorted({g for *_, df, _ in targets for s in df["smiles"] for g in split_guesses(s)})
    print(f"対象 {len(targets)} 件・候補 SMILES (一意) {len(uniq):,}")
    workers = int(os.environ.get("CASMI_MAX_WORKERS", "4"))
    t0 = time.time()
    with Pool(workers, initializer=_init) as pool:
        plist = pool.map(cand_props, uniq, chunksize=64)
    props = {d["smiles"]: d for d in plist}
    print(f"候補の性質 {time.time() - t0:.0f} s")
    P = pd.DataFrame(plist)
    P.to_parquet(ROOT / "data/processed/p045_cand_props.parquet")

    per_file, flagged, e2e_jobs = [], [], []
    for label, path, kind, df, raw in targets:
        rej = reject_checks(df, test_ids if kind == "kaggle" else None)
        cnt = dict(n_cand=0, unparseable=0, key_none=0, inchikey_empty=0, multi_frag=0, charged=0, net_charged=0,
                   charged_or_frag_key_changes=0, stereo_mark=0, isotope=0, wildcard=0, radical=0,
                   explicit_h=0, space_inside=0, csv_char=0, v13_live_key_differ=0, dup_key_in_row=0,
                   rows_all_invalid=0, rows_with_any_invalid=0, slow_gt1s=0)
        real_rows = 0
        for mid, s in zip(df["molecule_id"].astype(str), df["smiles"]):
            g = split_guesses(s)
            if kind == "kaggle" and len(g) == 1 and g[0] == "CCO":  # commit 実行の未処理行 (公開 NB の仕様) は数えない
                continue
            real_rows += 1
            seen, inval = set(), 0
            for r, x in enumerate(g, 1):
                d = props[x]
                cnt["n_cand"] += 1
                flags = []
                if not d["parse_ok"]:
                    cnt["unparseable"] += 1; flags.append("unparseable")
                if d["key_live"] is None:
                    cnt["key_none"] += 1; inval += 1; flags.append("key_none")
                if d["inchikey_empty"]:
                    cnt["inchikey_empty"] += 1; flags.append("inchikey_empty")
                if d["n_frag"] and d["n_frag"] > 1:
                    cnt["multi_frag"] += 1; flags.append("multi_frag")
                if d["charged"]:
                    cnt["charged"] += 1; flags.append("charged")
                if d["net_charge"]:
                    cnt["net_charged"] += 1; flags.append("net_charged")
                if (d["charged"] or (d["n_frag"] or 1) > 1) and d["key_neutral"] != d["key_live"]:
                    cnt["charged_or_frag_key_changes"] += 1; flags.append("neutral_key_differs")
                for f in ["stereo_mark", "isotope", "wildcard", "radical", "explicit_h", "space_inside", "csv_char"]:
                    if d[f]:
                        cnt[f] += 1; flags.append(f)
                if d["key_live"] != d["key_v13"]:
                    cnt["v13_live_key_differ"] += 1; flags.append("v13_live_differ")
                if d["key_live"] is not None:
                    if d["key_live"] in seen:
                        cnt["dup_key_in_row"] += 1; flags.append("dup_key")
                    seen.add(d["key_live"])
                if d["t_live"] > 1.0:
                    cnt["slow_gt1s"] += 1; flags.append("slow")
                if flags:
                    flagged.append({"label": label, "molecule_id": mid, "rank": r, "smiles": x, "flags": ",".join(flags),
                                    "net_charge": d["net_charge"], "n_frag": d["n_frag"], "t_live": round(d["t_live"], 3)})
            if g and inval == len(g):
                cnt["rows_all_invalid"] += 1
            if inval:
                cnt["rows_with_any_invalid"] += 1
        tl = [props[x]["t_live"] for s in df["smiles"] for x in split_guesses(s)]
        row = {"label": label, "kind": kind, "path": path, "real_rows": real_rows, **cnt,
               "t_live_max": round(max(tl), 3), "t_live_sum_s": round(sum(tl), 1),
               **{f"rej_{k}": (json.dumps(v) if isinstance(v, dict) else v) for k, v in rej.items()},
               **{f"raw_{k}": v for k, v in raw.items()}}
        per_file.append(row)
        print(f"{label}: 行 {real_rows} 候補 {cnt['n_cand']} key_none {cnt['key_none']} 多成分 {cnt['multi_frag']} "
              f"電荷 {cnt['charged']} dup {cnt['dup_key_in_row']} stereo {cnt['stereo_mark']} v13≠live {cnt['v13_live_key_differ']}")
        ed = df[df["smiles"].astype(str) != "CCO"] if kind == "kaggle" else df
        sub_props = {x: props[x] for s in ed["smiles"] for x in split_guesses(s)}
        e2e_jobs.append((label, ed, sub_props, args.e2e_max_rows))

    t0 = time.time()
    with Pool(min(workers, len(e2e_jobs)), initializer=_init) as pool:
        res = pool.starmap(_e2e_job, e2e_jobs)
    e2e_res = dict(res)
    for label, v in e2e_res.items():
        print(f"e2e {label}: 合成 {v['n_synthetic_rows']} 行・不一致 {v['n_mismatch']} ({v['seconds']:.0f} s)")
    print(f"e2e 計 {time.time() - t0:.0f} s")
    pd.DataFrame(per_file).to_csv(OUT / "per_file.csv", index=False)
    pd.DataFrame(flagged).to_csv(OUT / "flagged_candidates.csv", index=False)
    (OUT / "e2e.json").write_text(json.dumps(e2e_res, ensure_ascii=False, indent=1))
    summary = {
        "n_files": len(per_file),
        "n_unique_smiles": len(uniq),
        "live_metric": str(LIVE_METRIC.relative_to(ROOT)),
        "totals": {k: int(sum(r[k] for r in per_file)) for k in
                   ["real_rows", "n_cand", "unparseable", "key_none", "inchikey_empty", "multi_frag", "charged", "net_charged",
                    "charged_or_frag_key_changes", "stereo_mark", "isotope", "wildcard", "radical", "explicit_h",
                    "space_inside", "csv_char", "v13_live_key_differ", "dup_key_in_row", "rows_all_invalid",
                    "rows_with_any_invalid", "slow_gt1s"]},
        "e2e_mismatch_total": int(sum(v["n_mismatch"] for v in e2e_res.values())),
        "e2e_synthetic_rows_total": int(sum(v["n_synthetic_rows"] for v in e2e_res.values())),
        "t_live_max_overall": float(P["t_live"].max()),
        "t_live_p99": float(P["t_live"].quantile(0.99)),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
