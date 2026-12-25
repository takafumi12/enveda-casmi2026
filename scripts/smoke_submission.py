#!/usr/bin/env python3
"""提出 Notebook のローカル smoke (PROP-001 #6 / G4 の手前)。

Notebook **そのもの** (コードセルを順に連結) を、Kaggle と同じ入力配置の一時ディレクトリで実行する:
  <tmp>/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/{train,test}.parquet, sample_submission.csv
  <tmp>/input/datasets/metric/rdkit-2026-3-3-wheel/*.whl
  → KAGGLE_INPUT_ROOT=<tmp>/input  KAGGLE_WORKING_DIR=<tmp>/working

mode:
  visible : 可視 test.parquet で走らせ、公式 metric の形式検査を通す (正解が無いのでスコアは読まない)
  panel   : --split (既定 split_v2) の J-np panel を test 形式に変換して走らせ、公式 score とハーネス mrr25 の一致を見る
            (ダミー予測は J 構造を含む全 train を DB にするので**スコアに意味は無い** — 配線の確認のみ)
--fresh-venv : rdkit 無しの新しい venv で走らせ、NB 内の wheel offline install 経路を通す
--inject-fallback : test を壊して fallback 計数が発火するかを見る (先頭 5 spectrum の adduct を未知に、
                    先頭分子の precursor_mz を全 spectrum で +3000 Da = 候補 DB の質量範囲外)。期待: unknown_adduct_spectra=5、molecules_widened≥1

使い方: .venv/bin/python scripts/smoke_submission.py --mode visible --fresh-venv --out experiments/evidence/<id>/
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
COMP = "enveda-CASMI26-molecule-id-mass-spectra"
TEST_COLS = ["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity",
             "adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_orig",
             "collision_energy_ev", "collision_energy_orig_units"]


def nb_to_script(nb_path: Path) -> str:
    nb = json.loads(nb_path.read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert cells, "code cell 0"
    return "\n\n# ---- cell ----\n".join(cells)


def panel_test(solution_out: Path, split: str) -> pd.DataFrame:
    import polars as pl
    sp = ROOT / "data/processed/splits" / split
    pan = pl.read_parquet(sp / "panels.parquet").filter(pl.col("panel") == "J-np")
    ps = pl.read_parquet(sp / "panel_spectra.parquet").join(pan.select("molecule_id"), on="molecule_id")
    tr = pl.read_parquet(ROOT / "data/raw/train.parquet", columns=[c for c in TEST_COLS if c not in
                                                                    ("molecule_id", "spectrum_id")]).with_row_index("row")
    t = ps.join(tr, on="row").with_columns(pl.format("s_{}", pl.col("row")).alias("spectrum_id")).select(TEST_COLS)
    pan.select("molecule_id", pl.col("truth_smiles").alias("smiles")).to_pandas().assign(Usage="Public") \
        .to_csv(solution_out, index=False)
    return t.to_pandas()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default=str(ROOT / "notebooks/submit_template.ipynb"))
    ap.add_argument("--mode", choices=["visible", "panel"], default="visible")
    ap.add_argument("--fresh-venv", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--split", default="split_v2")
    ap.add_argument("--inject-fallback", action="store_true")
    ap.add_argument("--assets", default=None, help="NB が添付する自前 Dataset の dir (input/datasets/<user>/<slug> に置く)")
    ap.add_argument("--extra-assets", action="append", default=[],
                    help="追加で添付する自前 Dataset の dir (繰り返し可。PROP-016 の PubChem 索引など)。symlink で置く")
    ap.add_argument("--python", default=None, help="NB を走らせる python (既定 .venv。torch が要る NB は .venv_gpu)")
    ap.add_argument("--tamper-assets", choices=["manifest", "a_infer"], default=None,
                    help="資産の故障注入。NB が資産照合で停止すれば pass (stderr に「資産 Dataset」)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="casmi_smoke_", dir=os.environ.get("TMPDIR")))
    comp = tmp / "input/competitions" / COMP
    whl = tmp / "input/datasets/metric/rdkit-2026-3-3-wheel"
    comp.mkdir(parents=True)
    whl.mkdir(parents=True)
    (tmp / "working").mkdir()
    os.symlink(ROOT / "data/raw/train.parquet", comp / "train.parquet")
    shutil.copy(ROOT / "data/raw/sample_submission.csv", comp / "sample_submission.csv")
    for w in (ROOT / "data/external/rdkit-2026-3-3-wheel").glob("*.whl"):
        os.symlink(w, whl / w.name)
    if a.assets:
        ad = Path(a.assets).resolve()
        dst = tmp / "input/datasets/kanekotakafumi" / ad.name
        dst.parent.mkdir(parents=True)
        if a.tamper_assets:
            # 資産の故障注入 (PROP-002 F6): 写しを作って壊す。NB は a_infer の import 前に停止するはず
            shutil.copytree(ad, dst, symlinks=False)
            if a.tamper_assets == "manifest":  # manifest だけ改変
                with open(dst / "manifest.json", "a") as f:
                    f.write(" ")
            else:  # 旧版 Dataset の模擬: a_infer を差し替え、manifest もそれに合わせて作り直す (自己整合な旧版)
                import hashlib
                p = dst / "casmi" / "a_infer.py"
                p.write_text(p.read_text() + "\n# 旧版の模擬\n")
                man = json.loads((dst / "manifest.json").read_text())
                man["sha256"]["casmi/a_infer.py"] = hashlib.sha256(p.read_bytes()).hexdigest()
                (dst / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
        else:
            os.symlink(ad, dst)
    for ea in a.extra_assets:
        ed = Path(ea).resolve()
        edst = tmp / "input/datasets/kanekotakafumi" / ed.name
        edst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(ed, edst)
    sol_path = tmp / "solution.csv"
    if a.mode == "visible":
        shutil.copy(ROOT / "data/raw/test.parquet", comp / "test.parquet")
    else:
        panel_test(sol_path, a.split).to_parquet(comp / "test.parquet", index=False)

    if a.inject_fallback:
        t = pd.read_parquet(comp / "test.parquet")
        t.loc[t.index[:5], "adduct"] = "[M+Foo]+"
        m0 = t["molecule_id"].iloc[0]
        # 質量の近い候補が無い領域へ動かす (+0.2 Da は 71 万構造の pool では 10 ppm 窓に別構造が入り、拡大が発火しない — PROP-002 R-2 で実測)
        t.loc[t["molecule_id"] == m0, "precursor_mz"] += 3000.0
        t.to_parquet(comp / "test.parquet", index=False)
    py = os.path.abspath(a.python) if a.python else str(ROOT / ".venv/bin/python")
    if a.fresh_venv:
        venv = tmp / "venv"
        subprocess.run(["uv", "venv", "-q", "--python", "3.12", str(venv)], check=True)
        subprocess.run(["uv", "pip", "install", "-q", "--python", str(venv / "bin/python"),
                        "numpy", "pandas", "pyarrow", "pip", "pillow"], check=True)
        py = str(venv / "bin/python")
        chk = subprocess.run([py, "-c", "import rdkit"], capture_output=True)
        assert chk.returncode != 0, "fresh venv に rdkit が既にある (install 経路を通らない)"
    script = tmp / "nb.py"
    script.write_text(nb_to_script(Path(a.nb)))
    env = {**os.environ, "KAGGLE_INPUT_ROOT": str(tmp / "input"), "KAGGLE_WORKING_DIR": str(tmp / "working"),
           "PIP_NO_INDEX": "1", "OMP_NUM_THREADS": "4"}
    t0 = time.time()
    res = subprocess.run([py, str(script)], env=env, capture_output=True, text=True, cwd=tmp / "working")
    dt = time.time() - t0
    tag = (f"smoke_{a.mode}{'_fresh' if a.fresh_venv else ''}{'_injectfb' if a.inject_fallback else ''}"
           f"{'_tamper-' + a.tamper_assets if a.tamper_assets else ''}")
    (out / f"{tag}.log").write_text(res.stdout + "\n--- stderr ---\n" + res.stderr)
    print(res.stdout[-3000:])
    import resource
    rep = {"mode": a.mode, "fresh_venv": a.fresh_venv, "returncode": res.returncode, "sec": round(dt, 1),
           "child_maxrss_gb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6, 2),
           "mem_limit_gb": os.environ.get("CASMI_MEM_GB")}
    if a.tamper_assets:
        stopped = res.returncode != 0 and "資産 Dataset" in res.stderr
        rep.update(tamper=a.tamper_assets, stopped_by_asset_check=stopped,
                   stderr_tail=res.stderr.strip().splitlines()[-1][:300] if res.stderr.strip() else "")
        rep["pass"] = stopped
    elif res.returncode != 0:
        print(res.stderr[-3000:])
        rep["pass"] = False
    else:
        sub = pd.read_csv(tmp / "working/submission.csv")
        shutil.copy(tmp / "working/submission.csv", out / f"{tag}_submission.csv")  # identity 比較用 (PROP-014)
        test = pd.read_parquet(comp / "test.parquet")
        spec = importlib.util.spec_from_file_location("official_metric", ROOT / "reference/metric/metric.py")
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        from casmi.metric import validate_submission
        from casmi.scoring import molecule_ranks, summarize
        errs = validate_submission(sub, test["molecule_id"].unique())
        rep.update(n_rows=len(sub), n_test_mol=int(test["molecule_id"].nunique()), validate_errors=errs[:5],
                   n_guess_min=int(sub["smiles"].str.count(";").min() + 1),
                   n_guess_median=float(sub["smiles"].str.count(";").median() + 1),
                   loaded_lines=[l for l in res.stdout.splitlines() if l.startswith("LOADED") or "候補数" in l])
        if a.mode == "panel":
            sol = pd.read_csv(sol_path)
        else:  # 正解が無いので形式検査用の仮 solution (スコアは読まない)
            sol = pd.DataFrame({"molecule_id": test["molecule_id"].unique(), "smiles": "CCO", "Usage": "Public"})
        off = official.score(sol.copy(), sub.copy(), "molecule_id")
        ours = summarize(molecule_ranks(sub, sol), ci=False)["mrr25"]
        rep.update(official_score=off, harness_mrr25=ours, score_meaningful=False)
        stats_path = tmp / "working/run_stats.json"
        rep["run_stats"] = json.loads(stats_path.read_text()) if stats_path.exists() else None
        assert rep["run_stats"] is not None, "NB が run_stats.json を書いていない"
        rep["pass"] = (not errs) and off == ours and len(sub) == rep["n_test_mol"]
        if a.inject_fallback:
            fb = rep["run_stats"]["fallback"]
            widened = fb.get("molecules_widened")
            if widened is None:  # A の NB: 分子ごとの窓の段 (10 ppm 以外 = 広げた)
                widened = sum(v for k, v in fb.get("molecules_by_window", {}).items() if k != "10.0")
            rep["inject_fallback_detected"] = fb["unknown_adduct_spectra"] == 5 and widened >= 1
            rep["pass"] = rep["pass"] and rep["inject_fallback_detected"]
    (out / f"{tag}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(0 if rep["pass"] else 1)


if __name__ == "__main__":
    main()
