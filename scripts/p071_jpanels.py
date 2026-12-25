"""PROP-071 設計レビュー B2 (b): J-np・J-c1 を engine 2 の入力の形 (コンペの test.parquet と同じ列) にする。
spectrum は split_v2 の panel_spectra の train 行。library (train.parquet) にはその spectrum 自身も残る (自分を引く) ので、
点の大きさは test を代表しない — 見るのは正解が engine 2 の list に残るか (pool の窓から消えないか) と順位の paired の差だけ。
出力: data/processed/p071/panels/{jnp,jc1}/ (test.parquet・sample_submission.csv・truth.parquet・train.parquet へのリンク)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p071_jpanels.py
"""
import os
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import metric_key  # noqa: E402

P = ROOT / "data/processed"
COLS = ["ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct", "ionization_mode", "instrument_type",
        "precursor_mz", "collision_energy_orig", "collision_energy_ev", "collision_energy_orig_units"]
PANELS = {"jnp": "J-np", "jc1": "J-c1"}


def main():
    pn = pd.read_parquet(P / "splits/split_v2/panels.parquet", columns=["molecule_id", "panel", "truth_smiles"])
    ps = pd.read_parquet(P / "splits/split_v2/panel_spectra.parquet").merge(pn, on="molecule_id")
    ps = ps[ps.panel.isin(PANELS.values())].sort_values("row")
    rows = ps.row.to_numpy()
    tb = pq.read_table(ROOT / "data/raw/train.parquet", columns=COLS)
    sub = tb.take(rows).to_pandas()
    sub.insert(0, "molecule_id", ps.molecule_id.values)
    sub.insert(1, "spectrum_id", [f"r{r}" for r in rows])
    assert len(sub) == len(ps) > 0
    for name, pan in PANELS.items():
        d = P / "p071/panels" / name
        d.mkdir(parents=True, exist_ok=True)
        m = ps.panel.values == pan
        te = sub[m].reset_index(drop=True)
        te.to_parquet(d / "test.parquet", index=False)
        mids = list(dict.fromkeys(te.molecule_id))
        pd.DataFrame({"molecule_id": mids, "smiles": "CCO"}).to_csv(d / "sample_submission.csv", index=False)
        t = pn[pn.panel == pan][["molecule_id", "truth_smiles"]].rename(columns={"truth_smiles": "smiles"})
        t["key"] = [metric_key(s) for s in t.smiles]
        assert t.key.notna().all() and set(t.molecule_id) == set(mids)
        t.to_parquet(d / "truth.parquet", index=False)
        link = d / "train.parquet"
        if not link.exists():
            os.symlink(ROOT / "data/raw/train.parquet", link)
        print(name, len(mids), "mol", len(te), "spectra", flush=True)


if __name__ == "__main__":
    main()
