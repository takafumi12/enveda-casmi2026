"""PROP-093: MS2DS の重み (Zenodo 17826815) を正本 ms2deepscore 2.9.0 (.venv_ms2ds) で読み、plain な state_dict と、一致の照合用の
参照値 (C2) を書き出す。**.venv_ms2ds (rdkit 2026.3.5) は MS2DS の推論の照合だけに使う** — metric key などはここで計算しない。

- 重み: load_model(allow_legacy=True)・load_embedding_evaluator(allow_legacy=True) → encoder と evaluator の state_dict を
  torch.save (tensor の dict だけ、weights_only で読める) → data/processed/p093/ms2ds/{encoder.pt, evaluator.pt, settings.json, evaluator_settings.json}
- 照合用: train から 2,000 本 (np-examples 500・enveda-180 500・他 1,000、seed 93) を engine 2 と同じ前処理 (precursor + 2 以下、最大で正規化)
  にして、正本の get_embedding_array と evaluator の RMSE (MS2DeepScoreEvaluated.get_embedding_evaluations と同じ式) を保存
  → data/processed/p093/ms2ds/parity.npz
usage: (1) scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p093_ms2ds_export.py --prep   (照合の 2,000 本を選ぶ。.venv_ms2ds に pyarrow が無いため)
       (2) scripts/run_limited.sh --cores 8 .venv_ms2ds/bin/python scripts/p093_ms2ds_export.py
"""
from __future__ import annotations

import json
import os

import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.realpath(os.path.join(ROOT, "data"))
SRC = os.path.join(DATA, "external/ms2deepscore/zenodo17826815")
OUT = os.path.join(DATA, "processed/p093/ms2ds")


def main() -> None:
    import torch
    import ms2deepscore
    from matchms import Spectrum
    from ms2deepscore.models import load_embedding_evaluator, load_model
    assert ms2deepscore.__version__ == "2.9.0", ms2deepscore.__version__
    os.makedirs(OUT, exist_ok=True)
    model = load_model(os.path.join(SRC, "ms2deepscore_model.pt"), allow_legacy=True)
    ev = load_embedding_evaluator(os.path.join(SRC, "embedding_evaluator.pt"), allow_legacy=True)
    model.eval(); ev.eval()
    s = model.model_settings
    st = json.load(open(os.path.join(SRC, "settings.json")))
    assert (s.min_mz, s.max_mz, s.mz_bin_width, s.intensity_scaling, list(s.base_dims), s.embedding_dim, s.train_binning_layer) == \
        (st["min_mz"], st["max_mz"], st["mz_bin_width"], st["intensity_scaling"], st["base_dims"], st["embedding_dim"], st["train_binning_layer"])
    enc_sd = {k: v.detach().cpu().contiguous() for k, v in model.encoder.state_dict().items()}
    ev_sd = {k: v.detach().cpu().contiguous() for k, v in ev.state_dict().items()}
    torch.save(enc_sd, os.path.join(OUT, "encoder.pt"))
    torch.save(ev_sd, os.path.join(OUT, "evaluator.pt"))
    json.dump(st, open(os.path.join(OUT, "settings.json"), "w"), indent=1)
    es = json.load(open(os.path.join(SRC, "embedding_model_settings.json")))
    json.dump(es, open(os.path.join(OUT, "evaluator_settings.json"), "w"), indent=1)
    print("encoder", {k: tuple(v.shape) for k, v in enc_sd.items()}, flush=True)
    print("evaluator", len(ev_sd), "tensors", flush=True)
    # 照合用の 2,000 本 (--prep で選んだもの)
    z = np.load(os.path.join(OUT, "parity_in.npz"), allow_pickle=True)
    pick, mzs, its, precs, pols = list(z["rows"]), list(z["mz"]), list(z["it"]), list(z["prec"]), list(z["pol"])
    spectra = [Spectrum(mz=np.asarray(a, float), intensities=np.asarray(b, float),
                        metadata={"ionmode": "positive" if p > 0 else "negative", "precursor_mz": float(pr)})
               for a, b, pr, p in zip(mzs, its, precs, pols)]
    from ms2deepscore.models.SiameseSpectralModel import compute_embedding_array
    emb = compute_embedding_array(model, spectra, progress_bar=False)
    with torch.no_grad():
        mse = ev(torch.tensor(emb, dtype=torch.float32).reshape(-1, 1, emb.shape[1])).numpy()
    mse[mse < 0] = 0
    rmse = (mse ** 0.5).ravel()
    np.savez(os.path.join(OUT, "parity.npz"), rows=np.array(pick), mz=np.array(mzs, dtype=object), it=np.array(its, dtype=object),
             prec=np.array(precs), pol=np.array(pols), emb=emb.astype(np.float32), rmse=rmse.astype(np.float32))
    print("parity", emb.shape, "rmse q", np.quantile(rmse, [0.1, 0.5, 0.9]).round(4).tolist(), flush=True)


def prep() -> None:
    import pyarrow.parquet as pq
    os.makedirs(OUT, exist_ok=True)
    t = pq.read_table(os.path.join(DATA, "raw/train.parquet"),
                      columns=["ingest_lib", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "ionization_mode"]).to_pandas()
    rng = np.random.default_rng(93)
    pick = []
    for lib, n in (("enveda-np-examples", 500), ("enveda-180", 500)):
        idx = np.flatnonzero(t.ingest_lib.to_numpy() == lib)
        pick += list(rng.choice(idx, size=n, replace=False))
    other = np.flatnonzero(~t.ingest_lib.isin(["enveda-np-examples", "enveda-180"]).to_numpy())
    pick += list(rng.choice(other, size=1000, replace=False))
    mzs, its, precs, pols = [], [], [], []
    for r in pick:
        row = t.iloc[r]
        a_ = np.asarray(row.ms2_mzs, np.float32); b_ = np.asarray(row.ms2_normalized_intensities, np.float32)
        k_ = a_ <= float(row.precursor_mz) + 2.0
        a_, b_ = a_[k_], b_[k_]
        b_ = b_ / b_.max() if len(b_) and b_.max() > 0 else b_
        o = np.argsort(a_, kind="mergesort")
        mzs.append(a_[o]); its.append(b_[o]); precs.append(float(row.precursor_mz))
        pols.append(1.0 if str(row.ionization_mode) == "positive" else -1.0)
    np.savez(os.path.join(OUT, "parity_in.npz"), rows=np.array(pick), mz=np.array(mzs, dtype=object), it=np.array(its, dtype=object),
             prec=np.array(precs), pol=np.array(pols))
    print("parity_in", len(pick), flush=True)


if __name__ == "__main__":
    prep() if "--prep" in sys.argv else main()
