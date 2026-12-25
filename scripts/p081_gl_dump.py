"""PROP-081 学習データの公式 GLACIER の予測スペクトルを保存する。**.venv_fwd 専用** (GPU)。

scripts/p075_gl_dump.py と同じ作り: 攻めの gl_runner (無改変、公式 glacier.pt) を同じ引数で同じ process の中で呼び、
Predictor.cache (点付けに使った予測、(smiles, adduct, instr, CE bucket) ごと) を書き出す。p067 の参照の点は無いので、
保存物から score_molecule で組み直した点が runner の gl_out と一致することだけを assert する。
入力: data/processed/p081/items/<name>.json (scripts/p081_build.py)
出力: data/processed/p081/pred/<name>/{gl_out.json, pred_index.parquet, pred_peaks.npz, done.json}
実行: CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p081_gl_dump.py --names main_0,sens_0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AS = ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets"
ICE_PKG, GL_PKG = AS / "casmi26-iceberg", AS / "casmi26-glacier"
SITE = ROOT / "data/processed/p059/local/e180_400/kroot/kaggle/working/ice_site"
INP = ROOT / "data/processed/p081/items"
OUT = ROOT / "data/processed/p081/pred"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", required=True)
    a = ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "", "0"), "GPU 0 を避けて CUDA_VISIBLE_DEVICES を明示する"
    assert (SITE / ".ice_site_ok").exists(), f"site が無い: {SITE}"
    sys.path.insert(0, str(GL_PKG))
    import gl_runner as R
    import numpy as np
    import pandas as pd

    caught = []
    orig_init = R.Predictor.__init__

    def init(self, *x, **k):
        orig_init(self, *x, **k)
        caught.append(self)
    R.Predictor.__init__ = init

    for s in a.names.split(","):
        wd = OUT / s
        wd.mkdir(parents=True, exist_ok=True)
        fin, fout = INP / f"{s}.json", wd / "gl_out.json"
        for f in (fout, Path(str(fout) + ".meta.json"), wd / "done.json"):
            if f.exists():
                f.unlink()
        items = json.load(open(fin))
        caught.clear()
        t0 = time.time()
        argv = [str(GL_PKG), str(fin), str(fout), "--device", "cuda", "--budget", str(float(1e6)), "--site", str(SITE),
                "--wheels", str(ICE_PKG / "wheels")]
        rc = R.main(argv)
        assert rc == 0, f"runner rc={rc}"
        meta = json.load(open(str(fout) + ".meta.json"))
        assert meta["status"] == "ok", meta.get("errors")
        assert len(caught) == 1, f"Predictor が {len(caught)} 個"
        pred = caught[0]
        new = json.load(open(fout))
        n_c = sum(len(d) for d in new.values())
        n_sc = sum(v is not None for d in new.values() for v in d.values())
        assert n_sc > 0.9 * n_c, f"{s}: 点の付いた候補が少ない {n_sc}/{n_c}"
        keys = sorted(pred.cache, key=lambda k: (k[0], k[1], k[2], float(k[3])))
        offs, ns, mzs, its = [], [], [], []
        o = 0
        for k in keys:
            v = pred.cache[k]
            n = 0 if v is None else len(v[0])
            offs.append(o); ns.append(n); o += n
            if n:
                mzs.append(v[0].astype(np.float32)); its.append(v[1].astype(np.float32))
                assert np.array_equal(v[0].astype(np.float32).astype(np.float64), v[0]), "float32 で表せない m/z"
                assert np.array_equal(v[1].astype(np.float32).astype(np.float64), v[1]), "float32 で表せない強度"
        idx = pd.DataFrame({"smiles": [k[0] for k in keys], "adduct": [k[1] for k in keys], "instr": [k[2] for k in keys],
                            "ce": [float(k[3]) for k in keys], "off": offs, "n": ns})
        idx.to_parquet(wd / "pred_index.parquet", index=False)
        np.savez(wd / "pred_peaks.npz", mz=np.concatenate(mzs), it=np.concatenate(its))
        # 保存物から点を組み直す (読み戻しの配線の確認)
        zz = np.load(wd / "pred_peaks.npz")
        zmz, zit = zz["mz"], zz["it"]                               # 1 回だけ読む
        cache = {}
        for r in idx.itertuples():
            cache[(r.smiles, r.adduct, r.instr, r.ce)] = None if r.n == 0 else (
                zmz[r.off:r.off + r.n].astype(np.float64), zit[r.off:r.off + r.n].astype(np.float64))
        mx2, n_re = 0.0, 0
        for mol in items:
            plan = R.molecule_plan(mol)
            if not plan:
                continue
            cands = [c for c in dict.fromkeys(mol["cands"]) if new[mol["mid"]].get(c) is not None]
            sc = R.score_molecule(plan, cands, cache)
            for c in cands:
                assert sc[c] is not None, f"組み直しで点が消えた {mol['mid']}"
                mx2 = max(mx2, abs(sc[c] - new[mol["mid"]][c])); n_re += 1
        assert mx2 <= 1e-9, f"{s}: 保存物から組み直した点が {mx2} ずれる"
        rep = {"name": s, "mol": len(items), "cands": n_c, "scored": n_sc, "n_pred_keys": len(keys),
               "n_pred_empty": int((idx.n == 0).sum()), "peaks": int(o), "rebuilt_cands": n_re, "max_abs_rebuilt": mx2,
               "sec": round(time.time() - t0, 1),
               "runner_meta": {k: meta.get(k) for k in ("n_mols_covered", "n_scored", "pred_per_s", "rdkit", "torch")}}
        (wd / "done.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
        print(s, rep, flush=True)


if __name__ == "__main__":
    main()
