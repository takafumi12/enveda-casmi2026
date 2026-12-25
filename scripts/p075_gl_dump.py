"""PROP-075 予測スペクトルの保存。**.venv_fwd 専用** (GPU)。

p067_eval_gl.py --stage score --tag O と同じ入力 (data/processed/p067/eval/items_<set>.json)・同じ runner (攻めの gl_runner、
公式 glacier.pt)・同じ引数 (gl_fuse.run_gl が組む CLI と同じ) で gl_runner.main を**この process の中で**呼び、
Predictor の cache (= 点を付けるのに使った予測スペクトル、(smiles, adduct, instr, CE) ごと) を書き出す。
gl_runner は無改変 (Predictor.__init__ を包んで instance を拾うだけ)。

出力: data/processed/p075/pred/<set>/{gl_out.json, pred_index.parquet, pred_peaks.npz, plan.parquet}
      pred_index = smiles・adduct・instr・ce・off・n (n = 0 は予測なし)、pred_peaks = mz・it (float32、post 後 = max 1)
      plan = mid・spectrum の順 j・adduct・instr・ceb (runner の molecule_plan と同じ)
検査: 点が data/processed/p067/gl/O/<set>/gl_out.json と一致 (全候補、|差| ≤ 1e-6、None の位置も同じ) を assert。
      さらに保存した予測から score_molecule を組み直した点も一致することを assert (保存物の配線の確認)。
実行: CUDA_VISIBLE_DEVICES=<空き> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p075_gl_dump.py --sets J,JNa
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
EVD = ROOT / "data/processed/p067/eval"
REF = ROOT / "data/processed/p067/gl/O"
OUT = ROOT / "data/processed/p075/pred"
EV = ROOT / "experiments/evidence/p075-diag"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="J,JNa")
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

    rep = {}
    for s in a.sets.split(","):
        wd = OUT / s
        wd.mkdir(parents=True, exist_ok=True)
        fin, fout = wd / "gl_in.json", wd / "gl_out.json"
        items = json.load(open(EVD / f"items_{s}.json"))
        with open(fin, "w") as f:                                   # = gl_fuse.run_gl の書き出し
            json.dump(items, f)
        for f in (fout, Path(str(fout) + ".meta.json")):
            if f.exists():
                f.unlink()
        caught.clear()
        t0 = time.time()
        argv = [str(GL_PKG), str(fin), str(fout), "--device", "cuda", "--budget", str(float(1e6)), "--site", str(SITE),
                "--wheels", str(ICE_PKG / "wheels")]                # = run_gl の cmd (extra_args なし = 公式 ckpt)
        rc = R.main(argv)
        assert rc == 0, f"runner rc={rc}"
        meta = json.load(open(str(fout) + ".meta.json"))
        assert meta["status"] == "ok", meta.get("errors")
        assert len(caught) == 1, f"Predictor が {len(caught)} 個"
        pred = caught[0]
        new = json.load(open(fout))
        ref = json.load(open(REF / s / "gl_out.json"))
        assert set(new) == set(ref), "mid の集合が違う"
        n_c = n_none = 0
        mx = 0.0
        for mid, d in ref.items():
            assert set(d) == set(new[mid]), f"{mid}: 候補の集合が違う"
            for c, v in d.items():
                w = new[mid][c]
                n_c += 1
                assert (v is None) == (w is None), f"{mid} {c[:40]}: None の位置が違う ({v} vs {w})"
                if v is None:
                    n_none += 1
                else:
                    mx = max(mx, abs(v - w))
        assert mx <= 1e-6, f"{s}: p067 の O の点と最大 {mx} ずれる"
        # 保存物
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
        prow = []
        for mol in items:
            for j, sp in enumerate(x for x in mol["spectra"] if R.is_covered(x)):
                prow.append({"mid": mol["mid"], "j": j, "adduct": sp["adduct"], "instr": R.instr_token(sp),
                             "ceb": R.ce_bucket(R.spectrum_ce(sp))})
        pd.DataFrame(prow).to_parquet(wd / "plan.parquet", index=False)
        # 保存物から点を組み直す (読み戻しの配線の確認)
        zz = np.load(wd / "pred_peaks.npz")
        zmz, zit = zz["mz"], zz["it"]                               # 1 回だけ読む (zz[...] は呼ぶたびに npz を読み直す)
        cache = {}
        for r in idx.itertuples():
            cache[(r.smiles, r.adduct, r.instr, r.ce)] = None if r.n == 0 else (
                zmz[r.off:r.off + r.n].astype(np.float64), zit[r.off:r.off + r.n].astype(np.float64))
        mx2 = 0.0
        n_re = 0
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
        rep[s] = {"mol": len(items), "cands": n_c, "none": n_none, "max_abs_vs_p067_O": mx, "n_pred_keys": len(keys),
                  "n_pred_empty": int((idx.n == 0).sum()), "peaks": int(o), "rebuilt_cands": n_re, "max_abs_rebuilt": mx2,
                  "sec": round(time.time() - t0, 1), "runner_meta": {k: meta.get(k) for k in
                                                                      ("n_mols_covered", "n_scored", "pred_per_s", "rdkit", "torch")}}
        print(s, rep[s], flush=True)
    EV.mkdir(parents=True, exist_ok=True)
    f = EV / "dump_check.json"
    old = json.load(open(f)) if f.exists() else {}
    old.update(rep)                                                 # set ごとに足す (--sets を分けて回してよい)
    f.write_text(json.dumps(old, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
