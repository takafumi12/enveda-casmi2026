"""PROP-093 C2: 自前の MS2DS の推論 (p093_lib) と正本 ms2deepscore 2.9.0 の出力 (p093_ms2ds_export.py の parity.npz、2,000 本) の一致。
最大絶対差 < 1e-4 (埋め込み・推定誤差) を assert。出力: experiments/evidence/p093-parity/parity_<dev>.json
usage: CUDA_VISIBLE_DEVICES=... scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p093_parity.py
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p093_lib as X  # noqa: E402
DATA = os.path.realpath(os.path.join(ROOT, "data"))
X.ST.update(stub=False, ms2ds_dir=os.path.join(DATA, "processed/p093/ms2ds"))
z = np.load(os.path.join(DATA, "processed/p093/ms2ds/parity.npz"), allow_pickle=True)
specs = list(zip(z["mz"], z["it"]))
t0 = time.time()
raw = X._ms2ds_raw(specs, z["prec"], z["pol"]); err = X._ms2ds_err(raw)
dev = str(X._M["dev"])
out = dict(dev=dev, n=len(specs), secs=round(time.time() - t0, 1), emb_maxabs=float(np.abs(raw - z["emb"]).max()),
           err_maxabs=float(np.abs(err - z["rmse"]).max()), err_q=np.quantile(err, [0.1, 0.5, 0.9]).round(4).tolist())
out["ok"] = out["emb_maxabs"] < 1e-4 and out["err_maxabs"] < 1e-4
ev = os.path.join(ROOT, "experiments/evidence/p093-parity"); os.makedirs(ev, exist_ok=True)
json.dump(out, open(os.path.join(ev, f"parity_{dev.split(':')[0]}.json"), "w"), indent=1)
print(json.dumps(out), flush=True)
assert out["ok"], out
