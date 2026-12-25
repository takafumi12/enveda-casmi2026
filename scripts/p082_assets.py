"""PROP-082 提出物に同梱する 3 つの資産を作る (判定の再生もこれを使う)。

  1. 判別器 = PROP-081 で選んだ GBM (data/processed/p081/models.pkl の 'gbm'、内部の検証で選んだもの = 評価した物そのもの) を
     LightGBM の text (best_iteration まで) に書き出す。pickle の Disc.logit と text の Booster の logit が J の全対で一致を assert
  2. MSG の key の表 = data/processed/p067/msg.parquet の train ∪ val (公式 GLACIER の学習集合) の構造の key。
     公式 metric の key (rdkit 2026.3.3、列 key) と、提出 NB の cell 19 の canonicalize_smiles_to_ik14 (主 process の rdkit 2025.3.6)
     の key の和集合 (版で tautomer の正規化が違う構造を両方入れる)。--stage msg25 は .venv_fwd で 2025.3.6 の key を作る
  3. 陽性対照 = J-alt の MSG 外の rr の対から 256 行の特徴と期待 logit (Kaggle の lightgbm で同じ logit が出ることを NB で assert)
出力: data/processed/p082/assets/{p082_disc.txt, msg_keys.txt, p082_posctl.npz, manifest.json}、写し experiments/evidence/p082-g0/assets_manifest.json
実行: scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p082_assets.py --stage msg25   (~数分)
      scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p082_assets.py --stage export
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/processed/p082/assets"
EV = ROOT / "experiments/evidence/p082-g0"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _ik25(s):
    """= 提出 NB の cell 19 の canonicalize_smiles_to_ik14 (stereo 除去 → tautomer → IK14)"""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    global _TE
    try:
        _TE
    except NameError:
        _TE = rdMolStandardize.TautomerEnumerator()
    try:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(_TE.Canonicalize(m))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def stage_msg25():
    import rdkit
    from concurrent.futures import ProcessPoolExecutor
    assert rdkit.__version__ == "2025.03.6", rdkit.__version__
    msg = pd.read_parquet(ROOT / "data/processed/p067/msg.parquet", columns=["fold", "smiles", "key"])
    tv = msg[msg.fold.isin(["train", "val"])]
    smis = sorted(set(tv.smiles))
    with ProcessPoolExecutor(int(os.environ.get("CASMI_MAX_WORKERS", "8"))) as ex:
        k25 = list(ex.map(_ik25, smis, chunksize=64))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"smiles": smis, "k25": k25}).to_parquet(OUT / "msg_k25.parquet", index=False)
    print("msg smiles", len(smis), "k25 None", sum(k is None for k in k25))


def stage_export():
    import lightgbm as lgb
    import __main__
    from p081_model import Disc
    __main__.Disc = Disc                             # pickle は __main__.Disc で保存されている (p081_model を直接実行したため)
    pk = pickle.load(open(ROOT / "data/processed/p081/models.pkl", "rb"))
    assert pk["chosen"] == "gbm"
    D = pk["models"]["gbm"]
    OUT.mkdir(parents=True, exist_ok=True)
    txt = D.m.model_to_string(num_iteration=D.best_iter)
    (OUT / "p082_disc.txt").write_text(txt)
    B = lgb.Booster(model_str=txt)
    assert B.num_trees() == D.best_iter, (B.num_trees(), D.best_iter)
    J = pd.read_parquet(ROOT / "data/processed/p081/feat/J.parquet")
    from p082_feat import logits
    L_new = logits(B, J.to_dict("records"), D.anti, D.sym)
    L_old = D.logit(J)
    mx = float(np.max(np.abs(L_new - L_old)))
    assert mx <= 1e-9, f"text の Booster と pickle の logit が {mx} ずれる"
    # 陽性対照 (J-alt MSG 外の rr の対から 256 行、seed 82)
    R = J[(J.ctx == "rr") & (J.layer == "J-alt_msg_out")]
    pick = R.sample(256, random_state=82)
    X = np.array([[r[c] for c in D.anti + D.sym] for r in pick.to_dict("records")], float)
    np.savez(OUT / "p082_posctl.npz", X=X, L=logits(B, pick.to_dict("records"), D.anti, D.sym), n_anti=len(D.anti))
    # MSG の key の和集合
    msg = pd.read_parquet(ROOT / "data/processed/p067/msg.parquet", columns=["fold", "smiles", "key"])
    tv = msg[msg.fold.isin(["train", "val"])]
    k26 = set(tv.key.dropna())
    k25d = pd.read_parquet(OUT / "msg_k25.parquet")
    k25 = set(k25d.k25.dropna())
    keys = sorted(k26 | k25)
    (OUT / "msg_keys.txt").write_text("\n".join(keys) + "\n")
    man = {"disc": {"file": "p082_disc.txt", "sha256": sha(OUT / "p082_disc.txt"), "num_trees": B.num_trees(),
                    "anti": D.anti, "sym": D.sym, "k_b0": pk["k_b0"], "max_abs_vs_pickle_on_J": mx, "n_J_rows": len(J),
                    "source": "data/processed/p081/models.pkl gbm (PROP-081 internal.json chosen)"},
           "msg_keys": {"file": "msg_keys.txt", "sha256": sha(OUT / "msg_keys.txt"), "n": len(keys), "n_k26": len(k26),
                        "n_k25": len(k25), "n_only26": len(k26 - k25), "n_only25": len(k25 - k26),
                        "source": "data/processed/p067/msg.parquet fold train ∪ val (MassSpecGym 1.5、MIT)"},
           "posctl": {"file": "p082_posctl.npz", "sha256": sha(OUT / "p082_posctl.npz"), "n": 256},
           "lightgbm": lgb.__version__}
    (OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "assets_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk not in ("anti", "sym")})
                      for k, v in man.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["msg25", "export"], required=True)
    a = ap.parse_args()
    stage_msg25() if a.stage == "msg25" else stage_export()
