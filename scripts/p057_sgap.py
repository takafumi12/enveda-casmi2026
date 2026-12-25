"""PROP-057 §7 の機序の確認: 辺があり基準で正解が 2-25 位の分子で、正解と基準の 1 位の S_net の差 (O = 近傍の正解を証拠、
N = 近傍の並べ替え前の上位 3)。λ = 2 で 1 位が入れ替わるには差 >= log(位置)/2 (2 位なら 0.35) が要る。
出力: experiments/evidence/p057-g0/sgap.csv
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p057_sgap.py
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import p057_net as net  # noqa: E402

PG = os.path.join(ROOT, "data/processed/p057")
EV = os.path.join(ROOT, "experiments/evidence/p057-g0")


def main():
    pm = pd.read_parquet(os.path.join(EV, "per_molecule.parquet"))
    out = []
    for name in ("jnp_t0", "mb116", "jalt_t0"):
        inp = pickle.load(open(os.path.join(PG, "inputs", f"{name}.pkl"), "rb"))
        tru = pickle.load(open(os.path.join(PG, "inputs", f"truth_{name}.pkl"), "rb"))
        x = pm[(pm["panel"] == name) & pm["edge"] & pm["rank_base"].between(2, 25)]
        for b, mids in enumerate(inp["batches"]):
            g = pickle.load(open(os.path.join(PG, "graphs", f"{name}_b{b}.pkl"), "rb"))
            ev_o = {m: [str(tru["truth_smiles"][m]).split(",")[0]] for m in mids}
            ev_n = {m: inp["lists"][m] for m in mids}
            for m, r in zip(x["mid"], x["rank_base"]):
                if m not in g["edges"]:
                    continue
                L = inp["lists"][m]
                so, _ = net.s_net(L, g["edges"][m], ev_o, k=1, pis=(1.0,))
                sn, _ = net.s_net(L, g["edges"][m], ev_n)
                out.append({"panel": name, "mid": m, "rank_base": int(r), "need_gap": float(np.log(r) / net.LAM),
                            "O_S_truth": so[r - 1], "O_S_top1": so[0], "N_S_truth": sn[r - 1], "N_S_top1": sn[0],
                            "O_gap": so[r - 1] - so[0], "N_gap": sn[r - 1] - sn[0]})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(EV, "sgap.csv"), index=False)
    print(df.groupby("panel")[["O_gap", "N_gap", "need_gap"]].describe().T.round(3).to_string())


if __name__ == "__main__":
    main()
