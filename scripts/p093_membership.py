"""PROP-093: MS2DS の学習内の構造の key の集合 (Zenodo 13934470 の 6 mgf ∪ 16882111 の mgf)。設計レビュー R2 B3: IK14 でなく casmi.metric の key で照合。

mgf の各 spectrum の SMILES (無ければ INCHI は使わず「SMILES なし」と数える) → metric_key。読めない・無い行の数を記録する。
重みに対応する学習分割が断定できないので、2 つの record の和を「学習内」とする (保守側、PROP-093 §2)。
出力: data/processed/p093/ms2ds_train_keys.parquet (key, n_spectra, src) と experiments/evidence/p093-membership/membership.json
取得前は止まる (ファイルが無い)。
usage: scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p093_membership.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.realpath(os.path.join(ROOT, "data"))
EXT = os.path.join(DATA, "external/ms2deepscore")
SRCS = {"zenodo13934470": "*_spectra.mgf", "zenodo16882111": "merged_and_cleaned_libraries_*.mgf"}
OUT = os.path.join(DATA, "processed/p093/ms2ds_train_keys.parquet")
EV = os.path.join(ROOT, "experiments/evidence/p093-membership")


def mgf_smiles(path: str):
    """1 spectrum につき SMILES 1 つ (無ければ None)。キーは大文字小文字を区別しない"""
    smi, inside = None, False
    with open(path, errors="replace") as f:
        for line in f:
            s = line.strip()
            if s == "BEGIN IONS":
                inside, smi = True, None
            elif s == "END IONS":
                if inside:
                    yield smi
                inside = False
            elif inside and "=" in s and not s[0].isdigit():
                k, v = s.split("=", 1)
                if k.strip().upper() == "SMILES":
                    v = v.strip()
                    smi = v if v and v.upper() not in ("N/A", "NA", "NONE", "NAN") else None


def _key(smi):
    from casmi.metric import metric_key
    try:
        return metric_key(smi)
    except Exception:
        return None


def main() -> None:
    files = {src: sorted(glob.glob(os.path.join(EXT, src, pat))) for src, pat in SRCS.items()}
    assert files["zenodo13934470"] and len(files["zenodo13934470"]) == 6, f"13934470 の mgf が 6 本ない (取得待ち): {files}"
    assert files["zenodo16882111"], f"16882111 の mgf が無い (取得待ち): {files}"
    stats, cnt = {}, Counter()
    src_of: dict[str, set] = {}
    workers = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
    for src, fl in files.items():
        smis = [s for f in fl for s in mgf_smiles(f)]
        n_none = sum(s is None for s in smis)
        uniq = sorted({s for s in smis if s})
        with Pool(workers) as mp:
            keys = dict(zip(uniq, mp.map(_key, uniq, chunksize=500)))
        n_bad = sum(1 for s in smis if s and keys[s] is None)
        stats[src] = dict(files=[os.path.basename(f) for f in fl], n_spectra=len(smis), n_no_smiles=n_none,
                          n_unparseable=n_bad, n_unique_smiles=len(uniq), n_keys=len({k for k in keys.values() if k}))
        for s in smis:
            k = keys.get(s) if s else None
            if k:
                cnt[k] += 1
                src_of.setdefault(k, set()).add(src)
    assert stats["zenodo13934470"]["n_spectra"] > 100_000, stats
    import pandas as pd
    df = pd.DataFrame({"key": list(cnt), "n_spectra": [cnt[k] for k in cnt], "src": ["+".join(sorted(src_of[k])) for k in cnt]})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_parquet(OUT, index=False)
    os.makedirs(EV, exist_ok=True)
    out = dict(sources=stats, n_keys_union=len(df), by_src=df.src.value_counts().to_dict())
    json.dump(out, open(os.path.join(EV, "membership.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
