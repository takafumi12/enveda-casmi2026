"""PROP-136 p136-repro (2) (§2.5): engine 1 単体の 1 位の一致率 a_PR・a_PO・a_RO と s = s(R_s; P, O) を smoke の区画の保存物から数える
(.venv、rdkit 2026.3.3、CPU 数分。記述と再現の判定の材料、線は rules.json の repro の節)。

list の出どころ (11-11 に NB の cell 17・19 で確かめた):
  - `working/p121/base_keys.pkl` = cell 17 の engine 1 の list (ranker の順 → 人気の並べ替え POOLPOP_MU 0.15 の後) の key、
    cell 19 の p121 の transform の**前**。ranker の直後の順は保存されない (人気の並べ替えは 3 つの版に共通の下流) → 主はこれ (pre)
  - `working/p121/lists_c12.pkl` の BASE = transform の後の (smiles, keys, …) → 記述 (post)
  - `eng_lists.json` は **engine 2** の list (cell 10 の eng_runner)。§2.5 の「O の list = p112/runs/9c の eng_lists.json」は engine 1 でない
    → O の engine 1 は O の smoke (α_d の NB の engine 1 = 提出用の形の O) の区画から取る。O の smoke に無い区画 (mm2a_*) は s を出さない
同じかどうか: pre は engine の score_key (base_keys.pkl に smiles が無い。3 つの版で engine のコードは同じ)、post は `casmi.metric` の key。
n_pre_fallback = pre の 1 位を transform の後の list で smiles に戻せないか、戻した metric key が score_key と違う分子の数 (記述)。
s の CI は正解の構造の roles の塊 (無ければ key) の単位の bootstrap 2,000 回。
  python scripts/p136/repro_top1.py --out experiments/evidence/p136-repro/top1.json [区画 ...]
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "src"))
from casmi import metric  # noqa: E402

PR = Path(os.path.realpath(REPO / "data")) / "processed"
ARMS = {"P": PR / "p136/smoke_p", "Rs": PR / "p136/smoke_a", "O": PR / "p136/smoke_o"}
REL = "kroot/kaggle/working/p121"
LANES = ["e180_400", "mb32", "mm2a_0", "mm2a_1", "mm2a_2", "jnp_c1"]
READ = {"e180_400", "mb32", "mm2a_0", "mm2a_1", "mm2a_2"}
NB, BSEED = 2000, 20261111
_MK = {}


def mkey(s):
    if s not in _MK:
        _MK[s] = metric.metric_key(s)
    return _MK[s]


def load(arm, lane):
    d = ARMS[arm] / lane / REL
    if not (d / "base_keys.pkl").exists() or not (d / "lists_c12.pkl").exists():
        return None
    bk = pickle.load(open(d / "base_keys.pkl", "rb"))
    L = pickle.load(open(d / "lists_c12.pkl", "rb"))["BASE"]
    pre, post, fb = {}, {}, 0
    for m, keys in bk.items():
        if not keys:
            continue
        # pre は engine の score_key のまま比べる (3 つの版で engine のコードは同じ)。smiles に戻せるのは
        # transform の後の list に残った分だけ (e180_400 では半分ほど戻せない) なので、混ぜると偽の不一致が出る
        pre[m] = keys[0]
        smis, ks = (L.get(m) or ([], []))[:2]
        s = dict(zip(ks, smis)).get(keys[0])
        if s is None or mkey(s) != keys[0]:
            fb += 1
    for m, v in L.items():
        if v[0]:
            post[m] = mkey(v[0][0]) or v[1][0]
    return dict(pre=pre, post=post, fb=fb)


def s_stat(P, R, O, mols):
    num = den = 0
    for m in mols:
        if P[m] == O[m]:
            continue
        if R[m] == P[m]:
            num += 1; den += 1
        elif R[m] == O[m]:
            den += 1
    return num, den


def main():
    import p114_spec as SP
    from casmi import roles
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("lanes", nargs="*")
    a = ap.parse_args()
    st = roles._all_structs(); cl_of = dict(zip(st.key, st.cluster))
    res = dict(source="base_keys.pkl (pre: engine 1 の list、人気の並べ替えの後・p121 の前) と lists_c12.pkl の BASE (post)", lanes={})
    rng = np.random.default_rng(BSEED)
    for lane in a.lanes or LANES:
        D = {arm: load(arm, lane) for arm in ARMS}
        if D["P"] is None or D["Rs"] is None:
            res["lanes"][lane] = dict(skipped="P か Rs の保存物が無い"); continue
        try:
            T = SP.truth(lane)
        except Exception as e:  # noqa: BLE001
            T = {}; print("truth を読めない", lane, repr(e))
        out = dict(read=lane in READ, n_pre_fallback={k: v["fb"] for k, v in D.items() if v})
        for st_ in ("pre", "post"):
            Pm, Rm = D["P"][st_], D["Rs"][st_]
            mols = sorted(set(Pm) & set(Rm))
            o = dict(n=len(mols), a_PR=float(np.mean([Pm[m] == Rm[m] for m in mols])) if mols else None)
            if T:
                for arm in ARMS:
                    if D[arm]:
                        X = D[arm][st_]; ms = [m for m in X if m in T]
                        o[f"top1_truth_{arm}"] = float(np.mean([X[m] == T[m][0] for m in ms])) if ms else None
            if D["O"] is not None:
                Om = D["O"][st_]; mo = sorted(set(mols) & set(Om))
                o["n_O"] = len(mo)
                o["a_PO"] = float(np.mean([Pm[m] == Om[m] for m in mo])) if mo else None
                o["a_RO"] = float(np.mean([Rm[m] == Om[m] for m in mo])) if mo else None
                num, den = s_stat(Pm, Rm, Om, mo)
                o["s"] = dict(num=num, den=den, n_P_ne_O=int(sum(Pm[m] != Om[m] for m in mo)), s=num / den if den else None)
                if den and T:
                    blk = {}
                    for m in mo:
                        k = T.get(m, (m,))[0]
                        blk.setdefault(cl_of.get(k) if isinstance(cl_of.get(k), str) else k, []).append(m)
                    B = list(blk.values()); bs = []
                    for _ in range(NB):
                        pick = [m for i in rng.integers(0, len(B), len(B)) for m in B[i]]
                        n_, d_ = s_stat(Pm, Rm, Om, pick)
                        if d_:
                            bs.append(n_ / d_)
                    o["s"]["ci95"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
                    o["s"]["n_blocks"] = len(B)
            out[st_] = o
        res["lanes"][lane] = out
        print(lane, json.dumps(out, ensure_ascii=False), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
