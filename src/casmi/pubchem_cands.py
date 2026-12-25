"""PubChem の候補 (PROP-010 の 2 段の絞り込み) と、上限つき固定枠への差し込み (PROP-016)。panel の評価と提出 NB で同じ関数を使う。

2 段の絞り込み (scripts/p010_pubchem_cands.py と同じ順序・同じ規則):
  質量窓 (±10 ppm、PubChem の索引) → 前段: A の FPNet (ECFP4 2048) の対数尤度で窓の行を並べ上位 K1 行
  → 後段: その K1 行に 6,930 bit FP と A' の FPNet の対数尤度 → 後段の順に、A' の候補と重複する key・リスト内の重複 key を飛ばして上位 n 本
  (metric key は「重原子の骨格」が A' の候補かリスト内の候補と一致した行にだけ計算する — 採否は key を全部計算した場合と同じ)。
差し込み (PROP-016、gate 0 で K = 3・間隔 2・5 本に確定): A' の順位の上位 K 件はそのまま、位置 K+1, K+1+s, … に PubChem の候補を
置き、残りの位置に A' の K+1 位以降を詰める (A' の候補が足りなければ PubChem の候補が前に詰まる)。
"""
from __future__ import annotations

import numpy as np

from casmi.channels.pubfp import N_BITS_PUB, _fp_one
from casmi.fp import N_BITS, ecfp4_bits, loglik
from casmi.metric import MAX_RANK, metric_key
from casmi.pubchem import skeleton


def _walk(order, smi, charge, a_keys: set, a_skel: set, n: int):
    """後段の順に、A' と重複・リスト内重複を飛ばして上位 n 本 [(行, key or None, 電荷)]。"""
    lst, seen, lskel, kc, sc = [], {}, {}, {}, {}

    def key_of(i):
        if i not in kc:
            kc[i] = metric_key(smi[i])
        return kc[i]

    for i in order:
        if i not in sc:
            sc[i] = skeleton(smi[i])
        sk = sc[i]
        if sk is None:
            continue
        if sk not in a_skel and sk not in lskel:
            if len(lst) >= n:
                break
            lskel.setdefault(sk, []).append(len(lst))
            lst.append([int(i), None, int(charge[i])])
            continue
        k = key_of(i)
        if k is None or k in a_keys:
            continue
        for j in lskel.get(sk, []):
            if lst[j][1] is None:
                lst[j][1] = key_of(lst[j][0])
                seen.setdefault(lst[j][1], j)
        if k in seen:
            j = seen[k]
            if lst[j][2] != 0 and charge[i] == 0:
                lst[j] = [int(i), k, 0]
            continue
        if len(lst) >= n:
            break
        seen[k] = len(lst)
        lskel.setdefault(sk, []).append(len(lst))
        lst.append([int(i), k, int(charge[i])])
    out = []
    for i, k, _ in lst:
        if k is None:
            k = key_of(i)
        if k is not None:
            out.append((smi[i], k, i))
    return out


def pubchem_list(ix, masses, LA: np.ndarray, LP: np.ndarray, a_key_smiles: dict, bits_pub: np.ndarray,
                 k1: int = 2000, n: int = 5, details: bool = False, pop: np.ndarray | None = None,
                 pop_union: int = 0) -> tuple[list, dict]:
    """1 分子の PubChem の候補 [(SMILES, metric key)] (≤ n 本、後段の順) と記録。

    LA: [n_spec, 2048] A の FPNet の logits、LP: [n_spec, 6930] A' の FPNet の logits、a_key_smiles: A' の候補 {key: SMILES}。
    details=True なら rec["cand"] に候補ごとの s1・r1 (前段)・s2・r2 (後段のリスト内順位) を入れる (PROP-017 の ranker の入力)。
    pop / pop_union (PROP-035 段 2、b421 の v17 patch と同じ考え方): 窓内の popularity 上位 pop_union 行を前段の上位 k1 に足す
    (pop は pubchem_idx の行順の配列、scripts/p035_build_pop.py)。既定 (None / 0) は従来どおり。"""
    w = ix.window(masses)
    rec = {"window_n": int(len(w))}
    if len(w) == 0:
        return [], rec
    smi = ix.smiles(w)
    bits = np.zeros((len(w), N_BITS), bool)
    ok = np.zeros(len(w), bool)
    for i, s in enumerate(smi):
        b = ecfp4_bits(s)
        if b is not None:
            bits[i], ok[i] = b, True
    s1 = np.stack([loglik(LA[j], bits) for j in range(len(LA))], 1).mean(1)
    s1 = np.where(ok, s1, -np.inf)
    o1 = np.lexsort((w, -s1))
    o1 = o1[np.isfinite(s1[o1])][:k1]
    if pop is not None and pop_union > 0:
        pw = np.asarray(pop[w], np.float32)
        up = np.lexsort((w, -pw))
        up = up[np.isfinite(s1[up])][:pop_union]
        rec["pop_union_added"] = int(len(np.setdiff1d(up, o1)))
        o1 = np.concatenate([o1, np.setdiff1d(up, o1)])
    r1 = np.zeros(len(w), np.int64)
    r1[o1] = np.arange(1, len(o1) + 1)
    B = np.zeros((len(o1), N_BITS_PUB), bool)
    for j, i in enumerate(o1):
        f = _fp_one(smi[i])
        assert f is not None, f"6,930 bit FP 不能 {smi[i]}"
        B[j] = f[bits_pub].astype(bool)
    s2 = np.full(len(w), -np.inf)
    if len(o1):
        s2[o1] = np.stack([loglik(LP[j], B) for j in range(len(LP))], 1).mean(1)
    order = o1[np.lexsort((r1[o1], -s2[o1]))]
    a_skel = {skeleton(x) for x in a_key_smiles.values()} - {None}
    charge = np.asarray(ix.charge[w])
    lst = _walk(order, smi, charge, set(a_key_smiles), a_skel, n)
    rec["list_n"] = len(lst)
    if details:
        rec["cand"] = [{"smiles": sm, "key": k, "s1": float(s1[i]), "r1": int(r1[i]), "s2": float(s2[i]), "r2": j + 1}
                       for j, (sm, k, i) in enumerate(lst)]
    return [(sm, k) for sm, k, _ in lst], rec


def capped_merge(a_ranked: list, pc: list, K: int = 3, s: int = 2, n: int = 5) -> list:
    """A' の順位 (SMILES のリスト) に PubChem の候補 (SMILES のリスト) を上限つき固定枠で差し込み、25 件までを返す。"""
    sl = {K + 1 + s * i for i in range(n) if K + 1 + s * i <= MAX_RANK}
    nb = min(n, len(pc))
    out, ai, bi = [], 0, 0
    for pos in range(1, MAX_RANK + 1):
        if pos in sl and bi < nb:
            out.append(pc[bi]); bi += 1
        elif ai < len(a_ranked):
            out.append(a_ranked[ai]); ai += 1
        elif bi < nb:
            out.append(pc[bi]); bi += 1
        else:
            break
    return out
