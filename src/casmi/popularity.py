"""PROP-035 段 2: PubChem の popularity (log1p(#SID) + log1p(#PMID)、scripts/p035_build_pop.py が pubchem_idx の行順で作る) を
任意の候補 SMILES に引く。照合は p006_truth_pc.py と同じ: 中性質量 ±1 ppm の窓 → 重原子組成 (hform) 一致 → 同一構造。
同一構造の判定は速い順に (1) 標準化 SMILES の文字列一致 (pubchem_idx の SMILES は同じ process_smiles の出力) → (2) 無ければ
metric key 一致 (tautomer の違いを拾う。key は行ごとに cache)。PubChem に無い候補は NaN (引けた割合は記録する)。
"""
from __future__ import annotations

import numpy as np

from casmi.metric import official_key
from casmi.pubchem import OK, PubChemIndex, process_smiles


class PopLookup:
    def __init__(self, pcx: PubChemIndex, pop: np.ndarray, ppm: float = 1.0, max_key_rows: int = 64):
        assert len(pop) == len(pcx), f"pop の行数 {len(pop)} が pubchem_idx {len(pcx)} と違う"
        self.pcx, self.pop, self.ppm, self.max_key_rows = pcx, pop, ppm, max_key_rows
        self.cache: dict = {}
        self.row_key: dict = {}
        self.n_query = self.n_hit = self.n_exact = self.n_key = 0

    def _key(self, i: int, s: str):
        if i not in self.row_key:
            self.row_key[i] = official_key(s)
        return self.row_key[i]

    def get(self, smi: str) -> float:
        if smi in self.cache:
            return self.cache[smi]
        v = np.nan
        r, ss, m, _q, hf = process_smiles(smi)
        if r == OK:
            rows = self.pcx.window([m], self.ppm)
            rows = rows[np.asarray(self.pcx.hform[rows]) == hf] if len(rows) else rows
            sm = self.pcx.smiles(rows)
            hits = [i for i, s in zip(rows, sm) if s == ss]
            if hits:
                self.n_exact += 1
            elif len(rows) <= self.max_key_rows:
                k = official_key(ss)
                hits = [i for i, s in zip(rows, sm) if self._key(int(i), s) == k]
                self.n_key += int(bool(hits))
            if hits:
                v = float(np.max(np.asarray(self.pop[hits], np.float32)))
        self.n_query += 1
        self.n_hit += int(np.isfinite(v))
        self.cache[smi] = v
        return v

    def many(self, smis) -> np.ndarray:
        return np.array([self.get(s) for s in smis], float)


def pop_rerank(smis: list, base: list, pops, mu: float = 0.25) -> list:
    """z(base) + mu·pop (pop が NaN の候補は 0) の降順に並べた添字。b421 cell 13 の pool popularity の式と同じ形 (base は順位からの点)。"""
    b = np.asarray(base, float)
    p = np.nan_to_num(np.asarray(pops, float), nan=0.0)
    s = (b - b.mean()) / (b.std() + 1e-9) + mu * p
    return sorted(range(len(smis)), key=lambda i: (-s[i], i))
