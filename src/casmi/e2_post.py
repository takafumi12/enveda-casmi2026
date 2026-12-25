"""PROP-035 段 2: C1 (E2 の上位 40) の後段 = popularity の並べ替え → GLACIER の同式内の並べ替え。R1 の差し込みはこの後 (a_infer)。

E2 は点を出さない (eng_runner は無改変) ので、基準の点は順位から 1/(krr + r) で作る (PROP-035 §6.2)。
  1. pop: z(1/(krr + r)) + mu·pop (pop は casmi.popularity.PopLookup、PubChem に無い候補は 0)
  2. GLACIER: 1 の後の順位で基準の点を作り直し、同式群の枠を保って z(基準) + lam·z(GL) で並べ替え (casmi.fwd_glacier.rerank_groups)
"""
from __future__ import annotations

from casmi.fwd_glacier import rerank_groups
from casmi.metric import official_key
from casmi.popularity import pop_rerank


def _formula(s: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    m = Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m is not None else s


class E2Post:
    def __init__(self, gl_scores: dict | None = None, pop=None, mu: float = 0.25, lam: float = 1.0, krr: float = 3.0):
        self.gl, self.pop, self.mu, self.lam, self.krr = gl_scores, pop, mu, lam, krr
        self.stats = {"post_molecules": 0, "pop_reordered": 0, "pop_top1_changed": 0, "gl_molecules": 0, "gl_reordered": 0,
                      "gl_top1_changed": 0}

    def _base(self, n):
        return [1.0 / (self.krr + r) for r in range(1, n + 1)]

    def __call__(self, mid, smis: list) -> list:
        self.stats["post_molecules"] += 1
        if self.pop is not None and len(smis) > 1:
            o = pop_rerank(smis, self._base(len(smis)), self.pop.many(smis), self.mu)
            self.stats["pop_reordered"] += int(o != list(range(len(smis))))
            self.stats["pop_top1_changed"] += int(o[0] != 0)
            smis = [smis[i] for i in o]
        g = (self.gl or {}).get(str(mid)) or {}
        if g and len(smis) > 1:
            gk = {official_key(s): v for s, v in g.items() if v is not None}
            gl = {s: gk.get(official_key(s)) for s in smis}
            if any(v is not None for v in gl.values()):
                self.stats["gl_molecules"] += 1
                o = rerank_groups(smis, self._base(len(smis)), [_formula(s) for s in smis], gl, self.lam)
                self.stats["gl_reordered"] += int(o != list(range(len(smis))))
                self.stats["gl_top1_changed"] += int(o[0] != 0)
                smis = [smis[i] for i in o]
        return smis
