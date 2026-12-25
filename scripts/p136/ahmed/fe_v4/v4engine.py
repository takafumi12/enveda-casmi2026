"""CASMI26 v4 inference path: engine v6.3 (A+B bank, preset moderate) + generation hooks + DreamsFP D logits + fe_v4
feature families. Offline, the same families ran on replayed contexts (replay_ctx.py -> build_feats.py); parity_v4.py
checks this path against those features on simulation queries.

    V = V4(E, dreams_path, families)          # E = casmi.pipeline.build_engine(..., models=[A, B], preset='moderate')
    C, X, F, names, info = V.run(spectra, target)        # F: (n, k) family features in `names` order ('fam__feat')
"""
from __future__ import annotations

import importlib
import os
import sys
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np

import ctxlib
import hooks


class V4:
    def __init__(self, E, dreams_path, families: List[str], device: str = 'cuda'):
        """dreams_path: one checkpoint or a list -> model slots 2, 3, ... after the engine bank's A, B (the order the
        offline contexts use: slot 2 = replay D, slots 3+ = ctx_extra models in FE_EXTRA order)."""
        from casmi import fpnet
        self.E = E
        hooks.install_hooks(E)
        paths = [dreams_path] if isinstance(dreams_path, str) else list(dreams_path or [])
        self.Ds = [fpnet.ModelBank([p], device=device) for p in paths]
        self.D = self.Ds[0] if self.Ds else None
        self.res = ctxlib.resources_from_engine(E)
        self.families = list(families)
        self.mods = {f: importlib.import_module(f'fams.{f}') for f in self.families}
        for m in self.mods.values():
            if hasattr(m, 'prepare'):
                m.prepare(self.res)
        self.names: Optional[List[str]] = None

    def view(self, spectra, target, C, X, ml) -> ctxlib.QueryView:
        E = self.E
        items_s, items_m = ml[3], ml[4]
        zs, es = E.bank.logits_el_each(items_s); zm, em = E.bank.logits_el_each(items_m)
        for Db in self.Ds:
            zsd, esd = Db.logits_el_each(items_s); zmd, emd = Db.logits_el_each(items_m)
            zs = np.concatenate([zs, zsd]); es = np.concatenate([es, esd]); zm = np.concatenate([zm, zmd]); em = np.concatenate([em, emd])
        gen = {g['key']: g for g in (E._last_gen or [])}
        an = E._last_an or []
        pid = C.pid.astype(np.int64)
        combo = [gen[C.key[i]].get('combo') if (pid[i] < 0 and C.key[i] in gen) else None for i in range(len(pid))]
        return ctxlib.QueryView(
            target=float(target), spectra=E.prepare(spectra), pid=pid, key=list(C.key), smiles=list(C.smiles),
            formula=list(C.formula), mass=np.asarray(C.mass, np.float64), n_heavy=np.asarray(C.n_heavy, np.int32),
            fp=np.asarray(C.fp, np.float32), chan=C.chan.astype(np.int8), is_gen=(pid < 0).astype(np.float32),
            parent_sid=np.asarray(C.parent_sid, np.int64), gen_sim=np.asarray(C.gen_sim, np.float32),
            gen_steps=np.asarray(C.gen_steps, np.float32), gen_tan=np.asarray(C.gen_tan, np.float32), gen_combo=combo,
            an_sid=np.array([x[0] for x in an], np.int64), an_sim=np.array([x[1] for x in an], np.float32),
            an_shift=np.array([x[2] for x in an], np.float64), an_np=np.array([x[3] for x in an], bool),
            z_s=zs.astype(np.float32), el_s=es.astype(np.float32), z_m=zm.astype(np.float32), el_m=em.astype(np.float32),
            m_modes=np.array([it['mode'] for it in items_m], np.float32), X=X, res=self.res,
            derlog=list(E._derlog or []))

    def features(self, v: ctxlib.QueryView):
        cols, names = [], []
        for f in self.families:
            d = self.mods[f].compute(v)
            for k in sorted(d):
                cols.append(np.asarray(d[k], np.float32).reshape(-1)); names.append(f'{f}__{k}')
        F = np.stack(cols, 1) if cols else np.zeros((v.n, 0), np.float32)
        return F, names

    def run(self, spectra, target, **sim):
        E = self.E
        hooks.reset(E)
        prep = E.prepare(spectra)
        ml = E.model_logits(prep)
        C, X, info = E.run(spectra, target, logits=ml, **sim)
        if len(C.pid) == 0:
            return C, X, np.zeros((0, 0), np.float32), [], info
        v = self.view(spectra, target, C, X, ml)
        F, names = self.features(v)
        if self.names is None:
            self.names = names
        assert names == self.names
        return C, X, F, names, info
