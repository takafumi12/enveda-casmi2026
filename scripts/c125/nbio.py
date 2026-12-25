"""NB の中の入出力の部品 (足しの要る候補・上限で止まった分子・frag の課題・PC の知名度)。手元の照合からも同じ関数を呼ぶ。"""
import numpy as np

from .feat import fin


def app_mols(D):
    """適用分子 = 有限の点が 1 本以上ある分子 (判定の lane_saved の app_gl・app_ice と同じ定義)"""
    return {str(m) for m, d in D.items() if any(fin(v) for v in (d or {}).values())}


def need_adds(S, D, app, mk):
    """S = load_set の表、D = {mid: {smiles: 点}}。適用分子の集合の候補のうち、key が D の有限の点に無いものの smiles (分子ごと、表の順)"""
    have = {}
    for m, d in D.items():
        m = str(m)
        if m in app:
            have[m] = {mk(s) for s, v in (d or {}).items() if fin(v)}
    need = {}
    for m, k, s in zip(S.molecule_id.values, S.mkey.values, S.smiles.values):
        if m in app and isinstance(s, str) and s and k is not None and k not in have.get(m, ()):
            need.setdefault(m, [])
            if s not in need[m]:
                need[m].append(s)
    return need


def capped(req, out, status):
    """上限で止まった分子 (rules_add2 cap.capped_mol): runner の status が ok でないとき、頼んだ分子のうち足しの点が 1 本も有限でない分子"""
    if status == 'ok':
        return set()
    return {m for m, cs in req.items() if not any(fin((out.get(m) or {}).get(c)) for c in cs)}


def frag_tasks(S, uncovered, te):
    """frag の課題 (p120_frag と同じ規則): 被覆の無い分子の集合の smiles (重複除去・CCO 除外・2 本以上)、spectrum は先頭 16 本"""
    by = {str(m): g for m, g in te.groupby('molecule_id', sort=False)}
    tasks = []
    for m, g in S.groupby('molecule_id', sort=False):
        m = str(m)
        if m not in uncovered or m not in by:
            continue
        c = [s for s in dict.fromkeys(x for x in g.smiles.tolist() if isinstance(x, str)) if s and s != 'CCO']
        if len(c) < 2:
            continue
        spec = [dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                     adduct=r.adduct, prec=float(r.precursor_mz), mode=1 if r.ionization_mode == 'positive' else -1)
                for r in by[m].itertuples()][:16]
        tasks.append((m, spec, c))
    return tasks


class PcPop:
    """PubChem の窓 (target ± 10 ppm) の smiles に知名度 (log1p SID + log1p PMID) を引く (scripts/p125_k125_pcpop.py と同じ式)"""

    def __init__(self, pcd, popd, ppm=10.0):
        import os
        self.mass = np.load(os.path.join(pcd, 'pc_mass.npy'), mmap_mode='r')
        self.off = np.load(os.path.join(pcd, 'pc_off.npy'), mmap_mode='r')
        self.buf = np.load(os.path.join(pcd, 'pc_smiles.npy'), mmap_mode='r')
        self.ls = np.load(os.path.join(popd, 'pc_lsid.npy'), mmap_mode='r')
        self.lp = np.load(os.path.join(popd, 'pc_lpmid.npy'), mmap_mode='r')
        self.ppm = ppm
        self.files = [os.path.join(pcd, f) for f in ('pc_mass.npy', 'pc_off.npy', 'pc_smiles.npy')] + \
                     [os.path.join(popd, f) for f in ('pc_lsid.npy', 'pc_lpmid.npy')]

    def __call__(self, t, smis):
        tol = t * self.ppm * 1e-6
        a = int(np.searchsorted(self.mass, t - tol, 'left')); b = int(np.searchsorted(self.mass, t + tol, 'right'))
        if b <= a:
            return [None] * len(smis)
        o = np.asarray(self.off[a:b + 1]).astype(np.int64); raw = bytes(self.buf[o[0]:o[-1]]); base = o[0]
        W = [raw[o[i] - base:o[i + 1] - base].decode('ascii') for i in range(b - a)]
        pop = np.asarray(self.ls[a:b], np.float32) + np.asarray(self.lp[a:b], np.float32)
        pos = {}
        for i, s in enumerate(W):
            pos.setdefault(s, []).append(i)
        return [float(max(pop[i] for i in pos[s])) if s in pos else None for s in smis]
