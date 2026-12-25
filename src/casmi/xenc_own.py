"""PROP-113: 自前の cross-encoder (spectrum × 候補構造) の定義 (MIT、Ahmed の casmi/xenc.py は使わない — 規約系統の台帳 L70)。

考え方: 候補の原子の token が、同じ spectrum の peak の token に attention を張って「この peak はこの部分構造から出るか」を読む。
- spectrum 側 (end-to-end、乱数から): peak token = MLP(m/z の正弦の埋め込み ⊕ 前駆体 − m/z (neutral loss) の埋め込み ⊕ 強度) + 前駆体の token
  (adduct・mode・装置・CE の埋め込み)。peak の自己 attention 2 層 (問いごとに 1 回)
- 構造側: 原子の特徴の埋め込み → 結合の message passing 3 層 → 原子の自己 attention (最短距離の head ごとの bias) + 原子 → peak の cross attention を 4 層
- 読み出し: 原子の平均と attention pool → MLP → 候補の点 (群の中の softmax で学ぶ)
d 256・8 head・4 層 (起案の規模)。rdkit は featurize_smiles の中だけで import する。
"""
import math

import numpy as np

MAX_ATOMS = 128
MAX_PEAKS = 64
MAX_FRAGS = 96
_MONO = dict(H=1.0078250319, C=12.0, N=14.0030740052, O=15.9949146221, S=31.97207069, P=30.97376151, F=18.99840320, Cl=34.96885271, Br=78.9183376, I=126.904468, B=11.0093055, Si=27.9769265, Se=79.9165218, Na=22.98976966, K=38.9637069, As=74.9215964)
MAX_SPD = 15                      # 最短距離は 0..15、16 = それ以上か非連結
ELEM = ['C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I', 'B', 'Si', 'Se', 'Na', 'K', 'As']   # 他は len(ELEM)
ATOM_VOCAB = [len(ELEM) + 1, 7, 5, 5, 2, 2, 6]   # 元素・次数・H 数・形式電荷 (+2)・芳香族・環・混成
ADDUCTS = ['[M+H]+', '[M-H]-', '[2M+Na]+', '[M+Na]+', '[2M+H]+', '[M+CH2O2-H]-', '[2M-H]-', '[M+NH4]+', '[M+Cl]-', '[M-H2O+H]+',
           '[M+K]+', '[M]+', '[M+C2H4O2-H]-', '[M-2H2O+H]+']    # 他は len(ADDUCTS)
H_SHIFTS = [-2.0, -1.0, 0.0, 1.0, 2.0]
INSTS = ['tims', 'orbi', 'qtof', 'other']


def featurize_smiles(smi):
    """SMILES → dict(atoms (n,7) int8, edges (e,2) int16 (両向き), btype (e,) int8, spd (n,n) uint8)。H は暗黙 (重原子だけ)"""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError(smi)
    n = m.GetNumAtoms()
    if n == 0 or n > MAX_ATOMS:
        raise ValueError(f'n_atoms {n}')
    hyb = {Chem.HybridizationType.SP: 1, Chem.HybridizationType.SP2: 2, Chem.HybridizationType.SP3: 3,
           Chem.HybridizationType.SP3D: 4, Chem.HybridizationType.SP3D2: 5}
    A = np.zeros((n, 7), np.int8)
    for a in m.GetAtoms():
        s = a.GetSymbol()
        A[a.GetIdx()] = [ELEM.index(s) if s in ELEM else len(ELEM), min(a.GetDegree(), 6), min(a.GetTotalNumHs(), 4),
                         int(np.clip(a.GetFormalCharge(), -2, 2)) + 2, int(a.GetIsAromatic()), int(a.IsInRing()),
                         hyb.get(a.GetHybridization(), 0)]
    E, B = [], []
    bt = {Chem.BondType.SINGLE: 0, Chem.BondType.DOUBLE: 1, Chem.BondType.TRIPLE: 2, Chem.BondType.AROMATIC: 3}
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        t = bt.get(b.GetBondType(), 4)
        E += [(i, j), (j, i)]; B += [t, t]
    D = Chem.GetDistanceMatrix(m)
    spd = np.where(D > MAX_SPD, MAX_SPD + 1, D).astype(np.uint8)
    # 断片: 環に無い結合を 1 本切った両側の中性の質量 (MetFrag 型の帰納の偏り。peak との一致は model の中で GPU で数える)
    am = np.array([_MONO.get(a.GetSymbol(), a.GetMass()) + a.GetTotalNumHs() * _MONO['H'] for a in m.GetAtoms()])
    fr = []
    for b in m.GetBonds():
        if b.IsInRing():
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        side = D[i] < D[j]                  # 木の結合なので i の側 = i に近い原子
        mi = float(am[side].sum()); fr += [mi, float(am.sum()) - mi]
    fr = np.array(sorted(set(np.round(fr, 5)))[:MAX_FRAGS] if fr else [float(am.sum())], np.float32)
    return dict(atoms=A, edges=np.array(E, np.int16).reshape(-1, 2), btype=np.array(B, np.int8), spd=spd, frag=fr)


def process_peaks(mz, it, prec):
    """前駆体 + 0.5 未満の peak を強度の上位 MAX_PEAKS 本、m/z 順。強度は最大で割る"""
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz < prec + 0.5) & (mz > 1.0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:                  # peak が無い spectrum は前駆体の位置に 1 本 (問いを捨てない、学習の表では assert で数える)
        return np.array([prec], np.float32), np.array([1.0], np.float32)
    if len(mz) > MAX_PEAKS:
        o = np.argsort(-it)[:MAX_PEAKS]; mz, it = mz[o], it[o]
    o = np.argsort(mz)
    return mz[o].astype(np.float32), (it[o] / it.max()).astype(np.float32)


def inst_class(s):
    s = str(s).lower()
    if 'tims' in s:
        return 0
    if any(k in s for k in ('orbi', 'ft', 'exactive', 'qe')):
        return 1
    if 'tof' in s:
        return 2
    return 3


def meta_ids(adduct, mode, inst):
    a = ADDUCTS.index(adduct) if adduct in ADDUCTS else len(ADDUCTS)
    return a, int(str(mode).lower().startswith('neg')), inst_class(inst)


# ---------------------------------------------------------------- torch の部分
def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def build_model(d=256, heads=8, layers=4, spec_layers=2, mp_layers=3, dropout=0.1):
    torch, nn, F = _torch()

    def fourier(x, n=32, lo=1e-2, hi=1e3):
        """m/z (Da) を対数間隔の周期の正弦で埋め込む (0.01〜1000 Da の周期)"""
        f = torch.exp(torch.linspace(math.log(2 * math.pi / hi), math.log(2 * math.pi / lo), n, device=x.device))
        a = x.unsqueeze(-1) * f
        return torch.cat([a.sin(), a.cos()], -1)

    class Block(nn.Module):
        def __init__(self, cross):
            super().__init__()
            self.n1 = nn.LayerNorm(d); self.sa = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
            self.cross = cross
            if cross:
                self.n2 = nn.LayerNorm(d); self.ca = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
            self.n3 = nn.LayerNorm(d); self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))

        def forward(self, x, mask_bias=None, pad=None, mem=None, mem_pad=None):
            h = self.n1(x)
            if mask_bias is not None:      # (B*H, L, L) の加法の bias (pad の列は −inf を含む)
                x = x + self.sa(h, h, h, attn_mask=mask_bias, need_weights=False)[0]
            else:
                x = x + self.sa(h, h, h, key_padding_mask=pad, need_weights=False)[0]
            if self.cross:
                h = self.n2(x)
                x = x + self.ca(h, mem, mem, key_padding_mask=mem_pad, need_weights=False)[0]
            return x + self.ff(self.n3(x))

    class XEnc(nn.Module):
        def __init__(self):
            super().__init__()
            # spectrum
            self.peak = nn.Sequential(nn.Linear(64 + 64 + 1, d), nn.GELU(), nn.Linear(d, d))
            self.prec = nn.Sequential(nn.Linear(64 + 1, d), nn.GELU(), nn.Linear(d, d))
            self.e_add = nn.Embedding(len(ADDUCTS) + 1, d); self.e_mode = nn.Embedding(2, d); self.e_inst = nn.Embedding(len(INSTS), d)
            self.spec = nn.ModuleList([Block(False) for _ in range(spec_layers)])
            self.n_spec = nn.LayerNorm(d)
            # 構造
            self.e_atom = nn.ModuleList([nn.Embedding(v, d) for v in ATOM_VOCAB])
            self.e_bond = nn.Embedding(5, d)
            self.mp = nn.ModuleList([nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)) for _ in range(mp_layers)])
            self.mp_n = nn.ModuleList([nn.LayerNorm(d) for _ in range(mp_layers)])
            self.spd_bias = nn.Embedding(MAX_SPD + 3, heads)          # MAX_SPD + 2 = 断片の token が絡む対
            self.frag = nn.Sequential(nn.Linear(64 + 2 * len(H_SHIFTS), d), nn.GELU(), nn.Linear(d, d))
            self.e_tok = nn.Embedding(2, d)                              # 0 = 原子・1 = 断片
            self.blocks = nn.ModuleList([Block(True) for _ in range(layers)])
            self.n_out = nn.LayerNorm(d)
            self.pool = nn.Linear(d, 1)
            self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
            self.heads = heads

        def encode_spec(self, b):
            """b: mz (S,P)・it (S,P)・ppad (S,P) True = pad・prec (S,)・add・mode・inst (S,)・ce (S,) → mem (S,P+1,d), mem_pad"""
            mz, it, prec = b['mz'], b['it'], b['prec']
            nl = (prec.unsqueeze(1) - mz).clamp(min=0)
            x = self.peak(torch.cat([fourier(mz), fourier(nl), it.unsqueeze(-1).sqrt()], -1))
            ce = torch.where(b['ce'] > 0, b['ce'] / 100.0, torch.full_like(b['ce'], -1.0))
            p = self.prec(torch.cat([fourier(prec), ce.unsqueeze(-1)], -1)) + self.e_add(b['add']) + self.e_mode(b['mode']) + self.e_inst(b['inst'])
            x = torch.cat([p.unsqueeze(1), x], 1)
            pad = torch.cat([torch.zeros_like(b['ppad'][:, :1]), b['ppad']], 1)
            for blk in self.spec:
                x = blk(x, pad=pad)
            return self.n_spec(x), pad

        def forward(self, b, mem=None, mem_pad=None):
            """b の構造側: atoms (C,A,7)・apad (C,A)・spd (C,A,A)・edges (E,2) (連結の原子番号)・btype (E,)・c2s (C,) = 候補 → spectrum の行。返り値 (C,)"""
            if mem is None:
                mem, mem_pad = self.encode_spec(b)
            C, A = b['apad'].shape
            x = sum(e(b['atoms'][..., i]) for i, e in enumerate(self.e_atom))
            flat = x.reshape(C * A, -1)
            src, dst = b['edges'][:, 0], b['edges'][:, 1]
            eb = self.e_bond(b['btype'])
            for lin, nrm in zip(self.mp, self.mp_n):
                msg = torch.zeros_like(flat).index_add_(0, dst, (flat[src] + eb).to(flat.dtype))
                flat = flat + lin(nrm(flat + msg))
            x = flat.reshape(C, A, -1) + self.e_tok.weight[0]
            # 断片の token: 中性の質量 m に対し、ion = m ± 1.00728 (mode) + h × 1.00783 (h = −2..2) の peak の最大強度 (許容 max(0.005 Da, 15 ppm))
            fr, fpad = b['frag'], b['fpad']
            mzc, itc, ppc = b['mz'][b['c2s']], b['it'][b['c2s']], b['ppad'][b['c2s']]
            sgn = 1.0 - 2.0 * b['mode'][b['c2s']].float()                         # pos +1・neg −1
            hs = torch.tensor(H_SHIFTS, device=fr.device, dtype=fr.dtype)
            ion = fr.unsqueeze(-1) + sgn[:, None, None] * 1.007276 + hs * 1.007825   # (C,F,K)
            dif = (ion.unsqueeze(-1) - mzc[:, None, None, :]).abs()                 # (C,F,K,P)
            tol = torch.clamp(ion.unsqueeze(-1) * 15e-6, min=0.005)
            hit = (dif < tol) & ~ppc[:, None, None, :]
            mi = (hit.to(itc.dtype) * itc[:, None, None, :]).amax(-1)              # (C,F,K)
            hitc = (hit.any(-1)).to(itc.dtype)
            xf = self.frag(torch.cat([fourier(fr), mi.sqrt(), hitc], -1)) + self.e_tok.weight[1]
            x = torch.cat([x, xf.to(x.dtype)], 1)
            Fm = fr.shape[1]
            spd = torch.full((C, A + Fm, A + Fm), MAX_SPD + 2, dtype=torch.long, device=x.device)
            spd[:, :A, :A] = b['spd'].long()
            kpad = torch.cat([b['apad'], fpad], 1)
            bias = self.spd_bias(spd).permute(0, 3, 1, 2)
            bias = bias.masked_fill(kpad[:, None, None, :], float('-inf'))
            bias = bias.reshape(C * self.heads, A + Fm, A + Fm).to(x.dtype)
            m, mp = mem[b['c2s']], mem_pad[b['c2s']]
            for blk in self.blocks:
                x = blk(x, mask_bias=bias, mem=m, mem_pad=mp)
            x = self.n_out(x)
            keep = (~kpad).unsqueeze(-1).to(x.dtype)
            mean = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
            w = self.pool(x).squeeze(-1).masked_fill(kpad, float('-inf')).softmax(-1).unsqueeze(-1)
            att = (x * w).sum(1)
            return self.head(torch.cat([mean, att], -1)).squeeze(-1)

    return XEnc()


class Store:
    """mols.npz・*_spec.npz を持って、候補の行と spectrum の行から batch の tensor (numpy) を組む"""

    def __init__(self, mols, spec):
        self.M = {k: mols[k] for k in mols.files}
        self.S = {k: spec[k] for k in spec.files}

    def mol(self, i):
        a0, a1 = self.M['a_ptr'][i], self.M['a_ptr'][i + 1]
        e0, e1 = self.M['e_ptr'][i], self.M['e_ptr'][i + 1]
        s0, s1 = self.M['s_ptr'][i], self.M['s_ptr'][i + 1]
        n = a1 - a0
        f0, f1 = self.M['f_ptr'][i], self.M['f_ptr'][i + 1]
        return self.M['atoms'][a0:a1], self.M['edges'][e0:e1], self.M['btype'][e0:e1], self.M['spd'][s0:s1].reshape(n, n), self.M['frag'][f0:f1]

    def batch(self, spec_rows, cand_mols, c2s):
        """spec_rows: spectrum の行 (S,)・cand_mols: 候補の mol の行 (C,)・c2s: 候補 → spec_rows の位置 (C,)"""
        S = self.S
        P = max(int(S['p_ptr'][r + 1] - S['p_ptr'][r]) for r in spec_rows)
        ns = len(spec_rows)
        mz = np.zeros((ns, P), np.float32); it = np.zeros((ns, P), np.float32); ppad = np.ones((ns, P), bool)
        for j, r in enumerate(spec_rows):
            p0, p1 = S['p_ptr'][r], S['p_ptr'][r + 1]
            mz[j, :p1 - p0] = S['mz'][p0:p1]; it[j, :p1 - p0] = S['it'][p0:p1]; ppad[j, :p1 - p0] = False
        ms = [self.mol(i) for i in cand_mols]
        A = max(m[0].shape[0] for m in ms)
        C = len(ms)
        atoms = np.zeros((C, A, 7), np.int64); apad = np.ones((C, A), bool); spd = np.full((C, A, A), MAX_SPD + 1, np.uint8)
        Fm = max(m[4].shape[0] for m in ms)
        frag = np.zeros((C, Fm), np.float32); fpad = np.ones((C, Fm), bool)
        edges, btype = [], []
        for c, (a, e, bt, sp, fr) in enumerate(ms):
            n = a.shape[0]
            atoms[c, :n] = a; apad[c, :n] = False; spd[c, :n, :n] = sp
            frag[c, :len(fr)] = fr; fpad[c, :len(fr)] = False
            edges.append(e.astype(np.int64) + c * A); btype.append(bt)
        rs = np.asarray(spec_rows)
        return dict(mz=mz, it=it, ppad=ppad, prec=S['prec'][rs], add=S['add'][rs], mode=S['mode'][rs], inst=S['inst'][rs], ce=S['ce'][rs],
                    atoms=atoms, apad=apad, spd=spd, frag=frag, fpad=fpad, edges=np.concatenate(edges) if edges else np.zeros((0, 2), np.int64),
                    btype=np.concatenate(btype).astype(np.int64), c2s=np.asarray(c2s, np.int64))
