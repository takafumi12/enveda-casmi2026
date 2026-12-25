"""公開 FPNet 対 (prvsiyan/casmi26-fp-models-v2、CC0) を A の FPNet 特徴に差し込むための推論部 (PROP-008 P1)。

- 重みは公開 Dataset の `fp_single_s2.pt` (1 spectrum ずつ学習) と `fp_merged_m1.pt` (同構造 2-4 spectrum を融合して学習)。
  module の構造と引数名は checkpoint の state_dict に合わせてある (読み込みに必要な範囲。公開 NB l.1076-1108 の仕様を読んで再実装)
- 出力 bit = ECFP4(4096)‖ECFP6(4096)‖RDKitFP(2048, maxPath 6)‖MACCS(167) の連結から公開 `fp_bits.npy` の 6,930 bit を選んだもの
- 1 分子の logits = 0.5·(single model の spectrum 平均 + merged model の融合 1 本)。spectrum j の logits を
  0.5·(single_j + merged) と置くと、spectrum 平均は公開 NB の 2 視点平均と一致する (A の fp_ll_mean = 公開の f·z + 定数)
"""
from __future__ import annotations

import math

import numpy as np

N_BITS_PUB = 6930
MAX_PEAKS = 128
ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+",
           "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-", "[M+Cl]-", "[M]-",
           "[M+2H]2+", "[M-2H]-", "[2M+H]+", "[2M+Na]+", "[2M+NH4]+", "[2M-H]-", "[2M+K]+",
           "[2M+CH2O2-H]-", "[2M+C2H4O2-H]-", "[2M+Na-2H]-", "[M+Na-2H]-", "[M-H2O]+", "<unk>"]
ADDUCT_IX = {a: i for i, a in enumerate(ADDUCTS)}


def instr_family(s) -> int:
    """装置名 → 0 timsTOF / 1 Orbitrap 系 / 2 その他 TOF / 3 trap・QqQ / 4 不明。"""
    if s is None or (isinstance(s, float) and not np.isfinite(s)):
        return 4
    t = str(s).lower()
    if "timstof" in t:
        return 0
    if any(k in t for k in ("orbitrap", "qft", "ftms", "hybrid ft", "itft", "exactive")):
        return 1
    if "tof" in t:
        return 2
    if "trap" in t or "qq" in t:
        return 3
    return 4


def ce_value(v) -> float:
    """collision_energy_ev (list or scalar) → 平均。欠測は 25 eV。"""
    try:
        a = np.atleast_1d(np.asarray(v, float))
        a = a[np.isfinite(a)]
        return float(a.mean()) if len(a) else 25.0
    except (TypeError, ValueError):
        return 25.0


def prep_peaks(mz, it, prec_mz: float, floor: float = 1e-3, win: float = 50.0, per_win: int = 8):
    """precursor+1.5 Da 超と相対 floor 未満を除き、128 本を超えれば 50 Da 窓ごと上位 8 本 → 強度順で 128 本に。m/z 昇順、√(相対強度)。"""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    keep = mz <= prec_mz + 1.5
    mz, it = mz[keep], it[keep]
    if len(mz) == 0 or it.max() <= 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    keep = it >= floor * it.max()
    mz, it = mz[keep], it[keep]
    if len(mz) > MAX_PEAKS:
        order = np.argsort(-it)
        bucket = (mz // win).astype(np.int64)
        cnt, sel = {}, []
        for i in order:
            c = cnt.get(bucket[i], 0)
            if c < per_win:
                cnt[bucket[i]] = c + 1
                sel.append(i)
        sel = np.array(sel, np.int64)
        if len(sel) > MAX_PEAKS:
            sel = sel[np.argsort(-it[sel])[:MAX_PEAKS]]
        elif len(sel) < MAX_PEAKS:
            chosen = set(sel.tolist())
            rest = np.array([i for i in order if i not in chosen], np.int64)
            sel = np.concatenate([sel, rest[:MAX_PEAKS - len(sel)]])
        mz, it = mz[sel], it[sel]
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    return mz.astype(np.float32), np.sqrt(it / it.max()).astype(np.float32)


def merge_peaks(mz_list, it_list):
    """分子の全 spectrum を 1 本に (spectrum ごとに最大 1 へ規格化、0.005 Da 未満の近接は強い方を残す)。"""
    mz = np.concatenate([np.asarray(m, float) for m in mz_list])
    it = np.concatenate([np.asarray(i, float) / max(float(np.max(i)) if len(i) else 0.0, 1e-9) for i in it_list])
    o = np.argsort(mz)  # 既定の並べ替え (公開 NB と同じ。同 m/z の順で近接除去の結果が変わる)
    mz, it = mz[o], it[o]
    keep = np.ones(len(mz), bool)
    for j in range(1, len(mz)):
        if mz[j] - mz[j - 1] < 0.005:
            if it[j] >= it[j - 1]:
                keep[j - 1] = False
            else:
                keep[j] = False
    return mz[keep], it[keep]


def build_net(nbits: int, d: int, layers: int, heads: int = 8, drop: float = 0.1):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SinEmb(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.register_buffer("inv", torch.zeros(dim // 2))  # 値は checkpoint から読む

        def forward(self, x):
            a = x.unsqueeze(-1) * self.inv
            return torch.cat([torch.sin(a), torch.cos(a)], -1)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
            self.drop = nn.Dropout(drop)

        def forward(self, x, pad):
            B, N, D = x.shape
            q, k, v = self.qkv(self.n1(x)).view(B, N, 3, heads, D // heads).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=(~pad)[:, None, None, :])
            x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, N, D)))
            return x + self.drop(self.ff(self.n2(x)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.mz_emb, self.nl_emb, self.prec_emb = SinEmb(d), SinEmb(d), SinEmb(d)
            self.pk = nn.Linear(2 * d + 1, d)
            self.ad = nn.Embedding(len(ADDUCTS), d)
            self.ins = nn.Embedding(5, d)
            self.gl = nn.Linear(d + 3, d)
            self.blocks = nn.ModuleList([Block() for _ in range(layers)])
            self.norm = nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Linear(2 * d, 2048), nn.GELU(), nn.Dropout(drop), nn.Linear(2048, nbits))

        def forward(self, mz, it, pad, prec, ad, ins, ce, mode):
            B = mz.shape[0]
            nl = (prec[:, None] - mz).clamp(min=0)
            p = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(nl), it.unsqueeze(-1)], -1))
            g = self.gl(torch.cat([self.prec_emb(prec), (ce / 100.0).unsqueeze(-1), mode.unsqueeze(-1),
                                   torch.log1p(prec).unsqueeze(-1) / 10.0], -1)) + self.ad(ad) + self.ins(ins)
            x = torch.cat([g.unsqueeze(1), p], 1)
            pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], 1)
            for b in self.blocks:
                x = b(x, pad)
            x = self.norm(x)
            msk = (~pad[:, 1:]).float().unsqueeze(-1)
            mean = (x[:, 1:] * msk).sum(1) / msk.sum(1).clamp(min=1)
            return self.head(torch.cat([x[:, 0], mean], -1))

    return Net()


def load_pair(single_path, merged_path, device="cpu", nbits: int = N_BITS_PUB):
    """(single net, merged net)。state_dict は strict で読む (形が合わなければ例外)。"""
    import torch

    nets = []
    for p in (single_path, merged_path):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        assert ck["nbits"] == nbits, (ck["nbits"], nbits)  # PROP-096: Ahmed の 10,226 bit 版 (Q) も読めるように
        net = build_net(ck["nbits"], ck["d"], ck["layers"])
        n_ins = ck["model"]["ins.weight"].shape[0]
        if n_ins != net.ins.num_embeddings:  # PROP-140: Q_ps は擬似の装置の印 (5) を足して 6 行。実測の問いは 0〜4 だけを引く
            net.ins = torch.nn.Embedding(n_ins, ck["d"])
        net.load_state_dict(ck["model"], strict=True)
        nets.append(net.to(device).eval())
    return nets


def _forward(net, peaks, prec, adduct, ins, ce, mode, device, bs=256):
    """peaks: [(mz, it)] (prep 済み)。空の peak list は呼ぶ側で除く。→ logits [B, nbits] (fp32)。"""
    import torch

    out = []
    for s in range(0, len(peaks), bs):
        P = peaks[s:s + bs]
        B, N = len(P), max(len(a) for a, _ in P)
        mz = np.zeros((B, N), np.float32)
        it = np.zeros((B, N), np.float32)
        pad = np.ones((B, N), bool)
        for i, (a, b) in enumerate(P):
            mz[i, :len(a)], it[i, :len(b)], pad[i, :len(a)] = a, b, False
        T = lambda x: torch.as_tensor(np.asarray(x), device=device)  # noqa: E731
        with torch.no_grad():
            z = net(T(mz), T(it), T(pad), T(np.asarray(prec[s:s + bs], np.float32)),
                    T(np.asarray(adduct[s:s + bs], np.int64)), T(np.asarray(ins[s:s + bs], np.int64)),
                    T(np.asarray(ce[s:s + bs], np.float32)), T(np.asarray(mode[s:s + bs], np.float32)))
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


def pair_logits(groups, nets, device="cpu", nbits: int = N_BITS_PUB):
    """groups: 分子ごとの spectrum 表 (DataFrame の list。列 ms2_mzs / ms2_normalized_intensities / precursor_mz / adduct /
    instrument_type / collision_energy_ev / ionization_mode)。
    → spectrum ごとの logits [Σ 行数, nbits] (groups の行順)。spectrum j = 0.5·(single_j + merged(分子))。
    prep で空になった spectrum は single 側を分子の他 spectrum の平均で埋める (分子の全 spectrum が空なら merged のみ、両方空なら 0 = FPNet 特徴が全候補で同値)。
    返り値の 2 つ目は計数 (空 spectrum・空分子)。"""
    single, merged = nets
    sp, sm, sa, si, sc, so, owner = [], [], [], [], [], [], []
    mp, mm, ma, mi, mc, mo, mown = [], [], [], [], [], [], []
    n_rows = 0
    offs = []
    for gi, g in enumerate(groups):
        offs.append(n_rows)
        rows = list(g.itertuples(index=False))
        for j, r in enumerate(rows):
            a, b = prep_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
            if len(a):
                sp.append((a, b))
                sa.append(ADDUCT_IX.get(r.adduct, ADDUCT_IX["<unk>"]))
                si.append(instr_family(r.instrument_type))
                sc.append(ce_value(r.collision_energy_ev))
                sm.append(float(r.precursor_mz))
                so.append(1.0 if r.ionization_mode == "positive" else -1.0)
                owner.append(n_rows + j)
        mzm, itm = merge_peaks([r.ms2_mzs for r in rows], [r.ms2_normalized_intensities for r in rows])
        prec = float(np.median([r.precursor_mz for r in rows]))
        a, b = prep_peaks(mzm, itm, prec)
        if len(a):
            mp.append((a, b))
            mm.append(prec)
            ma.append(ADDUCT_IX.get(rows[0].adduct, ADDUCT_IX["<unk>"]))
            mi.append(instr_family(rows[0].instrument_type))
            mc.append(25.0)
            mo.append(float(np.mean([1.0 if r.ionization_mode == "positive" else -1.0 for r in rows])))
            mown.append(gi)
        n_rows += len(rows)
    offs.append(n_rows)
    nb = nbits  # PROP-096: 既定は 6,930 (従来どおり)
    S = np.full((n_rows, nb), np.nan, np.float32)
    if sp:
        S[np.asarray(owner)] = _forward(single, sp, sm, sa, si, sc, so, device)
    M = np.full((len(groups), nb), np.nan, np.float32)
    if mp:
        M[np.asarray(mown)] = _forward(merged, mp, mm, ma, mi, mc, mo, device)
    out = np.zeros((n_rows, nb), np.float32)
    stats = {"empty_spectra": int(np.isnan(S[:, 0]).sum()), "empty_merged": int(np.isnan(M[:, 0]).sum())}
    for gi in range(len(groups)):
        a, b = offs[gi], offs[gi + 1]
        blk = S[a:b]
        ok = ~np.isnan(blk[:, 0])
        if ok.any():
            blk = np.where(ok[:, None], blk, blk[ok].mean(0)[None, :])
        mg = M[gi]
        if ok.any() and not np.isnan(mg[0]):
            out[a:b] = 0.5 * (blk + mg[None, :])
        elif ok.any():
            out[a:b] = blk
        elif not np.isnan(mg[0]):
            out[a:b] = mg[None, :]
        else:
            stats["no_input_molecules"] = stats.get("no_input_molecules", 0) + 1
            stats["no_input_rows"] = stats.get("no_input_rows", 0) + (b - a)
    return out, stats


# ---------------------------------------------------------------- 候補側の 6,930 bit
_G = {}


def _fp_one(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

    if "m2" not in _G:
        RDLogger.DisableLog("rdApp.*")
        _G["m2"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
        _G["m3"] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
        _G["rk"] = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    return np.concatenate([_G["m2"].GetFingerprintAsNumPy(m).astype(np.uint8),
                           _G["m3"].GetFingerprintAsNumPy(m).astype(np.uint8),
                           _G["rk"].GetFingerprintAsNumPy(m).astype(np.uint8),
                           np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)])


def _init_bits(bits):
    _G["bits"] = bits


def _fp_sel(smi):
    f = _fp_one(smi)
    return None if f is None else np.packbits(f[_G["bits"]])


def fingerprints_pub(smiles, bits: np.ndarray, workers: int | None = None, ctx: str = "spawn") -> np.ndarray:
    """SMILES → packbits (big-endian、np.unpackbits(..)[:, :6930] で戻る) [n, 867] uint8。parse 不能は例外。"""
    import os
    from multiprocessing import get_context

    bits = np.asarray(bits)
    assert len(bits) == N_BITS_PUB, len(bits)
    workers = workers or int(os.environ.get("CASMI_MAX_WORKERS", 16))
    with get_context(ctx).Pool(workers, initializer=_init_bits, initargs=(bits,)) as p:
        res = p.map(_fp_sel, list(smiles), chunksize=2000)
    bad = [s for s, r in zip(smiles, res) if r is None]
    assert not bad, f"fingerprint 不能 {len(bad)} 件 (例 {bad[:3]})"
    return np.stack(res)
