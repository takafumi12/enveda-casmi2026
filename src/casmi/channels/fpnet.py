"""FPNet: spectrum → ECFP4 2048 bit の logits (peak 集合の Transformer)。

入力 token = peak (m/z の正弦波埋め込み + √強度) と precursor token (precursor m/z・極性・adduct)。
学習は bit ごとの BCE、val の BCE 最小で保存 (best-by-val — survey: 過学習で 0.457 → 0.127)。
候補の採点は Bernoulli 対数尤度 Σ_b [z_b log σ(l_b) + (1 − z_b) log σ(−l_b)] (公開 f·z と同順の Bayes 対数尤度)。

公開 A の FPNet は 6,930 bit (ECFP4‖ECFP6‖RDKitFP‖MACCS の頻度選別) を ±10 ppm 同窓 decoy との softmax CE で学習。
ここは ECFP4 2048 bit + BCE で代用 (PROP-002 §6 に差分として明記)。
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from casmi.fp import loglik  # noqa: F401  (採点関数は torch 不要なので casmi.fp に置く)

MAX_PEAKS = 128
ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
           "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
ADDUCT_ID = {a: i + 1 for i, a in enumerate(ADDUCTS)}  # 0 = その他


def mz_embed(mz: torch.Tensor, dim: int) -> torch.Tensor:
    """m/z (Da) → 正弦波埋め込み。波長 0.01-2000 Da の対数等間隔。"""
    half = dim // 2
    lam = torch.exp(torch.linspace(math.log(0.01), math.log(2000.0), half, device=mz.device))
    ang = 2 * math.pi * mz[..., None] / lam
    return torch.cat([torch.sin(ang), torch.cos(ang)], -1)


class FPNet(nn.Module):
    def __init__(self, n_bits: int = 2048, d: int = 256, layers: int = 4, heads: int = 8):
        super().__init__()
        self.d = d
        self.peak_in = nn.Linear(d + 1, d)
        self.prec_in = nn.Linear(d + 2, d)
        self.adduct = nn.Embedding(len(ADDUCTS) + 1, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, n_bits))

    def forward(self, mz, it, mask, prec, pol, add):
        """mz/it/mask: [B, P] (mask True = 有効 peak)、prec: [B]、pol: [B] (1 = 正)、add: [B] long。"""
        x = self.peak_in(torch.cat([mz_embed(mz, self.d), it[..., None]], -1))
        p = self.prec_in(torch.cat([mz_embed(prec, self.d), pol[:, None].float(), (prec / 1000.0)[:, None]], -1))
        p = p + self.adduct(add)
        h = torch.cat([p[:, None, :], x], 1)
        m = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
        h = self.enc(h, src_key_padding_mask=~m)
        return self.head(h[:, 0])


def batchify(mz_list, it_list):
    """可変長 peak → [B, MAX_PEAKS] の pad 配列。強度は spectrum 内で最大 1 に。"""
    B = len(mz_list)
    mz = np.zeros((B, MAX_PEAKS), np.float32)
    it = np.zeros((B, MAX_PEAKS), np.float32)
    mask = np.zeros((B, MAX_PEAKS), bool)
    for i, (m, w) in enumerate(zip(mz_list, it_list)):
        n = min(len(m), MAX_PEAKS)
        if n == 0:
            continue
        mz[i, :n] = m[:n]
        it[i, :n] = w[:n] / max(float(w[:n].max()), 1e-6)
        mask[i, :n] = True
    return mz, it, mask
