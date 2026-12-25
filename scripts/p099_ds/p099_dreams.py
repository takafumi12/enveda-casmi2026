"""DreaMS (Bushuiev et al., Nat Biotech 2025) の backbone の推論・fine-tune 用の自前実装 (PROP-038)。

原典: github pluskal-lab/DreaMS (MIT、commit dbec3a0、`data/external/dreams/DreaMS`) の
`dreams/models/dreams/{dreams,layers}.py`・`layers/{feed_forward,fourier_features}.py`・`utils/data.py` を読んで書き直した。
構造の参照に hengck23/hengck23-dreams-enveda-casmi26 の `dreams_minimal_model.py` (MIT) も使った。
重みは `ssl_model.ckpt` (Zenodo 10997887 CC BY 4.0 / HF roman-bushuiev/DreaMS MIT、GeMS だけで自己教師あり学習)。

原典との違いは 1 点だけ: graphormer の距離 Σ_k (f_ik − f_jk) を (B, N, N, 980) のテンソルを作らずに s_i − s_j (s = Σ_k f_k) で計算する
(数式として同一。`p038_identity.py` で原典どおりの式との数値一致を assert)。
注意 mask は原典の向き (padding の **query 行**を −1e9 で埋める = その行は一様、padding は key として残る) をそのまま再現する。
前処理 (`preprocess`) は原典の SpectrumPreprocessor (DataFormatA): 強度上位 n 本 (m/z 順を保つ) → 0 埋め → 基準 peak で相対強度
→ 先頭に [precursor m/z, 1.1]。ssl_model の学習は正イオン (charge 1)・precursor ≤ 1000 (DataFormatA) なので、その外には使わない。
"""
from __future__ import annotations

import math
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_PEAK, D_FOURIER, D_MODEL = 44, 980, 1024
N_LAYERS, N_HEADS = 7, 8
MAX_MZ, X_MIN = 1000.0, 1e-4
PREC_INTENS = 1.1
SSL_CKPT_BYTES = 1_392_710_212
N_PEAKS = 100  # 原典 api.py の推論・fine-tune の既定 (ssl の学習は 60)


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, st):
        self.__dict__["_state"] = st


class _Unpickler(pickle.Unpickler):
    """dreams パッケージを入れずに Lightning の ckpt を開く (見つからない class は空の stub に)。"""

    def find_class(self, mod, name):
        try:
            return super().find_class(mod, name)
        except (ImportError, AttributeError):
            return type(name, (_Stub,), {})


class _PM:
    Unpickler = _Unpickler

    @staticmethod
    def load(f, **k):
        return _Unpickler(f, **k).load()


def load_ckpt(path: str) -> dict:
    """信頼できる公式 ckpt 専用 (weights_only=False)。返り値は ckpt の dict。"""
    import os

    # 正本は data/external/dreams/hf/ssl_model.ckpt (md5 4deee91d…8f50 = Zenodo 10997887)。途中までの DL を読まないようにサイズで止める
    assert os.path.getsize(path) == SSL_CKPT_BYTES, f"ssl_model.ckpt のサイズが違う: {path} ({os.path.getsize(path):,} B)"
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=_PM)


def _ff(in_dim, out_dim, hidden, depth, act_last=True, dropout=0.1):
    layers = []
    for i in range(depth):
        d1 = in_dim if i == 0 else hidden
        d2 = out_dim if i == depth - 1 else hidden
        layers.append(nn.Linear(d1, d2))
        if i != depth - 1:
            layers.append(nn.Dropout(dropout))
        if i != depth - 1 or act_last:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class FF(nn.Module):
    def __init__(self, *a, **k):
        super().__init__()
        self.ff = _ff(*a, **k)

    def forward(self, x):
        return self.ff(x)


class Fourier(nn.Module):
    """strategy = lin_float_int (x_min = 1e-4、x_max = 1000)、cos ‖ sin。"""

    def __init__(self):
        super().__init__()
        b = [1 / (X_MIN * i) for i in range(2, math.ceil(1 / X_MIN), 2)] + [1 / i for i in range(2, math.ceil(MAX_MZ))]
        self.b = nn.Parameter(torch.tensor(b).unsqueeze(0), requires_grad=False)

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):  # 位相は 1e7 rad 台になるので float32 (原典の学習精度) で
            x = 2 * torch.pi * x.float() @ self.b.float()
            return torch.cat((torch.cos(x), torch.sin(x)), dim=-1)


class Att(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.empty(4 * D_MODEL, D_MODEL))
        self.hd = D_MODEL // N_HEADS

    def forward(self, x, bias, qpad):
        B, N, _ = x.shape
        q, k, v = F.linear(x, self.weights[:3 * D_MODEL]).chunk(3, dim=-1)
        q, k, v = (t.reshape(B, N, N_HEADS, self.hd).transpose(1, 2) for t in (q, k, v))
        a = (q @ k.transpose(-2, -1)).float() * self.hd ** -0.5 + bias.unsqueeze(1)
        a = a.masked_fill(qpad[:, None, :, None], -1e9)
        a = F.dropout(F.softmax(a, dim=-1), p=0.1, training=self.training).to(v.dtype)
        o = (a @ v).transpose(1, 2).reshape(B, N, D_MODEL)
        return F.linear(o, self.weights[3 * D_MODEL:])


class FFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj = nn.Linear(D_MODEL, 4 * D_MODEL, bias=False)
        self.out_proj = nn.Linear(4 * D_MODEL, D_MODEL, bias=False)

    def forward(self, x):
        return self.out_proj(F.dropout(F.relu(self.in_proj(x)), p=0.1, training=self.training))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.atts = nn.ModuleList([Att() for _ in range(N_LAYERS)])
        self.ffs = nn.ModuleList([FFN() for _ in range(N_LAYERS)])
        self.scales = nn.ModuleList([nn.LayerNorm(D_MODEL) for _ in range(2 * N_LAYERS + 1)])

    def forward(self, x, qpad, bias):
        x = F.dropout(x, p=0.1, training=self.training)
        for i in range(N_LAYERS):
            x = x + F.dropout(self.atts[i](self.scales[2 * i](x), bias, qpad), p=0.1, training=self.training)
            x = x + F.dropout(self.ffs[i](self.scales[2 * i + 1](x)), p=0.1, training=self.training)
        return self.scales[-1](x)


class DreaMS(nn.Module):
    """spec (B, N, 2) = [raw m/z, 相対強度]、先頭が precursor token → 全 token の出力 (B, N, 1024)。"""

    def __init__(self):
        super().__init__()
        self.fourier_enc = Fourier()
        self.ff_fourier = FF(2 * self.fourier_enc.b.shape[1], D_FOURIER, 512, 5)
        self.ff_peak = FF(2, D_PEAK, D_PEAK, 1)
        self.transformer_encoder = Encoder()
        self.ff_out = None  # ssl の masked m/z head (identity control 用、load_ssl(with_head=True))

    def forward(self, spec):
        qpad = spec[:, :, 0] == 0
        pe = self.ff_peak(spec / spec.new_tensor([MAX_MZ, 1.0]))
        ff = self.ff_fourier(self.fourier_enc(spec[..., [0]]).to(pe.dtype))
        s = ff.float().sum(-1)
        bias = s.unsqueeze(2) - s.unsqueeze(1)  # = graphormer_dists.sum(-1) (原典の (B,N,N,980) を作らない)
        return self.transformer_encoder(torch.cat([pe, ff], dim=-1), qpad, bias)


def load_ssl(path: str, with_head: bool = False) -> DreaMS:
    ck = load_ckpt(path)
    sd = dict(ck["state_dict"])
    sd.pop("fourier_enc.Fourier frequencies")  # 原典は同じ tensor を 2 つの名前で登録している
    head = {k[len("ff_out.ff.0."):]: sd.pop(k) for k in list(sd) if k.startswith("ff_out.")}
    sd.pop("ro_out.weight")
    m = DreaMS()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    assert torch.equal(m.fourier_enc.b.data, ck["state_dict"]["fourier_enc.b"])
    if with_head:
        m.ff_out = nn.Linear(D_MODEL, head["weight"].shape[0])
        m.ff_out.load_state_dict(head)
    return m


def preprocess(mz, it, prec_mz: float, n_peaks: int = N_PEAKS) -> np.ndarray | None:
    """原典の SpectrumPreprocessor (DataFormatA)。peak が無い・強度が全て 0 なら None。返り値 (n_peaks+1, 2) float32。"""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    if len(mz) == 0 or it.max() <= 0:
        return None
    if len(mz) > n_peaks:
        idx = np.sort(np.argsort(it, kind="stable")[-n_peaks:])
        mz, it = mz[idx], it[idx]
    out = np.zeros((n_peaks + 1, 2), np.float32)
    out[0] = (prec_mz, PREC_INTENS)
    out[1:len(mz) + 1, 0] = mz
    out[1:len(mz) + 1, 1] = it / it.max()
    return out


@torch.no_grad()
def embed(model: DreaMS, arr: np.ndarray, bs: int = 512, dtype=torch.bfloat16, dev: str = "cuda") -> np.ndarray:
    """precursor token の出力 (B, 1024) を float16 で返す。"""
    model.eval()
    out = np.zeros((len(arr), D_MODEL), np.float16)
    for s in range(0, len(arr), bs):
        x = torch.from_numpy(np.ascontiguousarray(arr[s:s + bs])).to(dev)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            h = model(x)[:, 0]
        out[s:s + bs] = h.float().cpu().numpy()
    return out


class FPHead(nn.Module):
    """PROP-038/039 の FP head (scripts/p038_head.py と同じ形): LayerNorm(1024 ‖ adduct 26 ‖ 装置 5 ‖ CE/100) → 2048 → 2048 → 6,930。"""

    def __init__(self, n_ad: int = 26, n_ins: int = 5, n_bits: int = 6930):
        super().__init__()
        self.n_ad, self.n_ins = n_ad, n_ins
        din = D_MODEL + n_ad + n_ins + 1
        self.norm = nn.LayerNorm(din)
        self.mlp = nn.Sequential(nn.Linear(din, 2048), nn.ReLU(), nn.Dropout(0.1), nn.Linear(2048, 2048), nn.ReLU(),
                                 nn.Dropout(0.1), nn.Linear(2048, n_bits))

    def forward(self, h, ad, ins, ce):
        m = torch.cat([h.float(), F.one_hot(ad, self.n_ad).float(), F.one_hot(ins, self.n_ins).float(), (ce / 100.0).unsqueeze(-1)], -1)
        return self.mlp(self.norm(m))


@torch.no_grad()
def fp_logits(t, head_path: str, device: str = "cpu", bs: int = 512):
    """PROP-039 提出用: test 形式の表 (ms2_mzs / ms2_normalized_intensities / precursor_mz / adduct / instrument_type /
    collision_energy_ev / ionization_mode) → D (fine-tune 済み DreaMS + FP head) の logits [len(t), 6930] (float32)。
    D を付けない行 (負イオン・precursor > 1000・peak なし) は NaN。重みは p038_head.py の .pt ({"head", "backbone"}) を strict に読む
    (ssl_model.ckpt は要らない)。返り値の 2 つ目は計数。"""
    from casmi.channels.pubfp import ADDUCT_IX, ADDUCTS, N_BITS_PUB, ce_value, instr_family

    ck = torch.load(head_path, map_location="cpu", weights_only=False)
    bb, head = DreaMS(), FPHead(len(ADDUCTS), 5, N_BITS_PUB)
    bb.load_state_dict(ck["backbone"], strict=True)
    head.load_state_dict(ck["head"], strict=True)
    dev = torch.device(device)
    bb, head = bb.to(dev).eval(), head.to(dev).eval()
    n = len(t)
    L = np.full((n, N_BITS_PUB), np.nan, np.float32)
    xs, ok = [], []
    pos = (t["ionization_mode"] == "positive").to_numpy()
    prec = t["precursor_mz"].to_numpy(float)
    for i, (mz, it) in enumerate(zip(t["ms2_mzs"], t["ms2_normalized_intensities"])):
        if not pos[i] or not (prec[i] <= MAX_MZ):
            continue
        x = preprocess(mz, it, prec[i])
        if x is not None:
            xs.append(x)
            ok.append(i)
    ok = np.asarray(ok, np.int64)
    ad = np.array([ADDUCT_IX.get(a, ADDUCT_IX["<unk>"]) for a in t["adduct"]], np.int64)
    ins = np.array([instr_family(s) for s in t["instrument_type"]], np.int64)
    ce = np.array([ce_value(v) for v in t["collision_energy_ev"]], np.float32)
    use_bf16 = dev.type == "cuda"
    for s in range(0, len(ok), bs):
        k = ok[s:s + bs]
        x = torch.from_numpy(np.stack(xs[s:s + bs])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h = bb(x)[:, 0]
            z = head(h, torch.from_numpy(ad[k]).to(dev), torch.from_numpy(ins[k]).to(dev), torch.from_numpy(ce[k]).to(dev))
        L[k] = z.float().cpu().numpy()
    stats = {"dreams_rows": int(len(ok)), "dreams_rows_pos": int(pos.sum()), "dreams_rows_total": int(n)}
    assert len(ok) == 0 or np.isfinite(L[ok]).all(), "D の logits に非有限"
    return L, stats
