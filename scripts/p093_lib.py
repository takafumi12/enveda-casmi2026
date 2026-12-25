"""[PROP-093] 学習した構造距離で engine 2 の類縁の近傍を選び直す部品 (engine 2 に `p093.py` として埋め込む。手元の学習・検査と共通)。

engine 2 の analog_search は query spectrum ごとに窓の代表と cosine (shift 付き entropy 類似度) を取り、spectrum の max を構造の点にする。
ここでは spectrum q ごとに  s_q = (1 − g_q)·C_q + g_q·W_q  に替える:
  C_q = 本線の cosine (窓全体)、W_q = 和集合 (cosine の上位 K ∪ MS2DS の上位 K) の参照だけ mixer の点を cosine の重みの分布に写した値 (外は 0)、
  g_q = ゲート (MS2DS の推定誤差 e が基準の 25 百分位以下で 1、75 百分位以上で 0、間は直線)。
g ≡ 0 なら s_q = C_q (float32 で厳密に同じ) → top_analogs に渡す配列が本線と同じ = 近傍・重み・並びが本線と完全に一致する。
P093_DIR が無ければ何もしない (analogs は本線の analog_search → top_analogs をそのまま呼ぶ)。P093_DIR があって読み込みや自己テストに
失敗したら例外 (黙って g ≡ 0 にしない、設計レビュー R2 B2)。

環境変数: P093_DIR (資産の dir) / P093_FORCE_G0=1 (g ≡ 0 に固定、全部の計算はする — C3 の identity) / P093_STUB=1 (MS2DS と Evaluator を
決定的な乱数射影の代用にする — 取得前の配線の検査専用、提出には使わない)
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

K_UNION = 200            # 方式ごとの上位 K (本線の近傍の数 N_ANALOG = 200 以上が要る: g ≡ 0 の一致の前提)
FEATS = ["c", "m", "c_pct", "m_pct", "c_lrank", "m_lrank", "c_gap", "m_gap", "log_nwin", "dmass", "adm",
         "log_npk_q", "log_npk_r", "same_pol", "e_q", "e_r", "ref_tims", "ref_lib"]
LIBS = ["drug_plus", "enveda-180", "enveda-np-examples", "gnps", "masaryk", "massbank", "mona", "msdial", "pluskal_ms2",
        "riken", "spectraverse"]
STUB_DIM = 32
ST: dict = dict(active=False)


def log(msg):
    print(f"[p093] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------
# MS2DS と Evaluator (STUB は配線の検査専用。本物は取得後に _real_* を書く)
# ------------------------------------------------------------------------------------------------
def _bin_matrix(specs):
    """specs: [(mz, intensity)] → (n, 9900) の疎行列 (0.1 Da、10-1000 m/z、√強度、行で L2 正規化)。STUB 用"""
    from scipy import sparse
    rows, cols, vals = [], [], []
    for i, (mz, it) in enumerate(specs):
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
        k = (mz >= 10.0) & (mz < 1000.0) & (it > 0)
        b = ((mz[k] - 10.0) / 0.1).astype(np.int64); v = np.sqrt(it[k])
        rows.append(np.full(len(b), i)); cols.append(b); vals.append(v)
    r = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    M = sparse.csr_matrix((np.concatenate(vals) if vals else np.zeros(0), (r, np.concatenate(cols) if cols else r)),
                          shape=(len(specs), 9900))
    M.sum_duplicates()
    n = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()); n[n == 0] = 1.0
    return sparse.diags(1.0 / n) @ M


def stub_embed(specs, precs, pols):
    """決定的な乱数射影 (seed 93) — 値に意味は無い。配線と一致の検査専用"""
    rng = np.random.default_rng(93)
    P = rng.standard_normal((9900, STUB_DIM)).astype(np.float32) / np.sqrt(STUB_DIM)
    X = np.asarray(_bin_matrix(specs) @ P, np.float32)
    X[:, 0] += 0.1 * np.asarray(pols, np.float32)
    n = np.linalg.norm(X, axis=1, keepdims=True); n[n == 0] = 1.0
    return (X / n).astype(np.float32)


def stub_err(specs, precs, pols):
    """推定誤差の代用: peak 数が少ないほど大きい"""
    return np.array([1.0 / np.sqrt(1.0 + len(s[0])) for s in specs], np.float32)


def embed(specs, precs, pols):
    """正規化した MS2DS の埋め込み (n, 500)。内積 = MS2DS の点 (cosine)"""
    if ST.get("stub"):
        return stub_embed(specs, precs, pols)
    raw = _ms2ds_raw(specs, precs, pols)
    n = np.linalg.norm(raw, axis=1, keepdims=True); n[n == 0] = 1.0
    return (raw / n).astype(np.float32)


def est_err(specs, precs, pols):
    """Evaluator の推定誤差 e = √max(予測 MSE, 0) (MS2DeepScoreEvaluated.get_embedding_evaluations と同じ式)"""
    if ST.get("stub"):
        return stub_err(specs, precs, pols)
    return _ms2ds_err(_ms2ds_raw(specs, precs, pols))


# ---- MS2DS 2.0 の推論 (ms2deepscore 2.9.0、Apache-2.0、de Jonge et al. の SpectralEncoder・EmbeddingEvaluationModel・
#      InceptionBlock・InceptionModule・vectorize_spectrum を推論に要る分だけ写したもの。重み = Zenodo 17826815 (CC BY 4.0)) ----
_M: dict = {}


def _ms2ds_dir():
    d = ST.get("ms2ds_dir") or (os.path.join(ST["dir"], "ms2ds") if ST.get("dir") else None)
    assert d and os.path.exists(os.path.join(d, "encoder.pt")), f"MS2DS の重みが無い: {d}"
    return d


def _build():
    if _M:
        return
    import torch
    from torch import nn
    import torch.nn.functional as F
    d = _ms2ds_dir()
    st = json.load(open(os.path.join(d, "settings.json"))); es = json.load(open(os.path.join(d, "evaluator_settings.json")))
    assert st["train_binning_layer"] is False and len(st["base_dims"]) == 1 and st["activation_function"] == "relu"
    assert [m[0] for m in st["additional_metadata"]] == ["CategoricalToBinary", "StandardScaler"]
    nb = int((st["max_mz"] - st["min_mz"]) / st["mz_bin_width"])

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.dense_layers = nn.ModuleList([nn.Sequential(nn.Linear(nb + 2, st["base_dims"][0]), nn.ReLU())])
            self.embedding_layer = nn.Sequential(nn.Linear(st["base_dims"][0], st["embedding_dim"]), nn.Tanh())

        def forward(self, x):
            return self.embedding_layer(self.dense_layers[0](x))

    class IncMod(nn.Module):
        def __init__(self, cin, nf, kernel_size=40, use_bottleneck=True):
            super().__init__()
            ks = [max(kernel_size // (2 ** i), 3) for i in range(3)]
            ks = [k - (k % 2 == 0) for k in ks]
            use_bottleneck = use_bottleneck if cin > 1 else False
            self.bottleneck = nn.Conv1d(cin, nf, 1, bias=False) if use_bottleneck else nn.Identity()
            c2 = nf if use_bottleneck else cin
            self.convs = nn.ModuleList([nn.Conv1d(c2, nf, k, padding="same") for k in ks])
            self.maxconvpool = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(cin, nf, 1, bias=False))
            self.bn = nn.BatchNorm1d(nf * 4)

        def forward(self, x):
            b = self.bottleneck(x)
            return F.relu(self.bn(torch.cat([c(b) for c in self.convs] + [self.maxconvpool(x)], dim=1)))

    class IncBlock(nn.Module):
        def __init__(self, cin, nf, depth, kernel_size):
            super().__init__()
            self.depth = depth
            self.inception_modules = nn.ModuleList()
            self.shortcuts = nn.ModuleList()
            for dd in range(depth):
                self.inception_modules.append(IncMod(cin if dd == 0 else nf * 4, nf, kernel_size=kernel_size))
                if dd % 3 == 2:
                    sc_in = cin if dd == 2 else nf * 4
                    self.shortcuts.append(nn.BatchNorm1d(sc_in) if sc_in == nf * 4 else nn.Conv1d(sc_in, nf * 4, 1, padding="same", bias=False))

        def forward(self, x):
            res = x
            for dd in range(self.depth):
                x = self.inception_modules[dd](x)
                if dd % 3 == 2:
                    x = F.relu(x + self.shortcuts[dd // 3](res)); res = x
            return x

    class Evalr(nn.Module):
        def __init__(self):
            super().__init__()
            self.inception_block = IncBlock(1, es["evaluator_num_filters"], es["evaluator_depth"], es["evaluator_kernel_size"])
            self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
            self.fc = nn.Linear(es["evaluator_num_filters"] * 4, 1)

        def forward(self, x):
            return self.fc(self.global_avg_pool(self.inception_block(x)).squeeze(-1))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":   # run_limited は BLAS のスレッドを 1 に固定する → torch は affinity のコア数まで使う
        torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    enc, ev = Enc(), Evalr()
    enc.load_state_dict(torch.load(os.path.join(d, "encoder.pt"), map_location="cpu", weights_only=True), strict=True)
    ev.load_state_dict(torch.load(os.path.join(d, "evaluator.pt"), map_location="cpu", weights_only=True), strict=True)
    enc.to(dev).eval(); ev.to(dev).eval()
    _M.update(torch=torch, enc=enc, ev=ev, dev=dev, st=st, nb=nb)


def _vectorize(mz, it, st, nb):
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    v = np.zeros(nb)
    k = (mz >= st["min_mz"]) & (mz < st["max_mz"])
    if k.any():
        b = ((mz[k] - st["min_mz"]) / st["mz_bin_width"]).astype(np.int64)
        np.maximum.at(v, b, it[k] ** st["intensity_scaling"])
    return v


def _ms2ds_raw(specs, precs, pols, batch=2048):
    """正本の compute_embedding_array と同じ入力: cat([ionmode (正 1・負 0), precursor_mz / 1000], 0.1 Da の bin (bin ごとの最大の強度^0.5))"""
    _build()
    torch = _M["torch"]; st = _M["st"]; nb = _M["nb"]
    sc = st["additional_metadata"][1][1]
    out = []
    for i in range(0, len(specs), batch):
        X = np.zeros((min(batch, len(specs) - i), nb + 2), np.float32)
        for j in range(X.shape[0]):
            mz, it = specs[i + j]
            X[j, 0] = 1.0 if float(pols[i + j]) > 0 else 0.0
            X[j, 1] = (float(precs[i + j]) - sc["mean"]) / sc["standard_deviation"]
            X[j, 2:] = _vectorize(mz, it, st, nb)
        with torch.no_grad():
            out.append(_M["enc"](torch.from_numpy(X).to(_M["dev"])).cpu().numpy())
    return np.vstack(out).astype(np.float32) if out else np.zeros((0, st["embedding_dim"]), np.float32)


def _ms2ds_err(raw, batch=4096):
    _build()
    torch = _M["torch"]
    out = []
    for i in range(0, len(raw), batch):
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(raw[i:i + batch])).reshape(-1, 1, raw.shape[1]).to(_M["dev"])
            out.append(_M["ev"](x).cpu().numpy().ravel())
    mse = np.concatenate(out) if out else np.zeros(0)
    return np.sqrt(np.clip(mse, 0, None)).astype(np.float32)


# ------------------------------------------------------------------------------------------------
# 純粋な部品 (手元の学習と engine で共通)
# ------------------------------------------------------------------------------------------------
def gate(e, lo, hi):
    """e ≤ lo → 1、e ≥ hi → 0、間は直線"""
    assert hi > lo, (lo, hi)
    return np.clip((hi - np.asarray(e, np.float64)) / (hi - lo), 0.0, 1.0)


def topk_stable(v, valid, k):
    """valid の中で v の大きい順 (同点は窓の順) の上位 k の添字"""
    idx = np.flatnonzero(valid)
    o = np.argsort(-v[idx], kind="mergesort")[:k]
    return idx[o]


def rank_desc(v, valid):
    """valid の中の順位 (1 始まり、同点は窓の順)。valid でないものは 0"""
    idx = np.flatnonzero(valid)
    o = np.argsort(-v[idx], kind="mergesort")
    r = np.zeros(len(v), np.int64); r[idx[o]] = np.arange(1, len(idx) + 1)
    return r


def union_features(c, m, valid, q, ref, k=K_UNION):
    """窓の配列 (長さ nwin) → (和集合の添字 (窓の順), 特徴行列 (n_union × len(FEATS)))。
    q: dict(npk, pol, e, target)。ref: dict(nm, npk, pol, e, tims, lib) (窓の配列)。順位・百分位・上位との差は valid の中で計算"""
    c = np.asarray(c, np.float32); m = np.asarray(m, np.float32)
    nv = int(valid.sum())
    if nv == 0:
        return np.zeros(0, np.int64), np.zeros((0, len(FEATS)), np.float32)
    # 並べ替えは方式ごとに 1 回 (topk_stable・rank_desc と同じ結果: 同点は窓の順)
    idx = np.flatnonzero(valid)
    oc = idx[np.argsort(-c[idx], kind="mergesort")]; om = idx[np.argsort(-m[idx], kind="mergesort")]
    u = np.union1d(oc[:k], om[:k])
    rk = np.arange(1, len(idx) + 1)
    rcf = np.zeros(len(c), np.int64); rcf[oc] = rk
    rmf = np.zeros(len(m), np.int64); rmf[om] = rk
    rc, rm = rcf[u], rmf[u]
    cmax, mmax = float(c[valid].max()), float(m[valid].max())
    dm = q["target"] - ref["nm"][u]
    X = np.column_stack([
        c[u], m[u], rc / nv, rm / nv, np.log1p(rc), np.log1p(rm), cmax - c[u], mmax - m[u],
        np.full(len(u), np.log1p(nv)), dm, np.abs(dm),
        np.full(len(u), np.log1p(q["npk"])), np.log1p(ref["npk"][u]), (ref["pol"][u] == q["pol"]).astype(np.float32),
        np.full(len(u), q["e"]), ref["e"][u], ref["tims"][u].astype(np.float32), ref["lib"][u].astype(np.float32),
    ]).astype(np.float32)
    return u, X


def qmap_apply(score, qm):
    """mixer の点 → cosine の重みの分布に分位で写す (qm: dict(xs, ys)、xs 昇順)"""
    return np.interp(score, qm["xs"], qm["ys"]).astype(np.float32)


# ------------------------------------------------------------------------------------------------
# engine 2 への接続
# ------------------------------------------------------------------------------------------------
def attach(L, I, train_path):
    """casmi_engine.main の build_index の直後に呼ぶ。P093_DIR が無ければ何もしない"""
    d = os.environ.get("P093_DIR")
    if not d:
        ST.clear(); ST.update(active=False)
        return
    t0 = time.time()
    ST.clear()
    ST.update(active=True, dir=d, stub=os.environ.get("P093_STUB") == "1", force_g0=os.environ.get("P093_FORCE_G0") == "1",
              n_mol=0, n_spec=0, n_spec_gpos=0, n_mol_gpos=0, n_mol_changed=0, _mol=None)
    meta = json.load(open(os.path.join(d, "p093_meta.json")))
    assert meta.get("stub", False) == ST["stub"], ("資産と P093_STUB の食い違い", meta.get("stub"), ST["stub"])
    ST["meta"] = meta
    ST["qm"] = {k: np.asarray(v, np.float64) for k, v in json.load(open(os.path.join(d, "qmap.json"))).items()}
    gj = json.load(open(os.path.join(d, "gate.json"))); ST["g_lo"], ST["g_hi"] = float(gj["lo"]), float(gj["hi"])
    import lightgbm as lgb
    ST["mixer"] = lgb.Booster(model_file=os.path.join(d, "mixer.txt"))
    assert ST["mixer"].num_feature() == len(FEATS), (ST["mixer"].num_feature(), len(FEATS))
    # 参照 (代表) の表: train の行番号 → 埋め込み・推定誤差。代表が全部そろっているか (C6)
    rep_rows = np.unique(np.concatenate([I[k]["rep"] for k in ("all", "pos", "neg")]))
    n = len(L["prec"])
    if ST["stub"]:
        specs = [(L["mz"][L["off"][r]:L["off"][r + 1]], L["it"][L["off"][r]:L["off"][r + 1]]) for r in rep_rows]
        emb = stub_embed(specs, L["prec"][rep_rows], L["pol"][rep_rows]); err = stub_err(specs, None, None)
        rows = rep_rows
    else:
        z = np.load(os.path.join(d, "ref_emb.npz"))
        rows, emb, err = z["rows"], z["emb"], z["err"]
    pos = np.full(n, -1, np.int64); pos[rows] = np.arange(len(rows))
    miss = int((pos[rep_rows] < 0).sum())
    assert miss == 0, f"同梱の参照に無い代表が {miss} 本 (C6: train の版か代表の選び方が違う)"
    ST.update(pos=pos, emb=emb if emb.dtype == np.float16 else np.asarray(emb, np.float32), err=np.asarray(err, np.float32))
    import pyarrow.parquet as pq
    lib = pq.read_table(train_path, columns=["ingest_lib"]).column(0).to_pylist()
    assert len(lib) == n, (len(lib), n)
    code = {x: i for i, x in enumerate(LIBS)}
    ST["lib"] = np.array([code.get(x, -1) for x in lib], np.int8)
    ST["npk_r"] = {k: np.diff(I[k]["roff"]).astype(np.float32) for k in ("all", "pos", "neg")}
    ST["L"] = L
    # 窓は index の代表の並びで連続 → index ごとに参照の表を代表の並びで持つ (窓は切り出すだけ、写しを作らない)
    ST["byR"] = {}
    for k in ("all", "pos", "neg"):
        rr = I[k]["rep"]; pp = pos[rr]
        ST["byR"][k] = dict(emb=np.ascontiguousarray(ST["emb"][pp], dtype=np.float32), e=ST["err"][pp],
                            pol=L["pol"][rr].astype(np.float32), tims=L["tims"][rr], lib=ST["lib"][rr])
    selftest(d)
    log(f"LOADED ok (stub={ST['stub']}, force_g0={ST['force_g0']}, refs {len(rows):,}, gate [{ST['g_lo']:.4g}, {ST['g_hi']:.4g}], "
        f"{time.time() - t0:.0f}s)")


def selftest(d):
    """同梱した既知の spectrum の埋め込み・推定誤差・mixer の点・写した重み・g を保存値と照合 (C8)"""
    z = np.load(os.path.join(d, "selftest.npz"), allow_pickle=True)
    specs = [(a, b) for a, b in zip(z["mz"], z["it"])]
    e = embed(specs, z["prec"], z["pol"]); er = est_err(specs, z["prec"], z["pol"])
    assert np.allclose(e, z["emb"], atol=1e-4), ("自己テスト: 埋め込みが保存値と違う", float(np.abs(e - z["emb"]).max()))
    assert np.allclose(er, z["err"], atol=1e-4), ("自己テスト: 推定誤差が保存値と違う", float(np.abs(er - z["err"]).max()))
    sc = ST["mixer"].predict(z["X"])
    assert np.allclose(sc, z["score"], rtol=1e-5, atol=1e-6), ("自己テスト: mixer の点が保存値と違う", float(np.abs(sc - z["score"]).max()))
    assert np.allclose(qmap_apply(sc, ST["qm"]), z["w"], atol=1e-5), "自己テスト: 写した重みが保存値と違う"
    assert np.allclose(gate(er, ST["g_lo"], ST["g_hi"]), z["g"], atol=1e-5), "自己テスト: g が保存値と違う"


def qinfo(specs, keep, precs, pols, target):
    """molecule_channels の Q (keep で絞った後) と同じ並びの query の情報。分子の始まりの印にもする"""
    if not ST.get("active"):
        return None
    _finish_mol()
    sp = [specs[i] for i in keep]
    precs = np.asarray(precs, np.float64); pols = np.asarray(pols, np.float64)
    e = est_err(sp, precs, pols); emb = embed(sp, precs, pols)
    g = np.zeros(len(sp)) if ST["force_g0"] else gate(e, ST["g_lo"], ST["g_hi"])
    ST["n_mol"] += 1; ST["n_spec"] += len(sp); ST["n_spec_gpos"] += int((g > 0).sum())
    ST["_mol"] = dict(gpos=bool((g > 0).any()), changed=False)
    return [dict(emb=emb[j], e=float(e[j]), g=float(g[j]), pol=float(pols[j]), npk=0, target=float(target)) for j in range(len(sp))]


def _finish_mol():
    m = ST.get("_mol")
    if m:
        ST["n_mol_gpos"] += int(m["gpos"]); ST["n_mol_changed"] += int(m["changed"])
    ST["_mol"] = None


def summary():
    if not ST.get("active"):
        return dict(active=False)
    _finish_mol()
    return {k: ST[k] for k in ("stub", "force_g0", "n_mol", "n_spec", "n_spec_gpos", "n_mol_gpos", "n_mol_changed")}


def _window_ref(R, name, lo, hi):
    b = ST["byR"][name]
    return b["emb"][lo:hi], dict(nm=R["rep_nm"][lo:hi], npk=ST["npk_r"][name][lo:hi], pol=b["pol"][lo:hi],
                                 e=b["e"][lo:hi], tims=b["tims"][lo:hi], lib=b["lib"][lo:hi])


def mix_one(R, name, lo, hi, c, qi, qnpk):
    """1 本の query spectrum の窓の配列 c (本線の cosine) → s = (1 − g)·c + g·W"""
    g = qi["g"]
    if g == 0.0 and not ST["force_g0"]:
        return c
    E, ref = _window_ref(R, name, lo, hi)
    m = E @ qi["emb"]
    q = dict(npk=qnpk, pol=qi["pol"], e=qi["e"], target=qi["target"])
    u, X = union_features(c, m, np.ones(len(c), bool), q, ref)
    W = np.zeros(len(c), np.float32)
    if len(u):
        W[u] = qmap_apply(ST["mixer"].predict(X), ST["qm"])
    s = (np.float32(1.0 - g) * c + np.float32(g) * W).astype(np.float32)
    if g == 0.0:
        assert np.array_equal(s, c), "g = 0 で s ≠ c (一致の前提が崩れた)"
    return s


def _search(analog_search_fn, R, name, Q, target, qis):
    """casmi_engine.analog_search と同じ計算を spectrum ごとに mix して行う (有効時だけ)"""
    import pv
    from pv import CFG
    lo = np.searchsorted(R["rep_nm"], target - CFG.ANALOG_WIN, "left")
    hi = np.searchsorted(R["rep_nm"], target + CFG.ANALOG_WIN, "right")
    asim = np.zeros(hi - lo, np.float32); aold = np.zeros(hi - lo, np.float32)
    if hi > lo and Q:
        shift = (target - R["rep_nm"][lo:hi]).astype(np.float32)
        for (qm, qp), qi in zip(Q, qis):
            c = pv.search_shift_pre(qm, qp, lo, hi, R["roff"], R["rmz"], R["rit"], CFG.MZ_TOL, shift)
            aold = np.maximum(aold, c)
            asim = np.maximum(asim, mix_one(R, name, lo, hi, c, qi, len(qm)))
    return R["rep_p"][lo:hi], asim, aold


def analogs(analog_search_fn, top_analogs_fn, R, Q, target, qis):
    """ana の差し替え。無効なら本線と同じ呼び出し"""
    if not ST.get("active"):
        return top_analogs_fn(*analog_search_fn(R, Q, target))
    p, s, s0 = _search(analog_search_fn, R, "all", Q, target, qis)
    new = top_analogs_fn(p, s)
    if new != top_analogs_fn(p, s0):
        ST["_mol"]["changed"] = True
    return new


def analogs_pol(analog_search_fn, top_analogs_fn, I, Q, pols, target, qis):
    """anapol の差し替え。無効なら本線のコードと同じ計算 (極性ごとに窓を取り、つないで top_analogs)"""
    if not ST.get("active"):
        ps, ss = [], []
        for sign, name in ((1, "pos"), (-1, "neg")):
            QQ = [q for q, pl in zip(Q, pols) if pl == sign]
            if QQ:
                p, s = analog_search_fn(I[name], QQ, target); ps.append(p); ss.append(s)
        return top_analogs_fn(np.concatenate(ps), np.concatenate(ss)) if ps else []
    ps, ss, s0s = [], [], []
    for sign, name in ((1, "pos"), (-1, "neg")):
        j = [i for i, pl in enumerate(pols) if pl == sign]
        if j:
            p, s, s0 = _search(analog_search_fn, I[name], name, [Q[i] for i in j], target, [qis[i] for i in j])
            ps.append(p); ss.append(s); s0s.append(s0)
    if not ps:
        return []
    new = top_analogs_fn(np.concatenate(ps), np.concatenate(ss))
    if new != top_analogs_fn(np.concatenate(ps), np.concatenate(s0s)):
        ST["_mol"]["changed"] = True
    return new
