"""PROP-077 MAGMa と MetFrag-lite の点を J の主 / 副の層の候補に付ける (計算だけ、読みは scripts/p077_read.py)。
**.venv_fwd 専用** (ms-pred の FragmentEngine・gl_runner の is_covered・frag_rescore の numba)。CPU のみ。

規則 = experiments/evidence/p077-prereg/rules.json (ledger p077-prereg)。
  MAGMa: ms-pred の FragmentEngine (木の深さ 3・max_broken_bonds 6) の断片と切断 penalty。ピークごとに許容幅 (20 ppm、
         mz − [M+H]+ の ion 質量 / mz + electron の近い方 = run_magma と同じ) で当たる断片の penalty の最小を保存
         (当たらなければ NaN)。P_miss・ピークの重みは読みの側で掛ける (ここでは決めない)
  MetFrag-lite: fraggap の frag_rescore.score_molecule (DEFAULT_CFG) に同じ [M+H]+ の spectrum (生) を渡す
入力: data/processed/p067/eval/{items_J.json,cand_meta.parquet}、p003 の mol_msg、p072 の panel (層の定義は p075_diag と同じ)
出力: data/processed/p077/<set>/
  peaks.parquet   分子 × spectrum (j = gl_runner.is_covered の並び、p075 の cand_spec と同じ) の選んだピーク (mz, it)
  pen.parquet     分子 × 候補 × spectrum のピークごとの最小 penalty (list、NaN = 説明なし)・断片数・生成の成否
  mf.parquet      分子 × 候補の MetFrag-lite の点
実行: CASMI_MAX_WORKERS=24 scripts/run_limited.sh --cores 24 .venv_fwd/bin/python scripts/p077_magma.py --set J
      smoke (層の外 = J-alt の MSG 内): ... --set smoke --max-mol 20
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GL_PKG = ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-glacier"
sys.path.insert(0, str(GL_PKG))
import gl_runner as R  # noqa: E402

EVD = ROOT / "data/processed/p067/eval"
OUT = ROOT / "data/processed/p077"
FRAG_PY = ROOT / "data/processed/p076/replay/mb116/frag_rescore.py"
TOP_PEAKS, INT_THR, PPM, PREC_PAD = 50, 0.001, 20.0, 1.0


FRAG_MD5 = "3e349a53e6118615b869984197c4bd10"  # 攻めの fraggap の frag_rescore.py (p060〜p076 の写しと同じ)


def load_frag():
    """写し (data/processed/p077/frag_rescore.py) を md5 で照合して import (numba の cache は名前で import できる必要がある)。"""
    dst = OUT / "frag_rescore.py"
    if not dst.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(FRAG_PY.read_bytes())
    assert hashlib.md5(dst.read_bytes()).hexdigest() == FRAG_MD5, "frag_rescore.py の md5 が違う"
    if str(OUT) not in sys.path:
        sys.path.insert(0, str(OUT))
    import frag_rescore
    return frag_rescore


def magma_peaks(sp):
    """生の spectrum → MAGMa に渡すピーク (ms-pred max_inten_spec(50, 0.001) と同じ選び方、prec + 1 Da 超を除く)。"""
    mz = np.asarray(sp["mz"], np.float64); it = np.asarray(sp["it"], np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz <= float(sp["prec"]) + PREC_PAD)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:  # 使えるピークの無い spectrum は空で残す (読みの側で飛ばす。j の並びは崩さない)
        return mz, it
    it = it / it.max()
    o = np.argsort(it)[::-1][:TOP_PEAKS]
    mz, it = mz[o], it[o]
    k = it > INT_THR
    o2 = np.argsort(mz[k])
    return mz[k][o2], it[k][o2]


def frag_table(smi):
    """(断片の質量 (H のずれ込み), penalty) を質量順に。失敗は None。"""
    import ms_pred.magma.fragmentation as F
    try:
        fe = F.FragmentEngine(mol_str=smi, **F.FRAGMENT_ENGINE_PARAMS)
        fe.generate_fragments()
        _, _, _, masses, scores = fe.get_frag_masses()
    except Exception:
        return None
    o = np.argsort(masses)
    return masses[o].astype(np.float64), scores[o].astype(np.float64)


def min_pen(peaks_mz, ft):
    """ピークごとに許容幅で当たる断片の penalty の最小 (run_magma: ppm は断片の質量に対して、2 通りの補正の近い方)。"""
    import ms_pred.common as C
    masses, scores = ft
    out = np.full(len(peaks_mz), np.nan)
    for adj in (peaks_mz - C.ion2mass["[M+H]+"], peaks_mz + C.ELECTRON_MASS):
        # |m − a| / m < ppm·1e-6  ⇔  a / (1 + t) < m < a / (1 − t)
        t = PPM * 1e-6
        lo = np.searchsorted(masses, adj / (1 + t), "right")
        hi = np.searchsorted(masses, adj / (1 - t), "left")
        for p in range(len(peaks_mz)):
            if hi[p] > lo[p]:
                v = scores[lo[p]:hi[p]].min()
                if not (v >= out[p]):
                    out[p] = v
    return out


def work(args):
    mid, item = args
    fr = G["fr"]
    cov = [sp for sp in (item.get("spectra") or []) if R.is_covered(sp)]
    assert cov, f"{mid}: [M+H]+ の spectrum が無い"
    pk = [magma_peaks(sp) for sp in cov]
    assert any(len(m) for m, _ in pk), f"{mid}: 使えるピークのある spectrum が無い"
    cands = list(dict.fromkeys(item["cands"]))
    prow, rows = [], []
    for j, (m, i) in enumerate(pk):
        prow.append({"mid": mid, "j": j, "mz": m.tolist(), "it": i.tolist(), "prec": float(cov[j]["prec"])})
    t0 = time.time()
    for c in cands:
        ft = frag_table(c)
        rec = {"mid": mid, "cand": c, "ok": ft is not None, "n_frag": 0 if ft is None else len(ft[0])}
        for j, (m, _) in enumerate(pk):
            rows.append({**rec, "j": j, "pen": (np.full(len(m), np.nan) if ft is None else min_pen(m, ft)).tolist()})
    t_mag = time.time() - t0
    spec = [dict(mz=np.asarray(sp["mz"], np.float64), it=np.asarray(sp["it"], np.float64), adduct=sp["adduct"],
                 prec=float(sp["prec"]), mode=1) for sp in cov]
    sc = fr.score_molecule(spec, cands, cache=G["fcache"])
    mrow = [{"mid": mid, "cand": c, "mf": (np.nan if v is None else float(v))} for c, v in zip(cands, sc)]
    return prow, rows, mrow, t_mag


G = {}


def init():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    G["fr"] = load_frag()
    G["fr"].warmup()
    G["fcache"] = {}


def targets(kind):
    meta = pd.read_parquet(EVD / "cand_meta.parquet")
    mm = pd.read_parquet(ROOT / "data/processed/p003/mol_msg.parquet").set_index("qid")
    alt = meta[meta.panel.eq("J-alt")].mid.unique()
    io = {m: mm.in_msg.get(f"J-alt:{m}") for m in alt}
    if kind == "smoke":  # 層の外 (J-alt の MSG 内) だけ
        return {m: "smoke_msg_in" for m, v in io.items() if v is not None and pd.notna(v) and bool(v)}
    p72 = pd.read_parquet(ROOT / "experiments/evidence/p072-panel/panel.parquet")
    alt_out = [m for m, v in io.items() if v is not None and pd.notna(v) and not bool(v)]
    jnp = set(p72[p72.panel == "J-np"].molecule_id)
    return {**{m: "J-alt_msg_out" for m in alt_out}, **{m: "J-np_msg_unseen" for m in jnp}}


FINAL_PANELS = ["e180_400", "e180_rest1172", "mb116"]


def final_items(panel):
    """段 4 の記述: PROP-076 の再生の最終 list (post、25 本) を候補に、p067 の items の [M+H]+ の spectrum (GL の対象の分子) を使う。"""
    v = pd.read_parquet(ROOT / f"data/processed/p076/replay/{panel}/p076_variants.parquet")
    post = {r.molecule_id: r.smiles.split(";") for r in v[v.variant == "post"].itertuples()}
    items = {}
    for it in json.load(open(EVD / f"items_{panel}.json")):
        if it["mid"] in post:
            items[it["mid"]] = {"mid": it["mid"], "spectra": it["spectra"], "cands": [c for c in post[it["mid"]] if c]}
    assert items, f"{panel}: 最終 list と items の重なりが 0"
    return items, {m: panel for m in items}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="J", choices=["J", "smoke"] + FINAL_PANELS)
    ap.add_argument("--max-mol", type=int, default=0)
    a = ap.parse_args()
    if a.set in FINAL_PANELS:
        items, tg = final_items(a.set)
    else:
        items = {it["mid"]: it for it in json.load(open(EVD / "items_J.json"))}
        tg = targets(a.set)
    mids = [m for m in tg if m in items and any(R.is_covered(sp) for sp in items[m]["spectra"] or [])]
    if a.max_mol:
        mids = sorted(mids)[: a.max_mol]
    print("分子", len(mids), pd.Series([tg[m] for m in mids]).value_counts().to_dict(), flush=True)
    out = OUT / a.set
    out.mkdir(parents=True, exist_ok=True)
    nw = int(os.environ.get("CASMI_MAX_WORKERS", "4"))
    P, Rw, M, T = [], [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(nw, initializer=init) as ex:
        for k, (p, r, m, t) in enumerate(ex.map(work, [(mid, items[mid]) for mid in mids], chunksize=1)):
            P += p; Rw += r; M += m; T.append(t)
            if k % 50 == 0:
                print(k, len(Rw), f"{time.time() - t0:.0f}s", flush=True)
    pk, pen, mf = pd.DataFrame(P), pd.DataFrame(Rw), pd.DataFrame(M)
    for d in (pk, pen, mf):
        d["layer"] = d.mid.map(tg)
    fail = pen.drop_duplicates(["mid", "cand"]).groupby("layer").ok.apply(lambda s: float(1 - s.mean())).to_dict()
    assert len(pen) and len(mf), "表が空"
    assert all(v <= 0.01 for v in fail.values()), f"断片の生成の失敗が 1% を超える: {fail}"
    # 配線の検査: 正解の構造 (root) は precursor を penalty 0 で説明できるはず → 0 の付くピークがどこにも無い分子は止める
    z0 = pen[pen.ok].groupby("mid").pen.apply(lambda s: any(np.nanmin(np.r_[np.asarray(x, float), 99]) == 0 for x in s))
    assert z0.mean() > 0.5, f"penalty 0 (precursor) の付く分子が少ない: {z0.mean():.2f}"
    assert np.isfinite(mf.mf).mean() > 0.99, "MetFrag-lite の点の欠けが多い"
    pk.to_parquet(out / "peaks.parquet", index=False)
    pen.to_parquet(out / "pen.parquet", index=False)
    mf.to_parquet(out / "mf.parquet", index=False)
    info = {"set": a.set, "mol": len(mids), "by_layer": pd.Series([tg[m] for m in mids]).value_counts().to_dict(),
            "cand_mol": int(pen[["mid", "cand"]].drop_duplicates().shape[0]), "pen_rows": len(pen),
            "fail_rate_by_layer": fail, "mol_with_pen0": round(float(z0.mean()), 4),
            "sec_magma_per_mol_mean": round(float(np.mean(T)), 2), "sec_magma_per_mol_max": round(float(np.max(T)), 1),
            "wall_s": round(time.time() - t0, 1),
            "settings": {"top_peaks": TOP_PEAKS, "int_thr": INT_THR, "ppm": PPM, "prec_pad": PREC_PAD,
                         "frag_rescore": str(FRAG_PY.relative_to(ROOT))}}
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(info)


if __name__ == "__main__":
    main()
