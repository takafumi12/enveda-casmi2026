#!/usr/bin/env python3
"""PROP-008 ③: FPNet ブロックの自前学習 (公開の学習 script の仕様に合わせた再実装、OOF 2 half × view 2 種)。

仕様 (公開 NB l.1 `TRAIN_SCRIPT_SRC` を読んで再実装):
  - 出力 6,930 bit (公開 `fp_bits.npy` の選別)、構造は casmi.channels.pubfp.build_net (d512・6 層、推論と同じ module)
  - loss = BCE + λ·softmax CE (正解 + 同じ ±10 ppm 窓から引いた 63 decoy、f·z を例内で中心化して /√nbits)。窓に他候補が無ければ乱択
  - augmentation: peak dropout (行ごとに 0-30%)・強度 jitter (log 正規 σ 0.25)・m/z jitter (5 ppm)
  - view: single (merge なし) / merged (確率 0.6 で同構造の 2-4 spectrum を融合した入力)
  - AdamW lr 3e-4 (wd 0.01, β 0.9/0.98)、warmup 2,000 → cosine (下限 2%)、bs 256、grad clip 1.0
  - best-by-val: 2,000 step ごとに val 2,048 spectrum の hard-negative top-1 (view と同じ merge 規則、aug なし)、改善時のみ保存
本 repo の追加: 学習範囲 = split_v2 の fold 0-4 (J 除外・label 衝突 44 行除外)、group_id の偶奇で half (A の FPNet と同じ OOF 規則)。
  val = half 内 2% の group。decoy の pool = pool_v1 から J 構造を除いたもの。patience (val 改善なし 10 回) と時間上限で打ち切り。

  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_gpu/bin/python scripts/p008_fpnet.py --half 0 --view single
PROP-025 gate 1 (既定は従来どおり): --neg-rng split で decoy の乱数を学習 batch (ids・merge・aug) の乱数から分ける。
  --neg-mode hard で 63 本 = Tc 近傍 k1 (窓内 ECFP4 Tc ≥ tc_min、学習前に一覧) + モデル難例 k2 (窓の一意な M 本を現在の z で
  採点した上位、正解と 6,930 bit が同一のもの・他枠と重複するものを除く) + 一様。val は常に一様 (C' と同じ物差し)。
  --hash-batches N で最初の N train batch と val batch の hash を json に書く (C' と H の一致検査用)
--half -1 (PROP-020 F100): 学習 fold 0-4 の全構造で 1 本 (J・test の推論専用)。出力 fp_{view}_all{tag}.pt
出力: data/processed/p008/fpnet/fp_{view}_h{half}.pt ({model, step, nbits, d, layers} = 公開と同じ形) / .json (履歴)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.channels.pubfp import MAX_PEAKS, N_BITS_PUB, build_net  # noqa: E402

SPLIT = ROOT / "data/processed/splits/split_v2"
P096_FP = ROOT / "data/processed/p096/fp_ahmed"
N_BITS_AHMED = 10226
P008 = ROOT / "data/processed/p008"
OUT = P008 / "fpnet"


class Data:
    """学習行の peak (pp_pub) ・構造 → pool 位置・同構造の行の束・decoy 抽出。"""

    def __init__(self, half: int, val_frac: float, seed: int, oof_salt: int = 0, drop_j_keys: bool = False,
                 bits: str = "pub", exclude_keys: str | None = None, include_j: bool = False,
                 exclude_rows: str | None = None, no_j_filter: bool = False):
        z = np.load(P008 / "pp_pub.npz")
        self.mz, self.it, self.off = z["mz"], z["it"], z["off"]
        self.prec, self.ad, self.ins, self.ce, self.mode = z["prec"], z["ad"].astype(np.int64), z["ins"].astype(np.int64), \
            z["ce"], z["mode"]
        rows = pd.read_parquet(SPLIT / "rows.parquet", columns=["row", "group_id", "fold"])
        ex = pd.read_parquet(SPLIT / "excluded_rows.parquet")["row"]
        from casmi.oof import oof_half

        # PROP-102 段 4 (--include-j): 提出版は全 train (fold J = np-examples 側も学習に入れ、J 構造も decoy に使う)
        # PROP-134 (--no-j-filter): 測る版 up1 も fold J の行と J 構造の decoy を使い、外す物は --exclude-rows (行) と
        # --exclude-keys (構造) だけで決める (roles_v1 の spectra.excl と excl_keys)
        # PROP-134 S4: roles_v1 の excl_keys で学ぶ経路 (up1 とその後継) は行の除外と J を戻す引数も必須
        # (--exclude-rows を落とすと FC1・EV1 の C1 の問いと写しが学習に入り、封印の器 assert_upstream_sealed も呼ばれない)
        if exclude_keys and "roles_v" in os.path.realpath(exclude_keys):
            assert exclude_rows and no_j_filter, \
                "roles_v1 の excl_keys を使う学習は --exclude-rows (roles_v1 の spectra.parquet) と --no-j-filter が必須 (PROP-134 S4)"
        if no_j_filter:
            assert exclude_rows and exclude_keys and not drop_j_keys and not include_j and half == -1, \
                "--no-j-filter は --exclude-rows・--exclude-keys とセット (half -1、--drop-j-keys・--include-j なし)"
        ok = rows["fold"].isin(list("01234") + (["J"] if (include_j or no_j_filter) else [])) & ~rows["row"].isin(ex)
        xr = None
        if exclude_rows:  # PROP-134: 行の単位の除外 (列 excl があれば excl != '' の行、無ければ列 row の全部)
            xd = pd.read_parquet(exclude_rows)
            xr = xd.loc[xd["excl"].fillna("") != "", "row"] if "excl" in xd.columns else xd["row"]
            assert len(xr) > 0, exclude_rows
            n0 = int(ok.sum())
            ok &= ~rows["row"].isin(xr)
            print(f"学習行から除外の行 ({exclude_rows}) を除外: {n0 - int(ok.sum()):,} 行 (表 {len(xr):,} 行)", flush=True)
        if half >= 0:  # half = -1 (PROP-020 F100): 学習 fold 0-4 の全構造 (J・test の推論専用。ranker の学習行には使わない)
            ok &= oof_half(rows["group_id"].to_numpy(), oof_salt) == half
        ok &= np.diff(self.off)[rows["row"].to_numpy()] > 0
        r = rows[ok]
        meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "normalized_smiles"])
        gk = pd.read_parquet(SPLIT / "groups.parquet", columns=["normalized_smiles", "metric_key"]) \
            .set_index("normalized_smiles")["metric_key"]
        key = gk.reindex(meta.set_index("row").loc[r["row"], "normalized_smiles"]).to_numpy()
        pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "key", "mass", "j_group"])
        keep = (pool["j_group"] == -1).to_numpy()  # J 構造は decoy にも使わない
        if include_j:
            assert not drop_j_keys and half == -1, "include_j は half -1・drop_j_keys なしの提出版だけ"
            keep = np.ones(len(pool), bool)
        if no_j_filter:
            keep = np.ones(len(pool), bool)
        if bits == "ahmed":  # PROP-096 Q: Ahmed v2-pool の fp_bits (10,226 bit)。FP は scripts/p096_prep.py が pool_v1 の行順で作る
            fp = np.load(P096_FP / "pool_v1_fp10226.npy")
            fok = np.load(P096_FP / "pool_v1_fp10226_ok.npy")
            assert fp.shape == (len(pool), (N_BITS_AHMED + 7) // 8) and fok.mean() > 0.999, (fp.shape, fok.mean())
            keep = keep & fok
        else:
            fp = np.load(P008 / "p1" / "pool_v1_fp6930.npy")
        xk = set()
        if exclude_keys:  # PROP-096: 保留集合 H の metric key を学習の正例と decoy の pool の両方から除く
            _xd = pd.read_parquet(exclude_keys)  # 列 metric_key (p096 h_set) か key (roles_v1 の excl_keys)
            xk = set(_xd["metric_key" if "metric_key" in _xd.columns else "key"].dropna())
            assert len(xk) > 0, exclude_keys
            n0 = keep.sum()
            keep = keep & ~pool["key"].isin(xk).to_numpy()
            print(f"decoy pool から除外キー ({exclude_keys}) を除外: {n0 - keep.sum():,} 構造", flush=True)
        if drop_j_keys:  # PROP-025: j_group = -1 でも J の metric key を持つ行 (1,138 構造、COCONUT 経由) が残る → key でも除く
            jk = set(pd.read_parquet(SPLIT / "groups.parquet", columns=["metric_key", "fold"]).query("fold == 'J'")["metric_key"])
            n0 = keep.sum()
            keep = keep & ~pool["key"].isin(jk).to_numpy()
            print(f"decoy pool から J の metric key を除外: {n0 - keep.sum():,} 構造", flush=True)
        pool, fp = pool[keep].reset_index(drop=True), fp[keep]
        o = np.argsort(pool["mass"].to_numpy(), kind="stable")
        pool, fp = pool.iloc[o].reset_index(drop=True), fp[o]
        self.pkeep_order = np.nonzero(keep)[0][o]  # 並べ替え後の位置 → pool_v1 の行 (PROP-025: ECFP4 を同じ順で引く)
        self.pkey = pool["key"].to_numpy()
        self.pmass = pool["mass"].to_numpy()
        self.pfp_packed = fp
        k2p = pd.Series(np.arange(len(pool)), index=pool["key"])
        s2p = k2p.reindex(key).to_numpy()
        inx = pd.Series(key).isin(xk).to_numpy() if xk else np.zeros(len(key), bool)
        assert np.isfinite(s2p[~inx]).mean() > 0.99, f"学習構造が pool に無い: {np.isnan(s2p[~inx]).mean():.3%}"
        good = np.isfinite(s2p) & ~inx
        if xk:
            print(f"学習行から除外キーの行を除外: {int(inx.sum()):,} 行", flush=True)
        self.row = r["row"].to_numpy()[good]
        self.pos = s2p[good].astype(np.int64)
        self.gid = r["group_id"].to_numpy()[good]
        rng = np.random.default_rng(seed)
        ug = np.unique(self.gid)
        val_g = rng.choice(ug, max(int(len(ug) * val_frac), 1), replace=False)
        self.is_val = np.isin(self.gid, val_g)
        # 同構造 (同じ pool 位置) の行の束
        order = np.argsort(self.pos, kind="stable")
        self.grp_order = order
        sp = self.pos[order]
        self.grp_lo = np.searchsorted(sp, self.pos, "left")
        self.grp_hi = np.searchsorted(sp, self.pos, "right")
        self.tr = np.nonzero(~self.is_val)[0]
        self.va = np.nonzero(self.is_val)[0]
        self.n_pool_miss = int((~good & ~inx).sum())  # PROP-134 K4 (c): pool で引けずに落ちた学習行
        if xr is not None and os.environ.get("P134_K4_NOSEAL") != "1":  # PROP-134: 封印の器 (K4 (b) の今の除外の再現だけ外す) (roles_v1 の外す行・excl_keys・FC1 の構造ごとの側が学習の行と pool に 0)
            from casmi.roles import assert_upstream_sealed
            assert_upstream_sealed(rows=self.row, keys=set(self.pkey), where="p008_fpnet")
        print(f"half {half}: 学習 {len(self.tr):,} 行 / val {len(self.va):,} 行 / 構造 {len(np.unique(self.pos)):,} / "
              f"decoy pool {len(pool):,} (pool 外の学習行 {(~good).sum()})", flush=True)
        self.ps = None

    def load_pseudo(self, path: str, seed: int):
        """PROP-140: 擬似の行 (scripts/p140/pp_ps.py の pp_ps.npz) を読む。正例 = 行の pidx (pool_v1 の行) の並べ替え後の位置。
        decoy は実測と同じ pool の ±10 ppm 窓。pool (除外キー・FP の欠けを除いた後) に居ない行は落として数える (≤ 1% を assert)。
        擬似の構造が除外キー・学習の正例と重ならないこと (PS は train に居ない構造) も assert。"""
        z = np.load(path)
        p2s = np.full(int(self.pkeep_order.max()) + 1, -1, np.int64)
        p2s[self.pkeep_order] = np.arange(len(self.pkeep_order))
        pidx = z["pidx"].astype(np.int64)
        pos = np.where(pidx < len(p2s), p2s[np.minimum(pidx, len(p2s) - 1)], -1)
        good = pos >= 0
        assert good.mean() > 0.99, f"擬似の行の正例が pool に無い: {1 - good.mean():.3%}"
        assert not np.isin(pos[good], np.unique(self.pos)).any(), "擬似の構造が実測の学習の正例と重なる"
        lens = np.diff(z["off"])
        self.ps = dict(mz=z["mz"], it=z["it"], off=z["off"], prec=z["prec"], ad=z["ad"].astype(np.int64), ins=z["ins"].astype(np.int64),
                       ce=z["ce"], mode=z["mode"], pos=pos, idx=np.nonzero(good & (lens > 0))[0])
        assert (self.ps["ins"][self.ps["idx"]] == 5).all(), "擬似の行の装置の印が 5 でない"
        # 同じ構造の擬似の行 (CE 違い) の束 (merged の view 用)
        o = np.argsort(pos, kind="stable"); sp = pos[o]
        self.ps["grp_order"], self.ps["lo"], self.ps["hi"] = o, np.searchsorted(sp, pos, "left"), np.searchsorted(sp, pos, "right")
        self.ps_stats = dict(n_rows=int(len(pidx)), n_used=int(len(self.ps["idx"])), n_struct=int(len(np.unique(pos[self.ps["idx"]]))),
                             n_drop_pool=int((~good).sum()), n_drop_empty=int((good & (lens == 0)).sum()))
        print("擬似の行:", self.ps_stats, flush=True)
        return self.ps_stats

    def pseudo_batch(self, n, K, rng, aug, merge_p):
        """PROP-140: 擬似の行 n 本 (乱数は実測の batch と別、実測の行の頻度は base とそろう)。merged の view は同じ構造の CE 違いを融合"""
        S = self.ps
        ids = S["idx"][rng.integers(0, len(S["idx"]), n)]
        P = []
        for i in ids:
            if merge_p > 0 and rng.random() < merge_p:
                peers = S["grp_order"][S["lo"][i]:S["hi"][i]]
                mz = np.concatenate([S["mz"][S["off"][j]:S["off"][j + 1]] for j in peers])
                it = np.concatenate([S["it"][S["off"][j]:S["off"][j + 1]] for j in peers])
                o = np.argsort(mz); mz, it = mz[o], it[o]
                keep = np.ones(len(mz), bool)
                for j in range(1, len(mz)):
                    if mz[j] - mz[j - 1] < 0.005:
                        keep[j - 1 if it[j] >= it[j - 1] else j] = False
                mz, it = mz[keep], it[keep]
                if len(mz) > MAX_PEAKS:
                    top = np.sort(np.argsort(-it)[:MAX_PEAKS]); mz, it = mz[top], it[top]
                P.append((mz, it))
            else:
                P.append((S["mz"][S["off"][i]:S["off"][i + 1]], S["it"][S["off"][i]:S["off"][i + 1]]))
        pos = S["pos"][ids]
        return P, (S["prec"][ids], S["ad"][ids], S["ins"][ids], S["ce"][ids], S["mode"][ids]), pos

    def build_tc(self, tc_min: float, top: int, ppm: float = 10.0) -> dict:
        """PROP-025: 学習構造ごとに ±ppm 窓内の ECFP4 Tc ≥ tc_min の近傍 (Tc 降順上位 top、6,930 bit が正解と同一のものは除く)。"""
        from casmi.fp import tanimoto

        ecfp = np.load(ROOT / "data/processed/candidate_db/pool_v1/fp.npy")[self.pkeep_order]
        up = np.unique(self.pos)
        off, idx, n_t1, n_ident = [0], [], 0, 0
        lists = {}
        for p in up:
            m = self.pmass[p]
            a = np.searchsorted(self.pmass, m - m * ppm / 1e6, "left")
            b = np.searchsorted(self.pmass, m + m * ppm / 1e6, "right")
            w = np.arange(a, b)
            w = w[w != p]
            if len(w) == 0:
                lists[p] = w
                continue
            t = tanimoto(ecfp[p], ecfp[w])
            sel = t >= tc_min
            w, t = w[sel], t[sel]
            ident = (self.pfp_packed[w] == self.pfp_packed[p]).all(1)
            n_t1 += int((t >= 1.0).sum())
            n_ident += int(ident.sum())
            w, t = w[~ident], t[~ident]
            lists[p] = w[np.argsort(-t, kind="stable")[:top]]
        self.nb_lo = {}
        for p in up:
            self.nb_lo[p] = (len(idx), len(idx) + len(lists[p]))
            idx.extend(lists[p].tolist())
        self.nb_idx = np.asarray(idx, np.int64)
        g = pd.read_parquet(SPLIT / "groups.parquet", columns=["metric_key", "fold"])
        jk = set(g.loc[g["fold"] == "J", "metric_key"])
        assert len(jk) > 0
        n_j = int(pd.Series(self.pkey[self.nb_idx]).isin(jk).sum())  # J の key が pool に残る条件 (本番と同じ) では 0 でない
        has = np.array([self.nb_lo[p][1] > self.nb_lo[p][0] for p in self.pos[self.tr]])
        st = {"tc_min": tc_min, "top": top, "n_struct": int(len(up)), "n_nbr": int(len(self.nb_idx)),
              "frac_train_rows_with_nbr": float(has.mean()), "n_tc1": n_t1, "n_ident_6930_excluded": n_ident,
              "n_nbr_j_key": n_j}
        print("Tc 近傍:", st, flush=True)
        return st

    def peaks(self, i):
        r = self.row[i]
        a, b = self.off[r], self.off[r + 1]
        return self.mz[a:b], self.it[a:b]

    def peers(self, i, rng, kmax=4):
        lo, hi = self.grp_lo[i], self.grp_hi[i]
        cand = self.grp_order[lo:hi]
        cand = cand[self.is_val[cand] == self.is_val[i]]
        if len(cand) <= 1:
            return [i]
        k = int(rng.integers(2, min(kmax, len(cand)) + 1))
        pick = rng.choice(cand, size=min(k, len(cand)), replace=False)
        if i not in pick:
            pick = np.concatenate([[i], pick[:-1]])
        return list(pick)

    def merged(self, idxs, maxlen):
        mz = np.concatenate([self.peaks(j)[0] for j in idxs])
        it = np.concatenate([self.peaks(j)[1] for j in idxs])
        o = np.argsort(mz)
        mz, it = mz[o], it[o]
        keep = np.ones(len(mz), bool)
        for j in range(1, len(mz)):
            if mz[j] - mz[j - 1] < 0.005:
                if it[j] >= it[j - 1]:
                    keep[j - 1] = False
                else:
                    keep[j] = False
        mz, it = mz[keep], it[keep]
        if len(mz) > maxlen:
            top = np.sort(np.argsort(-it)[:maxlen])
            mz, it = mz[top], it[top]
        return mz, it

    def negs(self, pos, K, rng, ppm=10.0):
        m = self.pmass[pos]
        tol = m * ppm / 1e6
        lo = np.searchsorted(self.pmass, m - tol, "left")
        hi = np.searchsorted(self.pmass, m + tol, "right")
        out = np.empty((len(pos), K), np.int64)
        for r, (a, b, p) in enumerate(zip(lo, hi, pos)):
            if b - a <= 1:
                out[r] = rng.integers(0, len(self.pmass), K)
            else:
                c = rng.integers(a, b, K)
                bad = c == p
                if bad.any():
                    c[bad] = np.where(c[bad] + 1 < b, c[bad] + 1, a)
                out[r] = c
        return out

    def window_others(self, p, ppm=10.0):
        m = self.pmass[p]
        a = np.searchsorted(self.pmass, m - m * ppm / 1e6, "left")
        b = np.searchsorted(self.pmass, m + m * ppm / 1e6, "right")
        return a, b

    def negs_hard(self, pos, K, rng, k1, k2, M):
        """PROP-025 H: [Tc 近傍 k1 (足りない分は一様) + 一様 K-k1-k2] / 難例の代替の一様 k2 / 窓の範囲 [a, b) (難例の候補は GPU 側で引く)。"""
        ku = K - k1 - k2
        base = self.negs(pos, k1 + ku + k2, rng)  # 一様 (従来の規則) を必要数まとめて引く
        fixed, fb = base[:, :k1 + ku].copy(), base[:, k1 + ku:]
        for r, p in enumerate(pos):
            lo, hi = self.nb_lo[p]
            if hi > lo:
                n = min(k1, hi - lo)
                fixed[r, :n] = self.nb_idx[lo:hi][np.argsort(rng.random(hi - lo))[:n]]
        a, b = self.window_others(pos)
        return fixed, fb, np.stack([a, b], 1)

    def batch(self, ids, K, rng, aug, merge_p, nrng=None, mode="uniform", hard=None, prng=None, n_ps=0):
        """nrng: decoy 用の乱数 (PROP-025 --neg-rng split)。None なら従来どおり rng を共有。
        PROP-140: n_ps > 0 なら擬似の行 n_ps 本を後ろに足す (擬似の選びと decoy は prng、実測の行の乱数の列は base と同じ)。"""
        P = [self.peaks(i) for i in ids]
        if merge_p > 0:
            P = [self.merged(self.peers(i, rng), MAX_PEAKS) if rng.random() < merge_p else p for i, p in zip(ids, P)]
        if n_ps > 0:
            assert mode == "uniform" and prng is not None
            Pp, mp_, pos_p = self.pseudo_batch(n_ps, K, prng, aug, merge_p)
            P = P + Pp
        B = len(P)
        N = max(max((min(len(a), MAX_PEAKS) for a, _ in P), default=1), 1)
        mz = np.zeros((B, N), np.float32)
        it = np.zeros((B, N), np.float32)
        pad = np.ones((B, N), bool)
        for r, (a, b) in enumerate(P):
            n = min(len(a), N)
            mz[r, :n], it[r, :n], pad[r, :n] = a[:n], b[:n], False
        if aug:
            if n_ps > 0:  # 実測の行の aug の乱数は base と同じ列 (形 B_real × N_real の分だけ rng から引く)。擬似の行は prng
                Br, Nr = len(ids), max(max((min(len(a), MAX_PEAKS) for a, _ in P[:len(ids)]), default=1), 1)
                kr = rng.random((Br, Nr)) > rng.uniform(0.0, 0.30, size=(Br, 1))
                jr = np.exp(rng.normal(0.0, 0.25, size=(Br, Nr))).astype(np.float32)
                mr = (1.0 + rng.normal(0.0, 5e-6, size=(Br, Nr))).astype(np.float32)
                keep = np.ones((B, N), bool); jit = np.ones((B, N), np.float32); mjit = np.ones((B, N), np.float32)
                keep[:Br, :Nr], jit[:Br, :Nr], mjit[:Br, :Nr] = kr, jr, mr
                Bp = B - Br
                keep[Br:] = prng.random((Bp, N)) > prng.uniform(0.0, 0.30, size=(Bp, 1))
                jit[Br:] = np.exp(prng.normal(0.0, 0.25, size=(Bp, N))).astype(np.float32)
                mjit[Br:] = (1.0 + prng.normal(0.0, 5e-6, size=(Bp, N))).astype(np.float32)
            else:
                keep = rng.random((B, N)) > rng.uniform(0.0, 0.30, size=(B, 1))
                jit = np.exp(rng.normal(0.0, 0.25, size=(B, N))).astype(np.float32)
                mjit = (1.0 + rng.normal(0.0, 5e-6, size=(B, N))).astype(np.float32)
            pad = pad | ~keep
            it = it * jit
            mz = mz * mjit
            allpad = pad.all(1)
            pad[allpad, 0] = False
        rr = self.row[ids]
        pos = self.pos[ids]
        nrng = rng if nrng is None else nrng
        inp = (mz, it, pad, self.prec[rr], self.ad[rr], self.ins[rr], self.ce[rr], self.mode[rr])
        if n_ps > 0:
            inp = (mz, it, pad) + tuple(np.concatenate([x, y.astype(x.dtype)]) for x, y in zip(inp[3:], mp_))
            negp = self.negs(pos_p, K, prng)
            pos = np.concatenate([pos, pos_p])
            cand = np.concatenate([pos[:, None], np.concatenate([self.negs(pos[:len(ids)], K, nrng), negp])], 1)
            return inp, pos, cand
        if mode == "hard":
            fixed, fb, mp = self.negs_hard(pos, K, nrng, *hard)
            return inp, pos, np.concatenate([pos[:, None], fixed], 1), (fb, mp)
        cand = np.concatenate([pos[:, None], self.negs(pos, K, nrng)], 1) if K > 0 else None
        return inp, pos, cand


def batches(D, args, seed, split):
    """別プロセスで batch を作る (merge の Python ループを GPU と並行に)。"""
    rng = np.random.default_rng(seed)
    nrng = np.random.default_rng([seed, 1]) if args.neg_rng == "split" else None
    pool = D.tr if split == "train" else D.va
    hard = (args.k_tc, args.k_model, args.m_model)
    n_ps = args.pseudo_bs if (split == "train" and getattr(args, "pseudo", None)) else 0
    prng = np.random.default_rng([seed, 140]) if n_ps > 0 else None  # PROP-140: 擬似の行の乱数 (実測の行の乱数の列を変えない)
    while True:
        ids = rng.choice(pool, size=args.bs if split == "train" else 128, replace=False)
        out = D.batch(ids, args.K, rng, aug=(split == "train"), merge_p=args.merge_p, nrng=nrng, mode=args.neg_mode, hard=hard,
                      prng=prng, n_ps=n_ps)
        yield out if len(out) == 4 else (*out, None)


def arr_hash(h, xs):
    for x in xs:
        x = np.ascontiguousarray(np.asarray(x))
        h.update(str(x.dtype).encode() + str(x.shape).encode())
        h.update(x.tobytes())


def main():
    import torch
    import torch.nn.functional as F

    ap = argparse.ArgumentParser()
    ap.add_argument("--half", type=int, required=True, choices=[0, 1, -1], help="-1 = 学習 fold 0-4 全量 (PROP-020)")
    ap.add_argument("--view", required=True, choices=["single", "merged"])
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--K", type=int, default=63)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--warm", type=int, default=2000)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--patience", type=int, default=10, help="val が改善しない回数で打ち切り")
    ap.add_argument("--max-minutes", type=float, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--loaders", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 4)) - 1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--oof-salt", type=int, default=0, help="OOF の half 分割 (0 = group_id の偶奇。床の測定では別の値)")
    ap.add_argument("--out-dir", default=str(OUT), help="PROP-024: 既存の checkpoint を上書きしない出力先")
    ap.add_argument("--save-last", action="store_true", help="PROP-024: 最終 step の checkpoint も {name}_last.pt に保存")
    ap.add_argument("--drop-j-keys", action="store_true", help="PROP-025: decoy の pool から J の metric key も除く (j_group だけでは 1,138 構造が残る)")
    ap.add_argument("--neg-rng", choices=["shared", "split"], default="shared", help="PROP-025: decoy の乱数を分ける (split)")
    ap.add_argument("--neg-mode", choices=["uniform", "hard"], default="uniform", help="PROP-025: decoy の引き方 (train のみ)")
    ap.add_argument("--k-tc", type=int, default=16)
    ap.add_argument("--k-model", type=int, default=16)
    ap.add_argument("--m-model", type=int, default=128)
    ap.add_argument("--tc-min", type=float, default=0.5)
    ap.add_argument("--tc-top", type=int, default=32)
    ap.add_argument("--hash-batches", type=int, default=0, help="PROP-025: 最初の N train batch (worker 0) と val batch の hash")
    ap.add_argument("--abort-ref", default=None, help="PROP-025 中止条件: 参照 (C') の json。val 2k/4k で top1 が margin 以上低ければ止める")
    ap.add_argument("--abort-margin", type=float, default=0.05)
    ap.add_argument("--abort-steps", default="2000,4000", help="中止判定をする val の step (smoke で変える)")
    ap.add_argument("--bits", choices=["pub", "ahmed"], default="pub", help="PROP-096: 出力の bit 定義 (ahmed = 10,226 bit)")
    ap.add_argument("--exclude-keys", default=None, help="PROP-096: 学習の正例と decoy の pool から除く metric key の parquet (H)")
    ap.add_argument("--exclude-rows", default=None, help="PROP-134: 学習から外す train の行の parquet (列 row、列 excl があれば excl != '' の行)")
    ap.add_argument("--no-j-filter", action="store_true", help="PROP-134: fold J の行と J 構造の decoy も使う (除外は --exclude-rows・--exclude-keys だけ)")
    ap.add_argument("--include-j", action="store_true", help="PROP-102 段 4: fold J の行と J 構造の decoy も使う (全 train の提出版)")
    ap.add_argument("--save-at", default="", help="PROP-096 R13: この step (カンマ区切り) の checkpoint を {name}_s{step}.pt に保存")
    ap.add_argument("--eval-ckpt", default=None, help="PROP-096 identity (3): この ckpt で val だけを測り直して終わる (学習しない)")
    ap.add_argument("--pseudo", default=None, help="PROP-140: 擬似の行の peak store (scripts/p140/pp_ps.py の pp_ps.npz)。装置の埋め込みを 6 行に (5 = 擬似)")
    ap.add_argument("--pseudo-bs", type=int, default=64, help="PROP-140: 1 step に足す擬似の行の数 (実測 --bs は替えない)。0 = 読むだけ (identity control)")
    ap.add_argument("--stop-at", type=int, default=0, help="PROP-140: この step で止める (schedule は --steps のまま、段 0 の 40k)")
    ap.add_argument("--save-opt", action="store_true", help="PROP-140 m3: --save-at の ckpt に optimizer の状態も入れる (続きから学ぶ用)")
    a = ap.parse_args()
    a.merge_p = 0.6 if a.view == "merged" else 0.0
    NB = N_BITS_AHMED if a.bits == "ahmed" else N_BITS_PUB
    save_at = {int(x) for x in a.save_at.split(",") if x}
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = f"fp_{a.view}_h{a.half}{a.tag}" if a.half >= 0 else f"fp_{a.view}_all{a.tag}"
    dev = "cuda"
    torch.manual_seed(a.seed)
    D = Data(a.half, a.val_frac, a.seed, a.oof_salt, a.drop_j_keys, a.bits, a.exclude_keys, a.include_j, a.exclude_rows, a.no_j_filter)
    ps_stats = D.load_pseudo(a.pseudo, a.seed) if a.pseudo else None
    if a.pseudo:
        assert a.neg_mode == "uniform", "擬似の行は uniform の decoy だけ"
    assert a.neg_mode == "uniform" or a.neg_rng == "split", "hard は --neg-rng split とセット (学習 batch の乱数を C' と揃える)"
    tc_stats = D.build_tc(a.tc_min, a.tc_top) if a.neg_mode == "hard" else None
    hashes = {}
    if a.hash_batches > 0:
        import hashlib

        h = hashlib.sha256()
        g = batches(D, a, a.seed * 1000 + 0, "train")
        for _ in range(a.hash_batches):
            inp, pos, _c, _e = next(g)
            arr_hash(h, list(inp) + [pos])
        hashes["train_inp"] = h.hexdigest()
        print(f"train batch hash ({a.hash_batches}): {hashes['train_inp']}", flush=True)
    PFP = torch.from_numpy(np.unpackbits(D.pfp_packed, axis=1)[:, :NB]).to(dev)  # uint8 [n_pool, 6930]
    if a.neg_mode == "hard":  # PROP-025: 6,930 bit が同一かを行の 64 bit hash で判定 (難例の除外用)
        import hashlib

        PH = torch.as_tensor(np.array([int.from_bytes(hashlib.blake2b(r.tobytes(), digest_size=8).digest(), "little", signed=True)
                                       for r in D.pfp_packed], np.int64), device=dev)
    del D.pfp_packed
    net = build_net(NB, 512, 6)
    if a.pseudo:  # PROP-140: 擬似の専用の印 (5)。他の parameter の初期値は base と同じ (置き換えは build の後)
        net.ins = torch.nn.Embedding(6, 512)
    net = net.to(dev)
    # SinEmb の波長は公開 checkpoint と同じ定数 (公開の module が __init__ で作る値) — 学習でも同じ値を使う
    import math as _m
    for emb in (net.mz_emb, net.nl_emb, net.prec_emb):
        n = emb.inv.numel()
        wav = torch.pow(10.0, (3.2 - (-2.0)) * torch.linspace(0, 1, n) + (-2.0))
        emb.inv.copy_((2 * _m.pi / wav).to(dev))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))

    def lr_at(s):
        if s < a.warm:
            return a.lr * s / max(1, a.warm)
        p = (s - a.warm) / max(1, a.steps - a.warm)
        return a.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))

    # batch 生成を fork した子で回す (CUDA 初期化前に fork できないので、torch の DataLoader の worker を使う)
    class It(torch.utils.data.IterableDataset):
        def __iter__(self):
            w = torch.utils.data.get_worker_info()
            yield from batches(D, a, a.seed * 1000 + (w.id if w else 0), "train")

    dl = iter(torch.utils.data.DataLoader(It(), batch_size=None, num_workers=max(a.loaders, 1),
                                          prefetch_factor=4, persistent_workers=True))
    vrng = np.random.default_rng(a.seed + 1)
    vids = vrng.choice(D.va, size=min(2048, len(D.va)), replace=False)  # 固定の val 抽出 (公開は毎回引き直し)
    vbatches = [D.batch(vids[s:s + 128], a.K, np.random.default_rng(s), aug=False, merge_p=a.merge_p)
                for s in range(0, len(vids), 128)]  # val は常に一様・共有乱数 (PROP-025: C と同じ物差し)
    if a.hash_batches > 0:
        import hashlib

        h = hashlib.sha256()
        for vin, vpos, vcand in vbatches:
            arr_hash(h, list(vin) + [vpos, vcand])
        hashes["val"] = h.hexdigest()
        print(f"val batch hash: {hashes['val']}", flush=True)

    def T(x, dt=None):
        t = torch.as_tensor(np.asarray(x), device=dev)
        return t if dt is None else t.to(dt)

    def scores(z, cand):
        FPc = PFP[T(cand) if not torch.is_tensor(cand) else cand].float()
        raw = torch.bmm(FPc, z.unsqueeze(-1)).squeeze(-1)
        return (raw - raw.mean(1, keepdim=True)) / math.sqrt(NB)

    def fwd(inp):
        mz, it, pad, prec, ad, ins, ce, mode = inp
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(T(mz), T(it), T(pad), T(prec, torch.float32), T(ad, torch.long), T(ins, torch.long),
                    T(ce, torch.float32), T(mode, torch.float32))
        return z.float()

    if a.eval_ckpt:  # PROP-096 identity (3): 保存した ckpt で学習時と同じ val を測り直す (学習しない)
        ck = torch.load(a.eval_ckpt, map_location=dev, weights_only=False)
        assert ck["nbits"] == NB, (ck["nbits"], NB)
        net.load_state_dict(ck["model"], strict=True)
        net.eval()
        accs, bces = [], []
        with torch.no_grad():
            for vin, vpos, vcand in vbatches:
                vz = fwd(vin)
                bces.append(F.binary_cross_entropy_with_logits(vz, PFP[T(vpos)].float()).item())
                accs.append((scores(vz, vcand).argmax(1) == 0).float().mean().item())
        print(f"EVAL {a.eval_ckpt} step {ck['step']} val_hardneg_top1 {float(np.mean(accs)):.6f} val_bce {float(np.mean(bces)):.6f}", flush=True)
        return

    best, bad, hist = -1.0, 0, []
    t0 = time.time()
    run = {"b": 0.0, "c": 0.0, "acc": 0.0, "n": 0}
    nst = {"uniq": 0.0, "hard_ok": 0.0, "ident": 0.0, "n": 0, "j_tc": 0.0, "j_unif": 0.0, "j_hard": 0.0}
    # PROP-025: decoy の枠ごとに J の metric key が引かれた割合 (本番では test 正解が pool に入る → 難例枠がそれを強く押すかの材料)
    _jk = set(pd.read_parquet(SPLIT / "groups.parquet", columns=["metric_key", "fold"]).query("fold == 'J'")["metric_key"])
    JM = torch.as_tensor(np.isin(D.pkey, list(_jk)), device=dev)
    print(f"decoy pool 内の J key: {int(JM.sum())} 構造", flush=True)  # PROP-025: decoy の一意数・難例枠の充足・同一 FP 除外の割合

    def mine(z, pos, cand, extra):
        """PROP-025 H: 窓の一意な M 本を現在の z で採点し上位 k2 を cand に足す (勾配なし)。"""
        fb, ab = T(extra[0], torch.long), T(extra[1], torch.long)
        with torch.no_grad():
            # 難例の候補: 窓 [a, b) が M 本以下なら全部、多ければ M 本を復元抽出 → 重複・正解自身を無効化 (一意化してから上位を選ぶ)
            W = (ab[:, 1] - ab[:, 0]).unsqueeze(1)
            ar = torch.arange(a.m_model, device=dev).unsqueeze(0)
            off = torch.where(W <= a.m_model, ar, (torch.rand(len(W), a.m_model, device=dev) * W).long())
            mp = ab[:, :1] + off
            valid = (off < W) & (mp != pos.unsqueeze(1))
            srt, order = mp.masked_fill(~valid, -1).sort(1)
            first = torch.ones_like(valid)
            first[:, 1:] = srt[:, 1:] != srt[:, :-1]
            valid = valid & torch.zeros_like(valid).scatter(1, order, first)
            mp = mp.masked_fill(~valid, 0)
            FPm = PFP[mp.clamp(min=0)]
            ident = (PH[mp] == PH[pos].unsqueeze(1)) & valid
            dup = (mp.unsqueeze(-1) == cand[:, 1:].unsqueeze(1)).any(-1)
            sc = torch.bmm(FPm.to(torch.bfloat16), z.detach().to(torch.bfloat16).unsqueeze(-1)).squeeze(-1).float()
            sc = sc.masked_fill(~valid | ident | dup, float("-inf"))
            top = sc.topk(a.k_model, dim=1)
            ok = torch.isfinite(top.values)
            pick = torch.where(ok, mp.gather(1, top.indices), fb)
            nst["hard_ok"] += ok.float().mean().item()
            nst["ident"] += (ident.sum() / valid.sum().clamp(min=1)).item()
        return torch.cat([cand, pick], 1)

    def abort_check(step1, va, vb):
        if not math.isfinite(vb):
            return f"val_bce が非有限 ({vb})"
        if a.abort_ref is None or step1 not in {int(x) for x in a.abort_steps.split(",")}:
            return None
        ref = None
        for _ in range(90):  # 参照 run (C') の同じ step の val を最大 15 分待つ
            try:
                hh = json.load(open(a.abort_ref))["hist"]
                ref = next((x for x in hh if x["step"] == step1), None)
            except (OSError, ValueError):
                ref = None
            if ref is not None:
                break
            time.sleep(10)
        if ref is None:
            print(f"  中止判定: 参照 {a.abort_ref} に step {step1} が無い → 判定せず続行", flush=True)
            return None
        print(f"  中止判定 step {step1}: 本 run {va:.4f} vs 参照 {ref['val_hardneg_top1']:.4f} (margin {a.abort_margin})", flush=True)
        if va < ref["val_hardneg_top1"] - a.abort_margin:
            return f"val top1 {va:.4f} < 参照 {ref['val_hardneg_top1']:.4f} − {a.abort_margin}"
        return None

    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        inp, pos, cand, extra = next(dl)
        z = fwd(inp)
        y = PFP[T(pos)].float()
        lb = F.binary_cross_entropy_with_logits(z, y)
        cand = T(cand, torch.long)
        if extra is not None:
            cand = mine(z, T(pos, torch.long), cand, extra)
        if a.neg_rng == "split":
            cs = cand[:, 1:].sort(1).values
            nst["uniq"] += ((cs[:, 1:] != cs[:, :-1]).sum(1) + 1).float().mean().item()
            nst["n"] += 1
            jm = JM[cand[:, 1:]].float()
            if a.neg_mode == "hard":
                k1, k2 = a.k_tc, a.k_model
                nst["j_tc"] += jm[:, :k1].mean().item()
                nst["j_unif"] += jm[:, k1:-k2].mean().item()
                nst["j_hard"] += jm[:, -k2:].mean().item()
            else:
                nst["j_unif"] += jm.mean().item()
        sc = scores(z, cand)
        lc = F.cross_entropy(sc, torch.zeros(len(pos), dtype=torch.long, device=dev))
        loss = lb + a.lam * lc
        if not torch.isfinite(loss):
            print(f"  step {step}: 非有限の loss、skip", flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        run["b"] += lb.item()
        run["c"] += lc.item()
        run["acc"] += (sc.argmax(1) == 0).float().mean().item()
        run["n"] += 1
        if step % 200 == 0:
            el = time.time() - t0
            n = max(run["n"], 1)
            print(f"step {step} bce {run['b'] / n:.4f} ctr {run['c'] / n:.4f} top1 {run['acc'] / n:.3f} "
                  f"lr {lr_at(step):.2e} {el:.0f}s {(step + 1) * a.bs / max(el, 1):.0f} spec/s"
                  + (f" uniq {nst['uniq'] / max(nst['n'], 1):.1f} hard_ok {nst['hard_ok'] / max(nst['n'], 1):.3f}"
                     f" ident {nst['ident'] / max(nst['n'], 1):.4f}" if nst["n"] else ""), flush=True)
            run = {"b": 0.0, "c": 0.0, "acc": 0.0, "n": 0}
        if (step + 1) in save_at:  # PROP-096 R13: 段 1 の見切りを同じ step どうしで比べるため (val の打ち切りより前に保存)
            torch.save({"model": net.state_dict(), "step": step + 1, "nbits": NB, "d": 512, "layers": 6,
                        **({"opt": opt.state_dict()} if a.save_opt else {})},
                       out / f"{name}_s{step + 1}.pt")
            print(f"  SAVE step {step + 1} → {name}_s{step + 1}.pt", flush=True)
        if (step + 1) % a.val_every == 0:
            net.eval()
            accs, bces = [], []
            with torch.no_grad():
                for vin, vpos, vcand in vbatches:
                    vz = fwd(vin)
                    bces.append(F.binary_cross_entropy_with_logits(vz, PFP[T(vpos)].float()).item())
                    accs.append((scores(vz, vcand).argmax(1) == 0).float().mean().item())
            va = float(np.mean(accs))
            better = va > best
            hist.append({"step": step + 1, "val_hardneg_top1": va, "val_bce": float(np.mean(bces)),
                         "sec": round(time.time() - t0)})
            print(f"  VAL step {step + 1} bce {np.mean(bces):.4f} hardneg-top1 {va:.3f}" + ("  <- best" if better else ""),
                  flush=True)
            net.train()
            if better:
                best, bad = va, 0
                torch.save({"model": net.state_dict(), "step": step + 1, "nbits": NB, "d": 512, "layers": 6},
                           out / f"{name}.pt")
            else:
                bad += 1
            nn = max(nst["n"], 1)
            json.dump({"name": name, "args": vars(a), "best_val_hardneg_top1": best, "hist": hist, "pseudo": ps_stats,
                       "n_train": int(len(D.tr)), "n_val": int(len(D.va)), "hashes": hashes, "tc_stats": tc_stats,
                       "neg_stats_cum": {"uniq_mean": nst["uniq"] / nn, "hard_ok_mean": nst["hard_ok"] / nn,
                                         "ident_excl_mean": nst["ident"] / nn, "n_steps": nst["n"],
                                         "j_key_frac": {"tc": nst["j_tc"] / nn, "uniform": nst["j_unif"] / nn,
                                                        "hard": nst["j_hard"] / nn}}},
                      open(out / f"{name}.json", "w"), indent=1)
            why = abort_check(step + 1, va, float(np.mean(bces)))
            if why:
                print(f"ABORT (PROP-025 中止条件): {why}", flush=True)
                sys.exit(3)
            if bad >= a.patience:
                print(f"val が {a.patience} 回改善しない → 打ち切り", flush=True)
                break
        if a.stop_at and step + 1 >= a.stop_at:
            print(f"--stop-at {a.stop_at} → 止める", flush=True)
            break
        if (time.time() - t0) / 60 > a.max_minutes:
            print("時間上限 → 打ち切り (best-val の checkpoint を残す)", flush=True)
            break
    assert best > 0, "val が一度も計測されていない"
    if a.save_last:
        torch.save({"model": net.state_dict(), "step": step + 1, "nbits": NB, "d": 512, "layers": 6},
                   out / f"{name}_last.pt")
    print(f"DONE {name} best hardneg-top1 = {best:.3f}", flush=True)


if __name__ == "__main__":
    main()
