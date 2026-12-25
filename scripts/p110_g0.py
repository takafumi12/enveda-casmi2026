"""PROP-110 段 0b gate 0 (G0-1〜G0-3、CPU)。G0-4 は p110_panel.py (塊を作った後)、G0-5/6 はコード経路の確認で doc に書く。
G0-1: MM2 全 18,544 本の train との最大 cos (同じ metric key・同じ adduct・precursor ±0.01、p034 の cosine) と、
      cos ≥ 0.95 の相手の出どころ (ingest_lib・instrument_type・CE の差)。train 重複の候補の規則
      「相手が QTOF 系 (instrument に tof を含み tims を含まない) で |ΔCE| ≤ 1 eV かつ cos ≥ 0.95」を数える
G0-2: 構成 (NP_Score・質量・adduct・極性・CE・本数・元素・知名度・ペプチド) を J-np・J-alt・J-c1 と並べる
G0-3: (b) δ の行の query (H ∪ J-e180) との構造の一致 (0 のはず) / (c) P の sim 行の最悪の帯 [仮] / (d) MSG との重なり
同一性は casmi.metric の key (p034 の open_keys.parquet = metric_key の写し)。
出力: data/processed/p110/mm2_spec.parquet (spectrum ごと、git 外) / experiments/evidence/p110-g0/g0.json (集計だけ)
usage: scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p110_g0.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from p034_g0 import cosine  # noqa: E402

D = Path(os.path.realpath(ROOT / "data"))
P = D / "processed"
OUTD = P / "p110"; OUTD.mkdir(parents=True, exist_ok=True)
EV = ROOT / "experiments/evidence/p110-g0"; EV.mkdir(parents=True, exist_ok=True)
WORKERS = int(os.environ.get("CASMI_MAX_WORKERS", "12"))
TEST_ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
                "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
G = {}


def q(s):
    s = pd.Series(s).dropna()
    return {str(x): round(float(s.quantile(x)), 3) for x in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(s) else {}


def vc(s, k=12):
    return {str(a): int(b) for a, b in pd.Series(s).value_counts().head(k).items()}


def qtof_like(s):
    s = str(s).lower()
    return ("tof" in s) and ("tims" not in s)


def _init():
    from casmi.spectra import Store
    G["st"] = Store()
    G["tm"] = pd.read_parquet(P / "train_meta.parquet", columns=["instrument_type", "collision_energy_ev", "ingest_lib"])


def _job(rows):
    from casmi.spectra import preprocess
    st, tm = G["st"], G["tm"]
    out = []
    for mz, it, prec, ce, trows in rows:
        qm, qi = preprocess(np.asarray(mz), np.asarray(it), prec)
        best, best_r, best_same, n_same, best_any = 0.0, -1, 0.0, 0, 0.0
        for r in trows:
            tmz, tit = st.get(int(r))
            c = cosine(qm, qi, tmz, tit)
            if c > best:
                best, best_r = c, int(r)
            tce = tm.collision_energy_ev.iat[int(r)]
            tce = np.asarray(tce, float).ravel() if tce is not None else np.zeros(0)
            if qtof_like(tm.instrument_type.iat[int(r)]) and len(tce):
                if len(tce) == 1 and abs(tce[0] - ce) <= 1.0:  # 単一 CE で 1 eV 以内 = 同じ取得の候補
                    n_same += 1
                    best_same = max(best_same, c)
                if np.abs(tce - ce).min() <= 1.0:  # 段階 CE の 1 つが近いものも含める (感度の記述)
                    best_any = max(best_any, c)
        out.append((best, best_r, best_same, n_same, len(trows), best_any))
    return out


def pmap(fn, items, chunk, init=None):
    parts = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    with get_context("spawn").Pool(WORKERS, initializer=init) as p:
        return [v for part in p.map(fn, parts) for v in part]


def elem_class(smi):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return "parse_fail"
    el = {a.GetSymbol() for a in m.GetAtoms()}
    if el <= {"C", "H", "N", "O"}:
        return "CHNO"
    return "halo_S_P_other"


def is_peptide(smi):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return False
    pat = Chem.MolFromSmarts("[NX3][CX4][CX3](=O)[NX3][CX4][CX3](=O)")  # 2 連続のアミド主鎖
    return m.HasSubstructMatch(pat)


def main():
    cols = ["source", "library", "smiles", "adduct", "ionization_mode", "instrument_type", "collision_energy_ev",
            "precursor_mz", "accession"]
    d = pd.read_parquet(D / "external/open_msms/public_spectra.parquet", columns=cols)
    d["ri"] = np.arange(len(d))
    d = d[d.source == "multims2"].reset_index(drop=True)
    km = pd.read_parquet(P / "p034/open_keys.parquet")
    d = d.merge(km, on="smiles", how="left")
    assert len(d) == 18544 and d.key.notna().mean() > 0.99, (len(d), d.key.notna().mean())
    assert set(d.adduct) <= set(TEST_ADDUCTS), set(d.adduct) - set(TEST_ADDUCTS)

    g = pd.read_parquet(P / "splits/split_v2/groups.parquet",
                        columns=["metric_key", "fold", "group_id", "np_score", "mono_mass", "main_lib", "normalized_smiles"])
    g = g.dropna(subset=["metric_key"]).drop_duplicates("metric_key")
    hk = set(pd.read_parquet(P / "p096/h_set.parquet").metric_key.dropna())
    msg = set(pd.read_parquet(P / "p003/msg_keys.parquet").key.dropna())
    d = d.merge(g[["metric_key", "fold", "group_id", "np_score", "mono_mass", "main_lib"]],
                left_on="key", right_on="metric_key", how="left")
    d["in_train"] = d.metric_key.notna()
    d["in_J"] = d.fold.eq("J")
    d["in_H"] = d.key.isin(hk)
    assert len(hk) > 1000 and len(msg) > 25_000

    # --- G0-1: train との最大 cos と出どころ ---
    tm = pd.read_parquet(P / "train_meta.parquet", columns=["row", "normalized_smiles", "adduct", "precursor_mz"])
    lk = pd.read_parquet(P / "label_keys.parquet", columns=["normalized_smiles", "metric_key"])
    tm = tm.merge(lk, on="normalized_smiles", how="left").dropna(subset=["metric_key"])
    tm["pk"] = tm.metric_key + "|" + tm.adduct.astype(str)
    sel = d.in_train
    need = set(d.loc[sel, "key"] + "|" + d.loc[sel, "adduct"])
    tm = tm[tm.pk.isin(need)]
    tidx = tm.groupby("pk").agg(rows=("row", list), precs=("precursor_mz", list))
    spec = pd.read_parquet(D / "external/open_msms/public_spectra.parquet",
                           columns=["ms2_mzs", "ms2_normalized_intensities"]).iloc[d.ri.values]
    assert len(spec) == len(d)
    jobs = []
    for (k, a, prec, ce, intr), mz, it in zip(d[["key", "adduct", "precursor_mz", "collision_energy_ev", "in_train"]]
                                                .itertuples(index=False), spec.ms2_mzs, spec.ms2_normalized_intensities):
        pk = f"{k}|{a}"
        trows = []
        if intr and pk in tidx.index:
            rr, pp = tidx.at[pk, "rows"], np.asarray(tidx.at[pk, "precs"], float)
            trows = [r for r, p_ in zip(rr, pp) if abs(p_ - prec) <= 0.01][:500]
        jobs.append((mz, it, prec, float(ce), trows))
    res = pmap(_job, jobs, 100, _init)
    d["max_cos"], d["best_row"], d["max_cos_same_acq"], d["n_same_acq"], d["n_ref"], d["max_cos_anyce"] = zip(*res)
    tmeta = pd.read_parquet(P / "train_meta.parquet", columns=["ingest_lib", "instrument_type", "collision_energy_ev"])
    br = d.best_row.values
    ok = br >= 0
    d["best_lib"] = None; d["best_instr"] = None; d["best_ce"] = None
    d.loc[ok, "best_lib"] = tmeta.ingest_lib.values[br[ok]]
    d.loc[ok, "best_instr"] = tmeta.instrument_type.values[br[ok]]
    d.loc[ok, "best_ce"] = [";".join(f"{v:g}" for v in np.asarray(x, float).ravel()) if x is not None else "nan"
                            for x in tmeta.collision_energy_ev.values[br[ok]]]
    d["cos_layer"] = pd.cut(d.max_cos, [-1, 0.8, 0.95, 2], right=False, labels=["lt080", "080_095", "ge095"]).astype(str)
    d["dup_rule"] = d.max_cos_same_acq >= 0.95
    hi = d[d.max_cos >= 0.95]
    g01 = dict(
        n_spec=len(d), n_in_train_struct_spec=int(d.in_train.sum()),
        has_ref_frac=round(float((d.n_ref > 0).mean()), 4),
        cos_layer=vc(d.loc[d.in_train, "cos_layer"]), max_cos_q=q(d.loc[d.n_ref > 0, "max_cos"]),
        ge095=dict(n=len(hi), best_lib=vc(hi.best_lib), best_instr=vc(hi.best_instr, 15),
                   best_ce=vc(hi.best_ce, 15), mm2_ce=vc(hi.collision_energy_ev), best_qtof_like=int(hi.best_instr.map(qtof_like).sum())),
        dup_rule=dict(desc="QTOF 系 (tof を含み tims を含まない) かつ |ΔCE|≤1 eV の相手で cos≥0.95",
                      n_spec=int(d.dup_rule.sum()), n_struct_all_dup=None),
        dup_rule_anyce_n_spec=int((d.max_cos_anyce >= 0.95).sum()),
        n_same_acq_candidates_q=q(d.loc[d.n_ref > 0, "n_same_acq"]),
    )
    d.drop(columns=["smiles"]).to_parquet(OUTD / "mm2_spec.parquet", index=False)

    # --- 候補構造 ---
    c = d[d.in_train & ~d.in_J & ~d.in_H].copy()
    st = c.groupby("key").agg(n=("key", "size"), n_keep=("dup_rule", lambda x: int((~x).sum()))).reset_index()
    g01["dup_rule"]["n_struct_all_dup"] = int((st.n_keep == 0).sum())
    g01["cand_struct"] = int(len(st)); g01["cand_struct_with_keep"] = int((st.n_keep > 0).sum())
    g01["stop_check"] = "A < 600 なら論点 1 を全部に" if (st.n_keep > 0).sum() < 1200 else "pass (候補構造 ≥ 1,200)"

    # --- G0-2: 構成 ---
    keep = c[~c.dup_rule]
    s = keep.groupby("key").agg(n=("key", "size"), np_score=("np_score", "first"), mono_mass=("mono_mass", "first"),
                                n_neg=("ionization_mode", lambda x: int((x == "negative").sum()))).reset_index()
    smi = g.set_index("metric_key").normalized_smiles
    s["smiles"] = s.key.map(smi)
    s["elem"] = s.smiles.map(elem_class)
    s["peptide"] = s.smiles.map(is_peptide)
    from casmi.popularity import PopLookup
    from casmi.pubchem import PubChemIndex
    pl = PopLookup(PubChemIndex(P / "pubchem_idx"), np.load(P / "pubchem_pop/pop.npy", mmap_mode="r"))
    s["pop"] = [pl.get(x) for x in s.smiles]
    pan = pd.read_parquet(P / "splits/split_v2/panels.parquet")
    ref = {}
    for pn in ["J-np", "J-alt", "J-c1"]:
        x = pan[pan.panel == pn]
        if not len(x):
            continue
        tsm = x.truth_smiles.tolist()
        ref[pn] = dict(n=len(x), np_score_q=q(x.np_score), mass_q=q(x.mono_mass), n_spec_q=q(x.n_spectra),
                       elem=vc(pd.Series(tsm).map(elem_class)),
                       peptide_frac=round(float(pd.Series(tsm).map(is_peptide).mean()), 3),
                       pop_q=q([pl.get(t) for t in tsm]))
    g02 = dict(mm2_keep=dict(n=len(s), np_score_q=q(s.np_score), mass_q=q(s.mono_mass), n_spec_q=q(s.n),
                             elem=vc(s.elem), peptide_frac=round(float(s.peptide.mean()), 3),
                             pop_q=q(s["pop"]), pop_hit=round(float(s["pop"].notna().mean()), 3),
                             adduct=vc(keep.adduct), ion_mode=vc(keep.ionization_mode), ce=vc(keep.collision_energy_ev),
                             struct_with_neg=int((s.n_neg > 0).sum()), library=vc(keep.library)),
               ref=ref, panels_available=sorted(pan.panel.unique().tolist()))
    s[["key", "n", "np_score", "mono_mass", "elem", "peptide", "pop"]].to_parquet(OUTD / "mm2_struct.parquet", index=False)

    # --- G0-3 ---
    rq = set(hk) | set(g.loc[g.fold.eq("J"), "metric_key"])  # δ の行 = H ∪ J-e180 (J の部分集合) の構造
    lib_frac = keep.drop_duplicates("key").main_lib.value_counts(normalize=True)
    # 公開の engine 2 用の行の 7 集合: 抜き出し数 / その library の train 構造数 = 抜き出し率 [仮]
    nlib = g.main_lib.value_counts()
    draw = {"gnps": 400, "pluskal_ms2": 400, "riken": 300, "mona": 300, "msdial": 300, "massbank": 300}
    worst = sum(min(1.0, n / max(1, nlib.get(lb, 1))) * float(lib_frac.get(lb, 0.0)) for lb, n in draw.items())
    g03 = dict(b_struct_overlap_delta_rows=int(s.key.isin(rq).sum()),
               c_worst_band_frac=round(worst, 4), c_desc="Σ(抜き出し数/その main_lib の train 構造数)×A の構造のその lib の割合 [仮]",
               c_main_lib=vc(keep.drop_duplicates("key").main_lib),
               d_msg_overlap=int(s.key.isin(msg).sum()))
    assert g03["b_struct_overlap_delta_rows"] == 0, "G0-3 (b) が 0 でない → 止めて調べる"
    out = dict(G0_1=g01, G0_2=g02, G0_3=g03)
    json.dump(out, open(EV / "g0.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
