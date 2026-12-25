#!/usr/bin/env python3
"""info-preproc-window の要約: e180_window_per_mol.parquet + e180_out91_recheck.parquet → experiments/evidence/info-preproc/window_summary.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/info_preproc_window_summary.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = Path("/path/to/enveda/data/processed/info-preproc")
EV = ROOT / "experiments/evidence/info-preproc"


def q(s):
    return {str(k): round(float(v), 3) for k, v in s.quantile([0, .05, .25, .5, .75, .95, 1]).items()}


def adduct_mix(s):
    return {k: int(v) for k, v in s.str.split(",").explode().value_counts().items()}


def rate(g):
    return {str(k): dict(n=int(v["size"]), absent_rate=round(float(v["mean"]), 4)) for k, v in g.iterrows()}


def main():
    m = pd.read_parquet(D / "e180_window_per_mol.parquet")
    r = pd.read_parquet(D / "e180_out91_recheck.parquet")
    m = m.merge(r, on="molecule_id", how="left")
    assert len(m) == 1616 and int(m.in_window.sum()) == 1525 and len(r) == 91
    fix = m.own_truthwin_nofilter.fillna(False).astype(bool)
    m["in_fixed"] = m.in_window | fix
    m["cls"] = np.where(m.in_window, "in_window", np.where(m.in_fixed, "artifact_skeleton", "absent"))
    p = m[m.in_panel].copy()
    ab = m[m.cls == "absent"]
    p["absent"] = p.cls == "absent"
    by_n = rate(p.groupby(p.n_spec.clip(upper=6)).absent.agg(["size", "mean"]))
    by_ce = rate(p.groupby(pd.cut(p.ce_mean, [0, 25, 35, 45, 60, 200]), observed=True).absent.agg(["size", "mean"]))
    by_mh = rate(p.groupby("has_MH").absent.agg(["size", "mean"]))
    rk = pd.read_parquet(ROOT / "experiments/evidence/p033-parts/ranks_e180_all1572.parquet")[["molecule_id", "A+p4"]]
    pr = p.merge(rk, on="molecule_id")
    assert len(pr) == 1572
    pr["rr"] = np.where(pr["A+p4"] <= 25, 1.0 / pr["A+p4"], 0.0)
    mrr_in = {str(k): round(float(v), 4) for k, v in pr[pr.cls != "absent"].groupby("has_MH").rr.mean().items()}
    mrr_in_all = round(float(pr[pr.cls != "absent"].rr.mean()), 4)
    pct_fix = p.pct_targetwin_nofilter.fillna(False).astype(bool)
    pct_in = int(p.pct_in_target_win.sum() + pct_fix.sum())
    n_abs = int((m.cls == "absent").sum())
    # absent の MGF の PUBCHEM_CID が PubChem の CID-SMILES (索引の元、2026-09) にあるか。陽性対照は窓内の分子の CID 3 本
    import subprocess
    ab_cids = sorted(int(c) for c in ab.mgf_cid if c > 0)
    pos_cids = sorted(int(c) for c in m[m.in_window & (m.mgf_cid > 1.3e8)].mgf_cid.head(3))
    D.joinpath("cids_query.txt").write_text("\n".join(map(str, ab_cids + pos_cids)) + "\n")
    hit = subprocess.run(["bash", "-c", "zcat /path/to/enveda/data/external/pubchem/CID-SMILES.gz | "
                          f"awk -F'\\t' 'NR==FNR{{w[$1]=1;next}} ($1 in w){{print $1}}' {D / 'cids_query.txt'} -"],
                         capture_output=True, text=True, check=True).stdout.split()
    hit = {int(x) for x in hit}
    assert all(c in hit for c in pos_cids), "CID 照合の陽性対照が外れた"
    absent_cid_in_dump = sum(c in hit for c in ab_cids)
    out = dict(
        definition=dict(
            source="experiments/evidence/p028-g0/pc_reach.json (enveda180: in_window 1525 / n 1616 = 94.4%)",
            denominator=("E180 の train・MSG 外・test の 10 adduct を 1 本以上持つ構造 1616 (metric key で一意)。PubChem だけの層ではなく"
                         " E180 の残り全体 (残りは pool/COCONUT/BIO に 0 件 = 実質全部が PubChem だけ or どこにも無い層)。部品解析の panel"
                         " e180_all1572 はこのうち std adduct の 1572"),
            window="正解自身の中性換算質量 ±10 ppm、自前の PubChem 索引 (pubchem_idx 91.2M 行)。precursor 由来ではない",
            n=1616, in_window_orig=1525, out_orig=91, out_orig_in_panel=int((~p.in_window).sum())),
        recheck=dict(
            artifact_skeleton=int((m.cls == "artifact_skeleton").sum()), absent=n_abs,
            in_window_fixed=int(m.in_fixed.sum()), in_window_fixed_frac=round(float(m.in_fixed.mean()), 4),
            artifact_all_stereo_sensitive=bool(m[m.cls == "artifact_skeleton"].skel_stereo_sensitive.all()),
            absent_stereo_sensitive=int(ab.skel_stereo_sensitive.sum()),
            skel_stripped_recovers=int(m.own_truthwin_skel_stripped.fillna(False).astype(bool).sum()),
            note=("casmi.pubchem.skeleton が stereo つきの正解と stereo 除去済みの索引行で別の文字列を返す → p006 の member の骨格の前選別で"
                  " key の照合に行かず窓外と数えた。前選別なしで hform 一致の全行に metric key を当てると 43 分子が窓内。正解を stereo 除去して"
                  "から骨格を取れば同じ 43 が戻る。本線 (b421 の PubChem channel) は score_key を直接計算し骨格を使わないので本線の損ではない")),
        mainline_window=dict(
            panel_n=1572, own_idx_target_eq_truth=bool((p.own_in_target_win == p.in_window).all()),
            pct_target_in=pct_in, pct_target_out=int(len(p) - pct_in),
            note="本線の窓 (precursor − adduct shift の median ±10 ppm、pctier) の在否は正解質量の窓と全分子で一致 = 窓の中心の誤差で落ちる分子 0"),
        a_ppm=dict(all_panel=q(p.ppm), in_window=q(p[p.cls != "absent"].ppm), absent=q(p[p.cls == "absent"].ppm),
                   abs_gt10_panel=int((p.ppm.abs() > 10).sum()), abs_gt5_panel=int((p.ppm.abs() > 5).sum()),
                   nm_spread_ppm=q(p.nm_spread_ppm), mgf_precursor_ppm_med=q(m.mgf_prec_ppm_med.dropna())),
        b_adduct=dict(absent_lib_adducts=adduct_mix(ab.lib_adducts), in_lib_adducts=adduct_mix(m[m.cls != "absent"].lib_adducts),
                      absent_truth_charged=int((ab.truth_charge_raw != 0).sum()), all_truth_charged=int((m.truth_charge_raw != 0).sum())),
        c_index=dict(absent_with_mgf_cid=int((ab.mgf_cid > 0).sum()), absent_cid_in_own_idx=int((ab.cid_in_own_idx == 1).sum()),
                     absent_cid_in_pubchem_dump=absent_cid_in_dump, cid_lookup_positive_control=f"{len(pos_cids)}/{len(pos_cids)}",
                     artifact_with_mgf_cid=int((m[m.cls == "artifact_skeleton"].mgf_cid > 0).sum()),
                     artifact_cid_in_own_idx=int((m[m.cls == "artifact_skeleton"].cid_in_own_idx == 1).sum()),
                     note=("absent は正解質量の窓で重原子組成の一致する全行に metric key を当てても 0 件 (前選別なし)。正解は全部電荷 0、"
                           "索引は中和 + 中性換算質量なので、電荷・塩の型の取りこぼしは無い")),
        d_nspec_ce=dict(absent_rate_by_nspec=by_n, absent_rate_by_ce=by_ce, absent_rate_by_has_MH=by_mh),
        types=dict(calibration=0, neutralization_notation=0, unfixable_absent_from_pubchem=n_abs,
                   measurement_artifact_not_pipeline_loss=int((m.cls == "artifact_skeleton").sum()), fixable_in_pipeline=0),
        lb_bound=dict(fixable_mols=0, mrr_A_p4_in_window_by_MH=mrr_in, mrr_A_p4_in_window_all=mrr_in_all,
                      bound_if_absent_were_reachable_e180=round(n_abs / 1616 * mrr_in_all, 4),
                      bound_if_absent_were_reachable_test=round(n_abs / 1616 * mrr_in_all * 0.35 / 1.0, 4),
                      arithmetic=("直せる分子 0 → 上限 0 [計]。参考: 正解が PubChem に無い 48 (3.0%) が仮に窓に入っても E180 で 3.0% × 窓内 MRR"
                                  " (A+p4) ≈ 上の値、test 型へは × r_pc 0.35 [仮定] (E180 の残りは全部 PubChem だけの層なので層の比で換算)。"
                                  "ただし PubChem に無い正解は窓・中心・表記の修正では取れない")),
    )
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(EV / "window_summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
