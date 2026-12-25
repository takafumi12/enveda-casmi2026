"""PROP-054 段 1 の採点と線 (線は p054-prereg で固定、PROP-054 §3)。

採点は p046_score.py と同じ (stereo 除去 + casmi.metric の key で重複除去・25 本、25 位の外は 26 位 = 0 点)。基準 = base (= A+p4+q1q2 の再生)。
  ΔPO = 0.84·ΔE180-MH + 0.16·ΔE180-非MH、ΔPO′ = E180-MH を兄弟あり 0.72 / なし 0.28 で混ぜ直した版、ΔPI = ΔMB116
  D(f) = f·ΔPO + (1−f)·ΔPI、f = 0.40 / 0.52 / 0.60、CI は panel ごとの分子の復元抽出 2,000 回 (seed 54)
  線: R0-a identity (base vs p042: MB116 116/116・E180 ≥ 99%) / G1: S3 で D(0.40) > 0 ∧ D(0.52) > 0 ∧ D′(0.52) > 0 /
      G1-c: ΔE180-MH(S3) − ΔE180-MH(C-pop) > 0 / 動いた分子 (E180 + MB116、S3) ≥ 8。すべて点推定
  記述: C-shuf・C-pop の D、兄弟の層、正解の pop の三分位 (list に正解がある E180-MH)、cell 15 の後の list の位置の層、
        PubChem 1 位の入れ替わり、昇格 ∧ 1 位の入れ替わりの正解率 (新しい 1 位の pop < 5 / ≥ 5)、MB116 のペプチド / 非ペプチド
出力: experiments/evidence/p054-g0/{g0.json, per_molecule.parquet, table.csv}
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p054_score.py
"""
import json, os, sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
from casmi.metric import dedupe_candidates, metric_key, rdkit_version_ok  # noqa: E402

REP = os.path.join(ROOT, 'data/processed/p054/replay')
REP46 = os.path.join(ROOT, 'data/processed/p046/replay')
MF = os.path.join(ROOT, 'data/processed/p054/mf')
PAN = os.path.join(ROOT, 'data/processed/p033/panels')
OUT = os.path.join(ROOT, 'experiments/evidence/p054-g0')
SRCS = ('mb116', 'e180_400', 'e180_rest1172')
BASE, MAIN, CTRL, SHUF = 'base', 'S3', 'C-pop', 'C-shuf'
ARMS = [MAIN, CTRL, SHUF]
FS = (0.40, 0.52, 0.60)
W_MH, W_SIB, MIN_MOVED = 0.84, 0.72, 8


def _mk(s):
    try:
        return s, metric_key(s)
    except Exception:
        return s, None


def main():
    assert rdkit_version_ok()
    os.makedirs(OUT, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    meta = {p: json.load(open(os.path.join(REP, p, 'p054_replay_meta.json'))) for p in SRCS}
    df = pd.concat([pd.read_parquet(os.path.join(REP, p, 'p054_variants.parquet')) for p in SRCS])
    pcl = pd.concat([pd.read_parquet(os.path.join(REP, p, 'p054_pc.parquet')) for p in SRCS])
    dg = pd.concat([pd.read_parquet(os.path.join(REP46, p, 'p046_diag.parquet')) for p in SRCS]).set_index('molecule_id')
    mf = pd.concat([pd.read_parquet(os.path.join(MF, f'{p}.parquet')) for p in SRCS])
    truth = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'truth.parquet')) for p in SRCS])
    tk = dict(zip(truth.molecule_id, truth.key))
    lists = {}
    for v, m, s in zip(df.variant, df.molecule_id, df.smiles):
        lists[(v, m)] = dedupe_candidates([x for x in str(s).split(';') if x and x != 'CCO'], 25)
    uniq = sorted({x for l in lists.values() for x in l})
    with Pool(workers) as P:
        KEY = dict(P.map(_mk, uniq, chunksize=64))
    R = {}
    for (v, m), l in lists.items():
        ks = [KEY[x] for x in l]
        R.setdefault(v, {})[m] = ks.index(tk[m]) + 1 if tk[m] in ks else 26
    idn = {p: meta[p]['identity_base_vs_p042'] for p in SRCS}
    id_ok = idn['mb116']['n_same'] == idn['mb116']['n'] and all(idn[p]['frac'] >= 0.99 for p in SRCS[1:])
    mids = sorted(tk)
    mh = dg.adducts.str.contains(r'\[M\+H\]\+', regex=True)
    pan = {'MB116': [m for m in mids if m.startswith('mb_')],
           'E180_MH': [m for m in mids if m.startswith('e180_') and mh[m]],
           'E180_noMH': [m for m in mids if m.startswith('e180_') and not mh[m]]}
    assert [len(pan[k]) for k in pan] == [116, 408, 1164], [len(pan[k]) for k in pan]
    # 兄弟 (PROP-048 の定義、tc_max ≥ 0.7)
    tm = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k')
    is_sib = dict(zip(tm.molecule_id, tm.tc_max >= 0.7))
    assert all(m in is_sib for m in pan['E180_MH']), '兄弟の表に E180-MH の分子が欠ける'
    # cell 15 の後の PubChem list (key、runner の版) の中の正解の位置: runner の key と公式 key の照合は truth の key で行う
    pcd = {(v, m): json.loads(k) for v, m, k in zip(pcl.variant, pcl.molecule_id, pcl.pc_keys)}
    popk = {(m, k): p for m, k, p in zip(mf.molecule_id, mf.key, mf['pop'])}
    rr = lambda r: 1.0 / r if r <= 25 else 0.0
    rows = []
    for m in mids:
        pb = pcd.get((BASE, m), [])
        row = dict(molecule_id=m, panel=next(k for k in pan if m in pan[k]), lib_max=float(dg.at[m, 'lib_max']),
                   merged=bool(dg.at[m, 'merged']), promoted=bool(dg.at[m, 'promoted']), aggressive=bool(dg.at[m, 'aggressive']),
                   sib=bool(is_sib.get(m, False)), pc_pos_base=(pb.index(tk[m]) + 1) if tk[m] in pb else 0,
                   truth_pop=popk.get((m, tk[m]), np.nan))
        for v in R:
            row[f'r_{v}'] = R[v][m]
            pv = pcd.get((v, m), [])
            row[f'pctop_{v}'] = pv[0] if pv else None
        rows.append(row)
    pm = pd.DataFrame(rows).set_index('molecule_id')
    from p047_analyze import is_peptide                  # PROP-047 の定義 (正解に amide ≥ 3)
    from rdkit import Chem
    trs = dict(zip(truth.molecule_id, truth.smiles))
    pm['peptide'] = [bool(is_peptide(Chem.MolFromSmiles(trs[m]))) if m in pan['MB116'] else False for m in pm.index]
    rng = np.random.default_rng(54)
    boot = {k: rng.integers(0, len(v), size=(2000, len(v))) for k, v in pan.items()}
    sib_mask = np.array([pm.at[m, 'sib'] for m in pan['E180_MH']])

    def dvec(arm, k):
        return np.array([rr(pm.at[m, f'r_{arm}']) - rr(pm.at[m, f'r_{BASE}']) for m in pan[k]])

    def arm_stats(arm):
        d = {k: dvec(arm, k) for k in pan}
        mh_sib = W_SIB * d['E180_MH'][sib_mask].mean() + (1 - W_SIB) * d['E180_MH'][~sib_mask].mean()
        dpo = W_MH * d['E180_MH'].mean() + (1 - W_MH) * d['E180_noMH'].mean()
        dpo2 = W_MH * mh_sib + (1 - W_MH) * d['E180_noMH'].mean()
        dpi = d['MB116'].mean()
        bpo = W_MH * d['E180_MH'][boot['E180_MH']].mean(1) + (1 - W_MH) * d['E180_noMH'][boot['E180_noMH']].mean(1)
        bpi = d['MB116'][boot['MB116']].mean(1)
        out = dict(dPO=float(dpo), dPO_sibw=float(dpo2), dPI_MB116=float(dpi), dE180_MH=float(d['E180_MH'].mean()),
                   dE180_MH_sib=float(d['E180_MH'][sib_mask].mean()), dE180_MH_nosib=float(d['E180_MH'][~sib_mask].mean()),
                   n_sib=int(sib_mask.sum()), n_nosib=int((~sib_mask).sum()), dE180_noMH=float(d['E180_noMH'].mean()))
        for f in FS:
            b = f * bpo + (1 - f) * bpi
            out[f'D{f:.2f}'] = float(f * dpo + (1 - f) * dpi)
            out[f'D{f:.2f}_ci'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
            out[f'Dsibw{f:.2f}'] = float(f * dpo2 + (1 - f) * dpi)
        moved = 0
        for k, v in pan.items():
            up, dn = int((d[k] > 0).sum()), int((d[k] < 0).sum())
            t1 = int(sum(lists[(arm, m)][:1] != lists[(BASE, m)][:1] for m in v))
            pc1 = int(sum(pm.at[m, f'pctop_{arm}'] != pm.at[m, f'pctop_{BASE}'] for m in v))
            out[k] = dict(n=len(v), up=up, down=dn, final_top1_changed=t1, pubchem_top1_changed=pc1,
                          sign_p=float(binomtest(up, up + dn).pvalue) if up + dn else None)
            moved += up + dn
        out['n_moved'] = moved
        # 記述: cell 15 の後の list の位置 (基準) の層ごとの上下
        sub = pm.loc[pan['E180_MH']]
        dd = pd.Series(d['E180_MH'], index=pan['E180_MH'])
        lay = pd.cut(sub.pc_pos_base.replace(0, 99), [0, 1, 5, 25, 1000], labels=['1', '2-5', '6-25', 'none'])
        out['E180_MH_by_pcpos'] = {str(g): dict(n=int((lay == g).sum()), up=int((dd[lay == g] > 0).sum()),
                                               down=int((dd[lay == g] < 0).sum()), dsum_per408=float(dd[lay == g].sum() / len(dd)))
                                   for g in lay.cat.categories}
        # 記述: 正解の pop の三分位 (list に正解がある E180-MH)
        tp = sub.truth_pop.dropna()
        if len(tp) >= 30:
            q = np.quantile(tp, [1 / 3, 2 / 3])
            tl = pd.cut(tp, [-np.inf, q[0], q[1], np.inf], labels=['low', 'mid', 'high'])
            out['E180_MH_by_truth_pop'] = dict(cuts=[float(x) for x in q], **{
                str(g): dict(n=int((tl == g).sum()), dMRR=float(dd[tl.index[tl == g]].mean())) for g in tl.cat.categories})
        # 記述: 昇格 ∧ PubChem 1 位が入れ替わった分子の正解率を新しい 1 位の pop で
        pr = pm.loc[pan['E180_MH'] + pan['E180_noMH'] + pan['MB116']]
        sel = pr[pr.promoted & pr.merged & (pr[f'pctop_{arm}'] != pr[f'pctop_{BASE}'])]
        newpop = np.array([popk.get((m, pr.at[m, f'pctop_{arm}']), np.nan) for m in sel.index])
        hit = np.array([pr.at[m, f'pctop_{arm}'] == tk[m] for m in sel.index])
        hit0 = np.array([pr.at[m, f'pctop_{BASE}'] == tk[m] for m in sel.index])
        out['promoted_top1_swapped'] = {name: dict(n=int(msk.sum()), new_top_is_truth=int(hit[msk].sum()),
                                                   old_top_was_truth=int(hit0[msk].sum()))
                                        for name, msk in (('new_pop_lt5', newpop < 5), ('new_pop_ge5', newpop >= 5))}
        if True:
            pep = np.array([pm.at[m, 'peptide'] for m in pan['MB116']])
            out['MB116_peptide'] = {name: dict(n=int(msk.sum()), dMRR=float(d['MB116'][msk].mean()) if msk.any() else None,
                                               up=int((d['MB116'][msk] > 0).sum()), down=int((d['MB116'][msk] < 0).sum()))
                                    for name, msk in (('peptide', pep), ('non_peptide', ~pep))}
        return out
    res = dict(identity=idn, identity_ok=bool(id_ok), base=BASE, w_mh=W_MH, w_sib=W_SIB,
               base_mrr={k: float(np.mean([rr(pm.at[m, f'r_{BASE}']) for m in v])) for k, v in pan.items()})
    par = os.path.join(OUT, 'parity_mf.json')
    res['parity_mf'] = json.load(open(par)) if os.path.exists(par) else None
    res['mf_meta'] = {p: json.load(open(os.path.join(MF, f'{p}_meta.json'))) for p in SRCS}
    for a in ARMS:
        res[a] = arm_stats(a)
    s = res[MAIN]
    g1 = s['D0.40'] > 0 and s['D0.52'] > 0 and s['Dsibw0.52'] > 0
    g1c = (s['dE180_MH'] - res[CTRL]['dE180_MH']) > 0
    meas = s['n_moved'] >= MIN_MOVED
    res['lines'] = dict(R0a_identity=bool(id_ok), G1=bool(g1), G1c_vs_Cpop=bool(g1c),
                        G1c_diff=float(s['dE180_MH'] - res[CTRL]['dE180_MH']), measurable=bool(meas))
    if not id_ok:
        verdict = 'invalid'
    elif not meas:
        verdict = 'closed (測定不能)'
    elif g1 and g1c:
        verdict = 'pass-stage1 (段 2 へ)'
    else:
        verdict = 'closed-at-stage1'
    res['verdict_stage1'] = verdict
    pm.reset_index().to_parquet(os.path.join(OUT, 'per_molecule.parquet'), index=False)
    tab = [dict(arm=a, dPO=res[a]['dPO'], dPO_sibw=res[a]['dPO_sibw'], dPI=res[a]['dPI_MB116'], D040=res[a]['D0.40'],
                D052=res[a]['D0.52'], D052_lo=res[a]['D0.52_ci'][0], D052_hi=res[a]['D0.52_ci'][1], Dsibw052=res[a]['Dsibw0.52'],
                dMH=res[a]['dE180_MH'], dMH_sib=res[a]['dE180_MH_sib'], dMH_nosib=res[a]['dE180_MH_nosib'],
                mh_up=res[a]['E180_MH']['up'], mh_down=res[a]['E180_MH']['down'], mb_up=res[a]['MB116']['up'],
                mb_down=res[a]['MB116']['down'], moved=res[a]['n_moved']) for a in ARMS]
    pd.DataFrame(tab).to_csv(os.path.join(OUT, 'table.csv'), index=False)
    json.dump(res, open(os.path.join(OUT, 'g0.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(pd.DataFrame(tab).round(5).to_string())
    print(json.dumps({k: res[k] for k in ('identity_ok', 'base_mrr', 'lines', 'verdict_stage1')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
