"""PROP-097 起案時の数え上げ (記述、判定なし)。.venv (rdkit 2026.3.3、casmi.metric の key)。

本線 p086 の再生 (data/processed/p086/replay_p084/<panel>/p086_variants.parquet の腕 P+ = 本線) で、
N1 分子 (実の [M+H]+ が無く [M+NH4]+ か [M-H2O+H]+ がある) ごとに:
  - 正解が枠 (pc_c15) / 最終 (post) の 25 本にあるか・順位
  - 正解と同じ分子式の候補が枠・最終の中にいくつあるか (GL が並べ替えられるのは同じ式の群の中だけ)
  - ICE の有限の点があるか ([M+Na]+ を持つか)
を数え、proxy GL が動かしうる分子の数 (= 手元で測れる量) を出す。MB116 は N1 0 (n1_counts.json) なので数えない。
設計レビュー B1 (2026-10-22): E180 兄弟なしの層 (§3.5 の拒否の層)、test 型 panel (J-np・J-alt・J-e180 の抽出、np-examples の全行) の
N1・N1-ice、GL の候補の数も同じ script で出す。
出力: experiments/evidence/p097-prep/counts.json (分子ごとの表は data/processed/p097/prep/ に、commit しない)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p097_prep.py
"""
import json, os, sys
from collections import Counter

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import metric_key, rdkit_version_ok  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402

RDLogger.DisableLog('rdApp.*')
PANELS = ('e180_400', 'e180_rest1172')
H, NH4, WL, NA = '[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M+Na]+'
EV = os.path.join(ROOT, 'experiments/evidence/p097-prep')
OUTP = os.path.join(MAIN, 'processed/p097/prep')


def form(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return CalcMolFormula(m) if m is not None else None


def rank_and_group(lst, tkey, tform):
    """正解の順位 (key の重複除去後、無ければ None) と、正解と同じ式の候補の数 (正解を含む、key の重複除去後)"""
    seen, r, ngrp = set(), None, 0
    for s in lst:
        f = form(s)
        k = metric_key(s) if f == tform else ('~' + s)
        if k is None or k in seen:
            continue
        seen.add(k)
        if f == tform:
            ngrp += 1
        if k == tkey and r is None:
            r = len(seen)
    return r, ngrp


def gl_cands(R):
    """[B1] GL の候補の数 (cell 19 の items と同じ集合 = 再生の ICE の dict の鍵、p042 ∪ p084 の追加) の N1 分子ごとの分布"""
    import numpy as np
    n = []
    for panel, g in R.groupby('panel'):
        base = json.load(open(os.path.join(MAIN, 'processed/p042/local', panel + '_ref', 'kroot/kaggle/working/ice_work/ice_out.json')))
        fa = os.path.join(MAIN, 'processed/p084/g0', panel, 'ice_add/ice_out.json')
        add = json.load(open(fa)) if os.path.exists(fa) else {}
        n += [len(set(base.get(m) or {}) | set(add.get(m) or {})) for m in g.molecule_id]
    assert len(n) == len(R) and min(n) > 0
    return dict(n=len(n), median=float(np.median(n)), mean=round(float(np.mean(n)), 1), p10=float(np.percentile(n, 10)),
                p90=float(np.percentile(n, 90)), total=int(sum(n)))


def j_panel_counts():
    """[B1] test 型の panel の N1・N1-ice の数。J-* は split_v2 の panel の抽出 (panel_spectra)、np-examples は全行 (train)。
    N1-ice = N1 のうち [M+Na]+ を持つ分子 (ICE は [M+H]+・[M+Na]+ だけを受ける。hidden で ICE が予算切れの分子は数えない側)"""
    meta = pd.read_parquet(os.path.join(MAIN, 'processed/train_meta.parquet'), columns=['row', 'ingest_lib', 'adduct'])
    sp = os.path.join(MAIN, 'processed/splits/split_v2')
    ps = pd.read_parquet(os.path.join(sp, 'panel_spectra.parquet'))
    pan = pd.read_parquet(os.path.join(sp, 'panels.parquet'))
    rows = pd.read_parquet(os.path.join(sp, 'rows.parquet'), columns=['row', 'group_id'])

    def summ(df):
        a = df.groupby('molecule_id').adduct.agg(lambda x: set(map(str, x)))
        px = a.map(lambda s: NH4 in s or WL in s)
        n1 = px & a.map(lambda s: H not in s)
        na = a.map(lambda s: NA in s)
        mh = a.map(lambda s: H in s)
        return dict(n_mol=len(a), spec_per_mol=round(len(df) / len(a), 2), n1=int(n1.sum()),
                    n1_nh4=int((n1 & a.map(lambda s: NH4 in s)).sum()), n1_wl=int((n1 & a.map(lambda s: WL in s)).sum()),
                    n1_ice=int((n1 & na).sum()), sim_ice_source=int((px & na & mh).sum()),
                    n1_frac=round(float(n1.mean()), 4), n1_ice_frac=round(float((n1 & na).mean()), 4))
    out = {}
    for P in ('J-np', 'J-alt', 'J-e180'):
        ids = set(pan[pan.panel == P].molecule_id)
        x = ps[ps.molecule_id.isin(ids)].merge(meta, on='row')
        assert len(x) > 0, P
        out[P + '_extract'] = summ(x)
    npx = meta[meta.ingest_lib == 'enveda-np-examples'].merge(rows, on='row').rename(columns={'group_id': 'molecule_id'})
    assert npx.molecule_id.nunique() == 250, npx.molecule_id.nunique()
    out['np_examples_all_rows'] = summ(npx)
    return out


def main():
    assert rdkit_version_ok()
    os.makedirs(EV, exist_ok=True); os.makedirs(OUTP, exist_ok=True)
    T = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels/e180_all1572/truth.parquet'))
    T = {str(m): (k, s) for m, k, s in zip(T.molecule_id, T.key, T.smiles)}
    out, rows = {}, []
    for panel in PANELS:
        te = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels', panel, 'test.parquet'))
        ad = te.groupby(te.molecule_id.astype(str)).adduct.agg(lambda x: set(map(str, x)))
        V = pd.read_parquet(os.path.join(MAIN, 'processed/p086/replay_p084', panel, 'p086_variants.parquet'))
        V = V[V.arm == 'P+']
        L = {(v, str(m)): [x for x in s.split(';') if x and x != 'CCO'] for v, m, s in zip(V.variant, V.molecule_id, V.smiles.fillna(''))}
        ice = json.load(open(os.path.join(MAIN, 'processed/p042/local', panel + '_ref', 'kroot/kaggle/working/ice_work/ice_out.json')))
        assert len(ad) > 0 and len(L) > 0
        for m, a in ad.items():
            n1 = (H not in a) and (NH4 in a or WL in a)
            if not n1:
                continue
            tk, ts = T[m]
            tf = form(ts)
            rec = dict(panel=panel, molecule_id=m, nh4=NH4 in a, wl=WL in a, na=NA in a,
                       ice_finite=sum(v is not None for v in (ice.get(m) or {}).values()), ice_dict=bool(ice.get(m)))
            for v in ('pc_c15', 'post'):
                r, g = rank_and_group(L.get((v, m), []), tk, tf)
                rec[f'{v}_rank'], rec[f'{v}_grp'] = r, g
            rows.append(rec)
    R = pd.DataFrame(rows)
    # [B1] 兄弟の有無 (PROP-076 の漏斗の sib = §3.5 の拒否の層「E180 兄弟なし」と同じ定義)
    P76 = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p076-funnel/per_molecule.parquet'), columns=['molecule_id', 'sib'])
    P76['molecule_id'] = P76.molecule_id.astype(str)
    R = R.merge(P76, on='molecule_id', how='left')
    assert R.sib.notna().all(), int(R.sib.isna().sum())
    R.to_parquet(os.path.join(OUTP, 'n1_per_molecule.parquet'))
    groups = list(R.groupby('panel')) + [('e180_all', R), ('e180_sibless', R[R.sib == False])]  # noqa: E712
    for panel, g in groups:
        o = dict(n1=len(g), nh4=int(g.nh4.sum()), wl=int(g.wl.sum()), with_na=int(g.na.sum()), ice_finite=int((g.ice_finite > 0).sum()),
                 ice_dict_present=int(g.ice_dict.sum()))   # [m4] 全部 None でも dict があれば c15 の並べ替えが回る
        for v in ('pc_c15', 'post'):
            hit = g[f'{v}_rank'].notna()
            o[v] = dict(truth_in_25=int(hit.sum()), truth_top1=int((g[f'{v}_rank'] == 1).sum()),
                        truth_in_25_with_isomer=int((hit & (g[f'{v}_grp'] >= 2)).sum()),
                        rr_sum=round(float((1 / g.loc[hit, f'{v}_rank']).sum()), 3),
                        rr_sum_with_isomer=round(float((1 / g.loc[hit & (g[f'{v}_grp'] >= 2), f'{v}_rank']).sum()), 3),
                        top1_with_isomer=int(((g[f'{v}_rank'] == 1) & (g[f'{v}_grp'] >= 2)).sum()))
        out[panel] = o
    out['gl_cands_per_n1_mol'] = gl_cands(R)
    out['j_panels'] = j_panel_counts()
    json.dump(out, open(os.path.join(EV, 'counts.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
