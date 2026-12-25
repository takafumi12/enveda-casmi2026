"""PROP-113 段 0 (XS を作る前) の検査 (.venv = rdkit 2026.3.3、CPU)。PROP §2 段 0 の表。
--stage frag  : (iv) MM2 の fragment の m/z が実測か。MS2 の中の前駆体の peak (前駆体 m/z ± 0.02 Da) と前駆体 m/z・理論値 (正解の式 + adduct) の差 (ppm)
                の分布を MM2-A・E180 400 (timsTOF) で比べる。理論値なら差は 0 に張り付き、実測なら数 ppm 広がる
--stage pairs : (i) 学習の組: train の構造のうち同じ CalcMolFormula の train 構造を持つ数・群の大きさ・J (np-examples) の構造の重なり
--stage events: (ii) の前半: info-isodisc の事象 (e1・post) のうち正解と 1 位の異性体の CalcMolFormula が同じ (= c19 で届く) 割合
--stage qmem  : (vii) Q の fz で異性体の対を並べた acc: Q が学習で見た spectrum の panel (jnp_c1) と見ていない panel (MM2-A、MM2-B) で
                (e1 の窓の候補の fz、正解 vs 同じ CalcMolFormula の最上位の非正解 / 群の中の順位)
出力: experiments/evidence/p113-g0pre/<stage>.json (集計だけ)、分子ごとの表は data/processed/p113/ (git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p113_g0pre.py --stage frag
"""
import argparse, json, math, os, pickle, sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p085_score as S85  # noqa: E402
import p113_common as CM  # noqa: E402

OUT_EV = os.path.join(CM.EV, 'p113-g0pre')
WORKERS = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
ADD = {'[M+H]+': 1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158, '[M-H]-': -1.007276,
       '[M+H-H2O]+': 1.007276 - 18.010565, '[M-H2O+H]+': 1.007276 - 18.010565, '[M+Cl]-': 34.969402, '[M+FA-H]-': 44.998201, '[M+HCOO]-': 44.998201}


def _exact(s):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    m = Chem.MolFromSmiles(s)
    return ExactMolWt(m) if m is not None else None


def _formula(s):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return CalcMolFormula(m) if m is not None else None


def q(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return None
    return dict(n=int(len(x)), p05=round(float(np.percentile(x, 5)), 3), p25=round(float(np.percentile(x, 25)), 3), med=round(float(np.median(x)), 3),
                p75=round(float(np.percentile(x, 75)), 3), p95=round(float(np.percentile(x, 95)), 3), frac_abs_lt_0p1=round(float((np.abs(x) < 0.1).mean()), 3),
                frac_abs_lt_1=round(float((np.abs(x) < 1).mean()), 3), sd=round(float(x.std()), 3))


def stage_frag():
    out = {}
    for nm, d, tr in (('mm2a', os.path.join(CM.PR, 'p110/panels/mm2a'), CM.TRUTH_MM2A),
                      ('e180_400', os.path.join(CM.PR, 'p033/panels/e180_400'), os.path.join(CM.PR, 'p033/panels/e180_all1572/truth.parquet'))):
        te = pd.read_parquet(os.path.join(d, 'test.parquet'))
        t = pd.read_parquet(tr)
        smi = dict(zip(t.molecule_id.astype(str), t.smiles))
        ex = S85.pmap(_exact, sorted(set(smi[str(m)] for m in te.molecule_id.astype(str) if str(m) in smi)), 256)
        pp_prec, pp_ms2, pp_ms2_th, dec4, n_pk, adducts = [], [], [], [], [], Counter()
        for r in te.itertuples():
            m = str(r.molecule_id)
            if m not in smi or ex.get(smi[m]) is None:
                continue
            adducts[r.adduct] += 1
            mz = np.asarray(r.ms2_mzs, float); prec = float(r.precursor_mz)
            th = ex[smi[m]] + ADD[r.adduct] if r.adduct in ADD else None
            if th is not None:
                pp_prec.append((prec - th) / th * 1e6)
            if len(mz):
                n_pk.append(len(mz))
                dec4.append(float(np.mean(np.abs(mz * 1e4 - np.round(mz * 1e4)) < 1e-6)))
                j = int(np.argmin(np.abs(mz - prec)))
                if abs(mz[j] - prec) < 0.02:
                    pp_ms2.append((mz[j] - prec) / prec * 1e6)
                    if th is not None:
                        pp_ms2_th.append((mz[j] - th) / th * 1e6)
        out[nm] = dict(n_spec=len(te), adducts=dict(adducts.most_common(6)), ppm_prec_vs_theory=q(pp_prec), ppm_ms2prec_vs_prec=q(pp_ms2),
                       ppm_ms2prec_vs_theory=q(pp_ms2_th), frac_spec_with_prec_peak=round(len(pp_ms2) / max(1, len(n_pk)), 3),
                       frac_mz_4dec_exact=q(dec4), npeaks=q(n_pk))
        print(nm, json.dumps(out[nm], ensure_ascii=False), flush=True)
    a = out['mm2a']['ppm_ms2prec_vs_theory']
    out['verdict'] = dict(rule='MS2 の前駆体の peak と理論値の差の |ppm| < 0.1 の割合が 0.9 以上 → fragment は理論値 (MM2-A を主から外す、R8)',
                          frac_abs_lt_0p1=a['frac_abs_lt_0p1'] if a else None,
                          theoretical=bool(a and a['frac_abs_lt_0p1'] >= 0.9))
    return out


def train_structs():
    tr = os.path.join(CM.MAIN, 'raw/train.parquet')
    if not os.path.exists(tr):
        tr = os.path.join(CM.MAIN, 'raw', [f for f in os.listdir(os.path.join(CM.MAIN, 'raw')) if f.startswith('train') and f.endswith('.parquet')][0])
    import pyarrow.parquet as pq
    cols = pq.ParquetFile(tr).schema.names
    sc = [c for c in ('normalized_smiles', 'smiles', 'SMILES') if c in cols][0]
    lc = [c for c in ('ingest_lib', 'library', 'source') if c in cols]
    df = pd.read_parquet(tr, columns=[sc] + lc)
    return df, sc, (lc[0] if lc else None), tr


def stage_pairs():
    df, sc, lc, tr = train_structs()
    g = df.groupby(sc)
    S = pd.DataFrame(dict(n_spec=g.size()))
    if lc:
        S['libs'] = g[lc].agg(lambda x: '|'.join(sorted(set(map(str, x)))))
    smis = list(S.index)
    K = S85.pmap(S85._mk, smis, 256)
    F = S85.pmap(_formula, smis, 256)
    S['key'] = [K[s] for s in smis]; S['formula'] = [F[s] for s in smis]
    S = S[S.key.notna() & S.formula.notna()]
    # 構造 = key。同じ key の文字列は 1 つに (spectrum の数は足す)
    U = S.reset_index().groupby('key').agg(formula=('formula', 'first'), n_spec=('n_spec', 'sum'), libs=('libs', lambda x: '|'.join(sorted(set('|'.join(x).split('|'))))) if lc else ('n_spec', 'size'))
    fsz = U.groupby('formula').size()
    U['grp'] = U.formula.map(fsz)
    jk = set(U[U.libs.str.contains('enveda-np-examples', regex=False)].index) if lc else set()
    UJ = U[~U.index.isin(jk)]
    fszJ = UJ.groupby('formula').size()
    out = dict(train=tr, n_struct=int(len(U)), n_formula=int(len(fsz)), libs_col=lc,
               struct_with_iso=int((U.grp >= 2).sum()), frac_with_iso=round(float((U.grp >= 2).mean()), 3),
               grp_size_q=dict(zip(['p50', 'p75', 'p90', 'p99', 'max'], [float(x) for x in np.percentile(U.grp[U.grp >= 2], [50, 75, 90, 99, 100])])),
               struct_with_iso_minusJ=int((UJ.formula.map(fszJ) >= 2).sum()), n_J_struct=len(jk),
               J_with_iso_in_train=int((U.loc[list(jk)].grp >= 2).sum()) if jk else None,
               spectra_with_iso_minusJ=int(UJ[UJ.formula.map(fszJ) >= 2].n_spec.sum()),
               query_cap4=int(UJ[UJ.formula.map(fszJ) >= 2].n_spec.clip(upper=4).sum()))
    # 評価の panel の正解の構造が train にあるか (key)。XEnc の学習から抜く構造の確認 (論点 4)
    ov = {}
    for nm, f in (('mm2a', CM.TRUTH_MM2A), ('e180_all1572', os.path.join(CM.PR, 'p033/panels/e180_all1572/truth.parquet')),
                  ('mb116', os.path.join(CM.PR, 'p033/panels/mb116/truth.parquet'))):
        t = pd.read_parquet(f)
        ov[nm] = dict(n=int(t.key.nunique()), in_train=int(t.key.isin(U.index).sum()), in_train_minusJ=int(t.key.isin(UJ.index).sum()))
    out['panel_truth_in_train'] = ov
    U.to_parquet(os.path.join(CM.OUT, 'train_struct_formula.parquet'))
    return out


def stage_events():
    P = pd.read_parquet(os.path.join(CM.PR, 'info_isodisc/per_event.parquet'))
    t = pd.read_parquet(CM.TRUTH_MM2A)
    T = S85.truth_tables(); T.update({str(m): (k, s) for m, k, s in zip(t.molecule_id, t.key, t.smiles)})
    P['t_smi'] = P.molecule_id.map(lambda m: T[str(m)][1])
    F = S85.pmap(_formula, sorted(set(P.t_smi) | set(P.iso_smiles.dropna())), 256)
    P['same_formula'] = [F.get(a) is not None and F.get(a) == F.get(b) for a, b in zip(P.t_smi, P.iso_smiles)]
    out = {}
    for (c, s), x in P.groupby(['case', 'stage']):
        out[f'{c}:{s}'] = dict(n_event=int(len(x)), same_formula=int(x.same_formula.sum()), frac=round(float(x.same_formula.mean()), 3),
                               rr_lost_same=round(float((1 - 1 / x.r_truth.where(x.r_truth > 0)).fillna(1)[x.same_formula].sum()), 2),
                               rr_lost_all=round(float((1 - 1 / x.r_truth.where(x.r_truth > 0)).fillna(1).sum()), 2))
    P[['case', 'stage', 'molecule_id', 'same_formula']].to_parquet(os.path.join(CM.OUT, 'events_formula.parquet'), index=False)
    return out


def qmem_panel(path, truth):
    d = pickle.load(open(path, 'rb'))
    j = d['cols'].index('fz')
    T = {str(m): (k, s) for m, k, s in zip(truth.molecule_id, truth.key, truth.smiles)}
    lists = [(str(m), list(r['smiles'])) for m, r in d['mol'].items() if str(m) in T]
    Rk = S85.Ranker(lists, T)
    F = S85.pmap(_formula, sorted({s for _, l in lists for s in l} | {T[m][1] for m, _ in lists}), 256)
    top, grp_rank = [], []
    for m, l in lists:
        r = d['mol'][m]
        tk = T[m][0]; tf = F.get(T[m][1])
        fz = r['M'][:, j]; sc = np.asarray(r['score'], float)
        ti = [i for i, s in enumerate(l) if Rk.K.get(s) == tk]
        if not ti or tf is None:
            continue
        ti = ti[0]
        iso = [i for i, s in enumerate(l) if F.get(s) == tf and Rk.K.get(s) != tk and Rk.K.get(s) is not None]
        iso = list({Rk.K[l[i]]: i for i in sorted(iso, key=lambda i: -sc[i])[::-1]}.values())   # key ごとに score 最大の 1 本
        if not iso or not np.isfinite(fz[ti]):
            continue
        b = max(iso, key=lambda i: sc[i])     # ranker の score で最上位の異性体
        top.append(1.0 if fz[ti] > fz[b] else 0.5 if fz[ti] == fz[b] else 0.0)
        v = [fz[i] for i in iso if np.isfinite(fz[i])]
        if v:
            grp_rank.append(float(np.mean([1.0 if fz[ti] > x else 0.5 if fz[ti] == x else 0.0 for x in v])))
    return dict(n_top=len(top), acc_top=round(float(np.mean(top)), 3) if top else None,
                ci_top=S85_wilson(sum(top), len(top)), n_grp=len(grp_rank), acc_grp=round(float(np.mean(grp_rank)), 3) if grp_rank else None)


def S85_wilson(k, n):
    if n == 0:
        return None
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def stage_qmem():
    E1 = os.path.join(CM.PR, 'p111/e1/dprime')
    out = {}
    tr = {'mm2a': pd.read_parquet(CM.TRUTH_MM2A)}
    for p in ('mm2b_k0', 'mm2b_k1', 'jnp_c1', 'mm2a_tims300'):
        cand = [os.path.join(CM.PR, 'p110/panels', p, 'truth.parquet'), os.path.join(CM.PR, 'p111/panels', p, 'truth.parquet'),
                os.path.join(CM.PR, 'p093/diag/jnp_c1/comp/truth.parquet') if p == 'jnp_c1' else '']
        f = next((c for c in cand if c and os.path.exists(c)), None)
        if f:
            tr[p] = pd.read_parquet(f)
    for p, t in tr.items():
        fp = os.path.join(E1, p, 'kroot/kaggle/working/p111_feats.pkl')
        if not os.path.exists(fp):
            out[p] = 'feats 無し'; continue
        if 'key' not in t.columns:
            K = S85.pmap(S85._mk, list(t.smiles), 64); t = t.assign(key=[K[s] for s in t.smiles])
        out[p] = qmem_panel(fp, t)
        print(p, out[p], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    a = ap.parse_args()
    os.makedirs(OUT_EV, exist_ok=True); os.makedirs(CM.OUT, exist_ok=True)
    res = dict(frag=stage_frag, pairs=stage_pairs, events=stage_events, qmem=stage_qmem)[a.stage]()
    json.dump(res, open(os.path.join(OUT_EV, f'{a.stage}.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(f'[p113 g0pre] {a.stage} DONE', flush=True)


if __name__ == '__main__':
    main()
