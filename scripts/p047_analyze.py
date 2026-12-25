"""PROP-047 S3: MB116 の攻めの本線 A+p4+q1q2 で正解が 2 位以下になる分子の分類 (記述統計、判定なし)。

入力 (読むだけ): data/processed/p047/replay/{stages,gl_ice,replay_meta}.parquet/json (p047_replay.py)・
  data/processed/p047/e1/e1_cands.parquet (p047_e1feat.py)・data/processed/p033/panels/mb116/{truth,test}.parquet・
  experiments/evidence/p033-parts-bud/ranks_mb116.parquet (A+p4 の公式採点の順位 = 照合用)
一致判定・重複除去は casmi.metric.metric_key だけ (rdkit 2026.3.3)。
出力: experiments/evidence/p047/{per_molecule.csv, pairs.csv, summary.json, cues.csv}
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p047_analyze.py
"""
import json, os, sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import metric_key, rdkit_version_ok, strip_stereo_smiles  # noqa: E402
from rdkit import Chem, DataStructs  # noqa: E402
from rdkit.Chem import AllChem, rdFMCS  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402

RP = os.path.join(ROOT, 'data/processed/p047/replay')
E1 = os.path.join(ROOT, os.environ.get('P47_E1', 'data/processed/p047/e1_gpu'))   # engine 1 の特徴 (GPU 版 = routes と同じ bf16)
PAN = os.path.join(ROOT, 'data/processed/p033/panels/mb116')
RANKS = os.path.join(ROOT, 'experiments/evidence/p033-parts-bud/ranks_mb116.parquet')
OUT = os.path.join(ROOT, 'experiments/evidence/p047')
STAGES = ['e1', 'e2', 'v4', 'fused', 'final']
SUGAR = Chem.MolFromSmarts('[C;R1]1[C;R1][C;R1][C;R1]([O;!R])[C;R1][O;R1]1')   # ピラノース (環 O + 環外 O)
AMIDE = Chem.MolFromSmarts('[NX3][CX3](=O)[#6]')
SUGAR5 = Chem.MolFromSmarts('[C;R1]1[C;R1][C;R1]([O;!R])[C;R1][O;R1]1')         # フラノース


def _mk(s):
    return s, metric_key(s)


def mkmap(smis, workers):
    # metric_key は大きいペプチドで遅い → data/processed/p047/mk_cache.pkl に貯めて再実行を速くする (値は metric_key そのもの)
    import pickle
    cp = os.path.join(ROOT, 'data/processed/p047/mk_cache.pkl')
    km = pickle.load(open(cp, 'rb')) if os.path.exists(cp) else {}
    need = sorted(set(smis) - set(km))
    if need:
        with Pool(workers) as P:
            km.update(dict(P.map(_mk, need, chunksize=16)))
        pickle.dump(km, open(cp, 'wb'))
    return km


def ranked_keys(smis, km):
    out, seen = [], set()
    for s in smis:
        k = km.get(s)
        if k is None or k in seen:
            continue
        seen.add(k); out.append((k, s))
    return out


def rank_of(lst, tk):
    for i, (k, _) in enumerate(lst, 1):
        if k == tk:
            return i
    return None


def mol0(s):
    s2 = strip_stereo_smiles(s)
    return Chem.MolFromSmiles(s2) if s2 else None


def sugar_rings(m):
    hits = {frozenset(x) for x in m.GetSubstructMatches(SUGAR)} | {frozenset(x) for x in m.GetSubstructMatches(SUGAR5)}
    ri = m.GetRingInfo()
    rings = [frozenset(r) for r in ri.AtomRings() if len(r) in (5, 6)]
    out = []
    for r in rings:
        if not any(r >= h or len(r & h) >= len(r) - 1 for h in hits):
            continue
        # 環外の O が 2 個以上 (糖らしさ)
        n_o = sum(1 for a in r for nb in m.GetAtomWithIdx(a).GetNeighbors()
                  if nb.GetSymbol() == 'O' and nb.GetIdx() not in r)
        if n_o >= 2:
            out.append(r)
    return out


def aglycone_key(m):
    """糖の環の原子と、その環に付いた末端の O (OH) を消した残りの最大断片の key (糖の無い分子は None)"""
    rs = sugar_rings(m)
    if not rs:
        return None, 0
    drop = set()
    for r in rs:
        drop |= set(r)
        for a in r:
            for nb in m.GetAtomWithIdx(a).GetNeighbors():
                if nb.GetIdx() not in r and nb.GetSymbol() == 'O' and nb.GetDegree() == 1:
                    drop.add(nb.GetIdx())
                if nb.GetIdx() not in r and nb.GetSymbol() == 'C' and nb.GetDegree() == 2:   # CH2OH
                    o = [x for x in nb.GetNeighbors() if x.GetSymbol() == 'O' and x.GetDegree() == 1]
                    if o:
                        drop.add(nb.GetIdx()); drop.add(o[0].GetIdx())
    em = Chem.RWMol(m)
    for i in sorted(drop, reverse=True):
        em.RemoveAtom(i)
    frags = Chem.GetMolFrags(em.GetMol(), asMols=True, sanitizeFrags=False)
    if not frags:
        return None, len(rs)
    big = max(frags, key=lambda x: x.GetNumHeavyAtoms())
    try:
        Chem.SanitizeMol(big)
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(big))) + '|' + CalcMolFormula(big), len(rs)
    except Exception:
        return Chem.MolToSmiles(big), len(rs)


def relation(ts, ws):
    """正解と誤答の構造の関係 (機械的な規則)"""
    mt, mw = mol0(ts), mol0(ws)
    if mt is None or mw is None:
        return dict(rel='parse_fail')
    ft, fw = CalcMolFormula(mt), CalcMolFormula(mw)
    fpt = AllChem.GetMorganFingerprintAsBitVect(mt, 2, 2048); fpw = AllChem.GetMorganFingerprintAsBitVect(mw, 2, 2048)
    tc = DataStructs.TanimotoSimilarity(fpt, fpw)
    sct = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mt)); scw = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mw))
    gt = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mt)))
    gw = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mw)))
    r = rdFMCS.FindMCS([mt, mw], timeout=10, ringMatchesRingOnly=True, completeRingsOnly=True)
    mcs = r.numAtoms / max(mt.GetNumHeavyAtoms(), mw.GetNumHeavyAtoms())
    agt, nst = aglycone_key(mt); agw, nsw = aglycone_key(mw)
    if ft != fw:
        rel = 'formula_diff'
    elif nst and nsw and agt == agw:
        rel = 'glyco_same_aglycone'           # 糖の種類・付く位置の違い (アグリコンの骨格と式が同じ)
    elif bool(nst) != bool(nsw):
        rel = 'glyco_vs_nonglyco'
    elif sct == scw:
        rel = 'same_scaffold'                 # Murcko 骨格が同じ: 置換基の位置・付け替え
    elif gt == gw:
        rel = 'same_generic_scaffold'         # 骨格の形は同じで、環の原子 (ヘテロ原子・二重結合) が違う
    elif mcs >= 0.7:
        rel = 'close_mcs'                     # 骨格は違うが大部分が共通 (環の開閉・環の付け替え)
    else:
        rel = 'scaffold_diff'
    pt, pw = is_peptide(mt), is_peptide(mw)
    # 型 (PROP-047 §6 で使う。rel は細かい機械の分類で、型はそれを 4 つにまとめたもの)
    if ft != fw:
        typ = 'D_formula_diff'                # 式が違う (±10 ppm の窓の別の式)
    elif pt and pw:
        typ = 'A1_peptide_permutation' if tc >= 0.95 else 'A2_peptide_residue'   # 残基の並び替え (ECFP4 同一) / 残基・メチル位置の違い
    elif sct == scw or mcs >= 0.8:
        typ = 'B_positional'                  # 同じ骨格での置換基の位置・付け替え・鎖の分岐
    else:
        typ = 'C_scaffold'                    # 同式で骨格が違う
    return dict(rel=rel, type=typ, formula_t=ft, formula_w=fw, tc=round(tc, 3), mcs=round(mcs, 3), scaf_same=sct == scw,
                gscaf_same=gt == gw, n_sugar_t=nst, n_sugar_w=nsw, heavy_t=mt.GetNumHeavyAtoms(), pep_t=pt, pep_w=pw)


def is_peptide(m):
    return len(m.GetSubstructMatches(AMIDE)) >= 3


def main():
    assert rdkit_version_ok()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    os.makedirs(OUT, exist_ok=True)
    st = pd.read_parquet(os.path.join(RP, 'stages.parquet'))
    gi = pd.read_parquet(os.path.join(RP, 'gl_ice.parquet'))
    rmeta = json.load(open(os.path.join(RP, 'replay_meta.json')))
    assert rmeta['identity_final_vs_p042'] == 116
    truth = pd.read_parquet(os.path.join(PAN, 'truth.parquet'))
    te = pd.read_parquet(os.path.join(PAN, 'test.parquet'), columns=['molecule_id', 'adduct', 'instrument_type'])
    e1 = pd.read_parquet(os.path.join(E1, 'e1_cands.parquet'))
    e1meta = json.load(open(os.path.join(E1, 'e1_meta.json')))
    ranks = pd.read_parquet(RANKS).set_index('molecule_id')
    psrc = pd.read_parquet(os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-v2-pool/pool_meta.parquet'),
                           columns=['pid', 'src', 'train_sid'])
    assert (psrc.pid.values == np.arange(len(psrc))).all()
    PSRC = psrc.src.values
    km = mkmap(list(st.smiles) + list(gi.smiles) + list(truth.smiles) + list(e1.smiles), workers)
    tk = {m: km[s] for m, s in zip(truth.molecule_id, truth.smiles)}
    assert all(tk.values())
    st['mkey'] = st.smiles.map(km); gi['mkey'] = gi.smiles.map(km); e1['mkey'] = e1.smiles.map(km)
    add = te.groupby('molecule_id').adduct.agg(lambda x: '|'.join(sorted(set(x))))
    inst = te.groupby('molecule_id').instrument_type.agg(lambda x: Counter(x).most_common(1)[0][0])
    lists = {(m, s): ranked_keys(g.sort_values('rank').smiles.tolist(), km) for (m, s), g in st.groupby(['molecule_id', 'stage'])}
    glk = {}
    for r in gi.itertuples():
        if r.mkey is not None:
            glk[(r.molecule_id, r.mkey)] = (r.gl, r.ice)
    # engine 1 の特徴 (CPU で再計算): 分子ごとに key → 行 (最初の行 = ranker の点の最上位)
    assert all(f in e1.columns for f in FEATS), [f for f in FEATS if f not in e1.columns]
    e1 = e1[e1.mkey.notna()]
    e1first = e1.sort_values(['molecule_id', 'score'], ascending=[True, False]).drop_duplicates(['molecule_id', 'mkey'])
    e1d = {(r.molecule_id, r.mkey): r for r in e1first.itertuples()}
    rows, pairs = [], []
    for m in sorted(tk):
        t = tk[m]
        row = dict(molecule_id=m, adducts=add[m], instrument=inst[m])
        for s in STAGES + ['pc']:
            L = lists.get((m, s), [])
            row[f'r_{s}'] = rank_of(L, t)
            row[f'n_{s}'] = len(L)
        fin = lists[(m, 'final')]
        assert (row['r_final'] or 26) == (ranks.at[m, 'A+p4'] if ranks.at[m, 'A+p4'] > 0 else 26), (m, row['r_final'], ranks.at[m, 'A+p4'])
        row['has_gl'] = any(pd.notna(glk.get((m, k), (None, None))[0]) for k, _ in fin)
        row['has_mh'] = '[M+H]+' in add[m]
        row['lib_max'] = float(e1[e1.molecule_id == m].lib_max.iloc[0]) if (e1.molecule_id == m).any() else np.nan
        # 1 位 (正解が 1 位なら 2 位) を相手にする
        comp_i = 0 if row['r_final'] != 1 else 1
        if len(fin) <= comp_i:
            rows.append(row); continue
        wk, ws = fin[comp_i]
        tsmi = next((s for k, s in fin if k == t), truth.set_index('molecule_id').smiles[m])
        row['comp_key'] = wk; row['comp_smiles'] = ws
        # 相手の出どころ: どの段の list にあり、何位か
        for s in ['e1', 'e2', 'pc']:
            row[f'comp_r_{s}'] = rank_of(lists.get((m, s), []), wk)
        row.update({k: v for k, v in relation(tsmi, ws).items()})
        gt, it = glk.get((m, t), (None, None)); gw, iw = glk.get((m, wk), (None, None))
        row.update(gl_t=gt, gl_w=gw, ice_t=it, ice_w=iw)
        for side, k in (('t', t), ('w', wk)):
            r = e1d.get((m, k))
            row[f'e1score_{side}'] = r.score if r is not None else None
            row[f'e1rankpre_{side}'] = r.rank_pre if r is not None else None
            row[f'pop_{side}'] = r.pop if r is not None else None
            # v2 pool の src: 1 = train のみ・2 = COCONUT のみ・3 = 両方 (engines §1 の読み)。生成候補は -1
            row[f'src_{side}'] = (int(PSRC[r.pid]) if r.pid >= 0 else -1) if r is not None else None
            for f in FEATS:
                row[f'{ALIAS[f]}_{side}'] = getattr(r, f, None) if r is not None else None
        rows.append(row)
    df = pd.DataFrame(rows)
    df['bin'] = df.r_final.map(rbin)
    df.to_csv(os.path.join(OUT, 'per_molecule.csv'), index=False)
    S = summarize(df)
    S['sweep'] = sweep_eval(tk, workers)
    S['e1_identity'] = dict(exact_top25=e1meta.get('identity_base25'), n=e1meta.get('n_mol'))
    S['replay'] = rmeta
    json.dump(S, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=float)
    print(json.dumps(S, indent=1, default=float, ensure_ascii=False)[:20000])


def rbin(r):
    if r is None or r != r:
        return '>25'
    r = int(r)
    return '1' if r == 1 else '2' if r == 2 else '3-5' if r <= 5 else '6-25'


def _v(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


# 手がかり: (列の接尾辞, 大きいほど良いか)。e2 は順位 (小さいほど良い、list に無ければ 41)
CUES = [('gl', True), ('ice', True), ('e1score', True), ('fz', True), ('fz_single', True), ('fz_merged', True),
        ('fzA_z', True), ('fzB_z', True), ('fzD_z', True), ('pop', True), ('libc', True), ('ap', True),
        ('fr_int', True), ('sf_int', True), ('e2rank', False)]
FEATS = ['f_fz', 'f_fz_single', 'f_fz_merged', 'f_model_views__fzA_z', 'f_model_views__fzB_z', 'f_model_views__fzD_z',
         'f_lib_max', 'f_ap', 'f_fr_int', 'f_sf_int']
ALIAS = {'f_fz': 'fz', 'f_fz_single': 'fz_single', 'f_fz_merged': 'fz_merged', 'f_model_views__fzA_z': 'fzA_z',
         'f_model_views__fzB_z': 'fzB_z', 'f_model_views__fzD_z': 'fzD_z', 'f_lib_max': 'libc', 'f_ap': 'ap',
         'f_fr_int': 'fr_int', 'f_sf_int': 'sf_int', 'e1score': 'e1score', 'pop': 'pop'}


def summarize(df):
    S = {}
    S['n_mol'] = len(df)
    S['final_bins'] = df.bin.value_counts().to_dict()
    S['mrr_final'] = float(np.mean([1.0 / r if r == r and r else 0.0 for r in df.r_final]))
    lost = df[df.r_final != 1]
    S['n_lost'] = len(lost)
    S['loss_mrr_sum'] = float(sum(1 - 1.0 / r for r in lost.r_final)) / len(df)
    S['loss_by_bin'] = {b: dict(n=int((lost.bin == b).sum()), loss=float(sum(1 - 1.0 / r for r in lost[lost.bin == b].r_final)) / len(df))
                        for b in ['2', '3-5', '6-25']}
    # 段ごとの 1 位 (116 と 37)
    S['rank1_by_stage'] = {s: dict(all=int((df[f'r_{s}'] == 1).sum()), lost=int((lost[f'r_{s}'] == 1).sum()),
                                   in_list_lost=int(lost[f'r_{s}'].notna().sum()))
                           for s in STAGES}
    # 1 位の推移の型 (e1 → v4 → fused → final)
    pat = df.apply(lambda r: ''.join('1' if r[f'r_{s}'] == 1 else '.' for s in ['e1', 'v4', 'fused', 'final']), axis=1)
    S['pattern_e1_v4_fused_final'] = pat.value_counts().to_dict()
    S['pattern_lost'] = pat[df.r_final != 1].value_counts().to_dict()
    S['e2_rank1_lost'] = int((lost.r_e2 == 1).sum())
    # 1 位を壊した段 (前の段で 1 位 → 次の段で 1 位でない、最初のもの)
    br = Counter()
    for r in lost.itertuples():
        seq = [getattr(r, f'r_{s}') for s in ['e1', 'v4', 'fused', 'final']]
        name = 'never_rank1'
        for a, b, nm in zip(seq[:-1], seq[1:], ['merge_promote(v4)', 'rrf_fuse(fused)', 'glacier(final)']):
            if a == 1 and b != 1:
                name = nm; break
        br[name] += 1
    S['broken_at'] = dict(br)
    # 相手 (1 位の誤答) の出どころ
    src = Counter()
    for r in lost.itertuples():
        ine1 = r.comp_r_e1 == r.comp_r_e1 and r.comp_r_e1 is not None
        ine2 = r.comp_r_e2 == r.comp_r_e2 and r.comp_r_e2 is not None
        inpc = r.comp_r_pc == r.comp_r_pc and r.comp_r_pc is not None
        src['e1+e2' if ine1 and ine2 else 'e1_only' if ine1 else 'e2_only' if ine2 else 'pubchem' if inpc else 'other'] += 1
    S['comp_source_lost'] = dict(src)
    ctrl = df[df.r_final == 1]
    S['type_lost'] = lost.type.value_counts().to_dict()
    S['type_by_bin'] = {b: lost[lost.bin == b].type.value_counts().to_dict() for b in ['2', '3-5', '6-25']}
    S['type_loss'] = {t: float(sum(1 - 1.0 / r for r in g.r_final)) / len(df) for t, g in lost.groupby('type')}
    S['type_control_vs_rank2'] = ctrl.type.value_counts().to_dict()
    S['peptide_truth'] = dict(all=int(df.pep_t.sum()), lost=int(lost.pep_t.sum()), control=int(ctrl.pep_t.sum()))
    # スペクトルで区別しにくい: 1 位の誤答の train の spectrum が query とほぼ一致 (engine 1 の候補ごとの lib_max ≥ 0.9)
    S['comp_lib_ge09'] = dict(lost=int((pd.to_numeric(lost.libc_w, errors='coerce') >= 0.9).sum()),
                              control=int((pd.to_numeric(ctrl.libc_w, errors='coerce') >= 0.9).sum()))
    S['comp_src_lost'] = lost.src_w.value_counts(dropna=False).to_dict()
    S['comp_src_control'] = ctrl.src_w.value_counts(dropna=False).to_dict()
    S['truth_src'] = df.src_t.value_counts(dropna=False).to_dict()
    S['type_x_broken'] = {}
    for r in lost.itertuples():
        seq = [getattr(r, f'r_{s}') for s in ['e1', 'v4', 'fused', 'final']]
        nm = 'never_rank1'
        for a, b, n2 in zip(seq[:-1], seq[1:], ['merge_promote', 'rrf_fuse', 'glacier']):
            if a == 1 and b != 1:
                nm = n2; break
        S['type_x_broken'].setdefault(r.type, Counter())[nm] += 1
    S['type_x_broken'] = {k: dict(v) for k, v in S['type_x_broken'].items()}
    gl_both = lost[pd.to_numeric(lost.gl_t, errors='coerce').notna() & pd.to_numeric(lost.gl_w, errors='coerce').notna()]
    S['gl_by_type_lost'] = {t: dict(n=int((lost.type == t).sum()), both=int((gl_both.type == t).sum()),
                                    truth_better=int(((gl_both.type == t) & (gl_both.gl_t > gl_both.gl_w)).sum()),
                                    has_mh=int(lost[lost.type == t].has_mh.sum()))
                            for t in sorted(lost.type.unique())}
    S['relation_lost'] = lost.rel.value_counts().to_dict()
    S['relation_by_bin'] = {b: lost[lost.bin == b].rel.value_counts().to_dict() for b in ['2', '3-5', '6-25']}
    S['relation_control'] = df[df.r_final == 1].rel.value_counts().to_dict()
    S['same_formula_lost'] = int((lost.formula_t == lost.formula_w).sum())
    S['tc_lost_median'] = float(lost.tc.median()); S['tc_control_median'] = float(df[df.r_final == 1].tc.median())
    S['has_gl'] = dict(lost=int(lost.has_gl.sum()), control=int(ctrl.has_gl.sum()))
    S['has_mh'] = dict(lost=int(lost.has_mh.sum()), control=int(ctrl.has_mh.sum()))
    S['np_examples_peptide'] = np_examples_peptide()
    # 手がかりの対比: 37 (正解 > 1 位の誤答) と 79 (正解 > 2 位)
    cue = {}
    for c, hi in CUES:
        out = {}
        for grp, g in (('lost', lost), ('control', df[df.r_final == 1])):
            if c == 'e2rank':
                t = g.r_e2.fillna(41); w = g.comp_r_e2.fillna(41)
            else:
                t = g[f'{c}_t'] if f'{c}_t' in g else g[f'{ALIAS.get(c, c)}_t']
                w = g[f'{c}_w'] if f'{c}_w' in g else g[f'{ALIAS.get(c, c)}_w']
            t = pd.to_numeric(t, errors='coerce'); w = pd.to_numeric(w, errors='coerce')
            ok = t.notna() & w.notna()
            better = (t[ok] > w[ok]) if hi else (t[ok] < w[ok])
            tie = (t[ok] == w[ok])
            out[grp] = dict(n_both=int(ok.sum()), truth_better=int(better.sum()), tie=int(tie.sum()),
                            missing_t=int(t.isna().sum()), missing_w=int(w.isna().sum()),
                            median_diff=_v((t[ok] - w[ok]).median()) if ok.any() else None)
        out['net_fix_minus_break'] = out['lost']['truth_better'] - (out['control']['n_both'] - out['control']['truth_better'] - out['control']['tie'])
        cue[c] = out
    S['cues'] = cue
    pd.DataFrame([dict(cue=c, **{f'{g}_{k}': v for g in ('lost', 'control') for k, v in d[g].items()}, net=d['net_fix_minus_break'])
                  for c, d in cue.items()]).to_csv(os.path.join(OUT, 'cues.csv'), index=False)
    return S


def np_examples_peptide():
    """test に最も近い np-examples (= J-np の元) の構造で、ペプチド (アミド ≥ 3) の割合 (train の構造の数え上げだけ)"""
    m = pd.read_parquet(os.path.join(ROOT, 'data/processed/train_meta.parquet'), columns=['ingest_lib', 'normalized_smiles', 'inchikey14'])
    m = m[m.ingest_lib.str.contains('np-examples', na=False)].drop_duplicates('inchikey14')
    n = 0
    for s in m.normalized_smiles:
        mol = Chem.MolFromSmiles(s)
        n += int(mol is not None and is_peptide(mol))
    return dict(n_struct=len(m), n_peptide=n, frac=n / max(len(m), 1))


def sweep_eval(tk, workers):
    from casmi.metric import paired_delta_ci
    sw = pd.read_parquet(os.path.join(ROOT, 'data/processed/p047/sweep/sweep.parquet'))
    km = mkmap([x for s in sw.smiles for x in s.split(';') if x], workers)
    R = {}
    for v, g in sw.groupby('variant'):
        rr = {}
        for m, s in zip(g.molecule_id, g.smiles):
            L = ranked_keys([x for x in s.split(';') if x], km)
            r = rank_of(L, tk[m]); rr[m] = 1.0 / r if r else 0.0
        R[v] = rr
    mids = sorted(tk)
    base = np.array([R['gl1'][m] for m in mids])
    out = {}
    for v, rr in R.items():
        a = np.array([rr[m] for m in mids])
        d, (lo, hi) = paired_delta_ci(base, a)
        out[v] = dict(mrr=float(a.mean()), n_rank1=int((a == 1).sum()), delta=d, ci=[lo, hi],
                      up=int((a > base).sum()), down=int((a < base).sum()),
                      fixed_rank1=int(((a == 1) & (base < 1)).sum()), broke_rank1=int(((a < 1) & (base == 1)).sum()))
    pd.DataFrame([dict(variant=k, **{kk: vv for kk, vv in v.items() if kk != 'ci'}, ci_lo=v['ci'][0], ci_hi=v['ci'][1])
                  for k, v in out.items()]).to_csv(os.path.join(OUT, 'sweep.csv'), index=False)
    return out


if __name__ == '__main__':
    main()
