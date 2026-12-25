"""PROP-085 gate 0 の採点と読み (.venv = 公式 rdkit 2026.3.3、casmi.metric の key)。規則 experiments/evidence/p085-prereg/rules.json。

stage keys   : PubChem の 25 本 (cell 11 の生の出力) の公式 key → 分子ごとの正解の位置 truth_idx・最上位の誤答の位置 top_wrong_idx
               → data/processed/p085/keys/<panel>.json (p085_replay --stage oracle が読む)
stage oracle : 段 0 の神託の再生の最終 list → 分子ごとの g1 = RR(O1) − RR(none)・g2 = RR(O2) − RR(none)・h_w = RR(Ow) − RR(none)
               → experiments/evidence/p085-g0/{oracle.json,oracle_per_molecule.parquet}
stage stage1 : 段 1 (engine 2 に注入) の list → q̂1・q̂2 (層別)・損の数・相方の順位相関・予測 D(f)・止め線の判定
               → experiments/evidence/p085-g0/{stage1.json,stage1_per_molecule.parquet}
stage stage2 : 段 2 の再生 → 層ごとの ΔMRR (paired CI)・触った/救う/壊す・D(f)・拒否・(c)・内訳・線の費用・予測の登録し直しの値
               → experiments/evidence/p085-g0/{g0.json,per_molecule.parquet}
順位: 最終 list・engine 2 の list の文字列のうち、正解と重原子の組成が同じもの (= 公式 key が一致しうるもの) と list の中で組成が重なるもの
  (= 重複除去に関わりうるもの) だけ公式 key を付け、他は別物として数える (PROP-076 の採点と同じ絞り)。none の最終の順位は p076 の r_post と全分子一致を assert。
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p085_score.py --stage keys
"""
import argparse, hashlib, json, math, os, pickle, sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)

OUT = os.path.join(ROOT, 'data/processed/p085')
EV = os.path.join(ROOT, 'experiments/evidence/p085-g0')
RULES = os.path.join(ROOT, 'experiments/evidence/p085-prereg/rules.json')
PANELS = ('e180_400', 'e180_rest1172', 'mb116')
PCW = {'mb116': 'data/processed/p042/local/mb116', 'e180_400': 'data/processed/p042/local/e180_400_ref',
       'e180_rest1172': 'data/processed/p042/local/e180_rest1172_ref'}
W_MH = 0.788
FS = (0.25, 0.40, 0.52)
LAYERS = ('E180_MH', 'E180_noMH', 'E180_sibless', 'E180', 'MB116', 'MB116_nonpep')
E2ARM = os.environ.get('P085_E2ARM', 'e2k25')
WORKERS = int(os.environ.get('CASMI_MAX_WORKERS', '8'))


def toks(s):
    return [x for x in str(s).split(';') if x and x != 'CCO']


def comp(s):
    from rdkit import Chem
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None:
        return None
    c = Counter(a.GetSymbol() for a in m.GetAtoms() if a.GetSymbol() != 'H')
    return tuple(sorted(c.items()))


def _mk(s):
    from casmi.metric import metric_key
    return metric_key(s)


def pmap(f, xs, cs=16):
    from concurrent.futures import ProcessPoolExecutor
    xs = list(xs)
    if not xs:
        return {}
    with ProcessPoolExecutor(WORKERS) as ex:
        return dict(zip(xs, ex.map(f, xs, chunksize=cs)))


def truth_tables():
    T = {}
    for tdir in ('e180_all1572', 'mb116'):
        t = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', tdir, 'truth.parquet'))
        T.update({str(m): (k, s) for m, k, s in zip(t.molecule_id, t.key, t.smiles)})
    return T


class Ranker:
    """list の中の正解の順位 (公式 key、重複除去つき)。key を付ける文字列は正解と組成が同じものと list の中で組成が重なるものだけ"""

    def __init__(self, lists, truth):
        """lists: [(mid, [smiles...])]、truth: {mid: (key, smiles)}"""
        strs = {s for _, l in lists for s in l} | {truth[m][1] for m, _ in lists}
        self.C = pmap(comp, sorted(strs), 256)
        need = set()
        for m, l in lists:
            tc = self.C[truth[m][1]]
            cnt = Counter(self.C[s] for s in l)
            need.update(s for s in l if self.C[s] == tc or cnt[self.C[s]] > 1)
        self.K = pmap(_mk, sorted(need), 16)
        self.truth = truth

    def rank(self, m, l, n=25):
        tk = self.truth[m][0]
        seen, out = set(), []
        for s in l:
            k = self.K.get(s, '~' + s) if s in self.K else '~' + s
            if k is None or k in seen:
                continue
            seen.add(k); out.append(k)
            if len(out) == n:
                break
        return out.index(tk) + 1 if tk in out else None, out


def rr(r):
    return 0.0 if r is None or (isinstance(r, float) and math.isnan(r)) else 1.0 / r


def per76():
    P = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p076-funnel/per_molecule.parquet'))
    P['molecule_id'] = P.molecule_id.astype(str)
    return P.set_index('molecule_id')


def layer_mask(R, L):
    e = R.panel.str.startswith('e180')
    return {'E180_MH': e & R.has_mh, 'E180_noMH': e & ~R.has_mh, 'E180_sibless': e & (R.sib == False), 'E180': e,
            'MB116': R.panel == 'mb116', 'MB116_nonpep': (R.panel == 'mb116') & (R.pep == False)}[L]


def dfun(means, f):
    return f * (W_MH * means['E180_MH'] + (1 - W_MH) * means['E180_noMH']) + (1 - f) * means['MB116_nonpep']


def d_of(R, col, boot=True, seed=0):
    parts = {L: R.loc[layer_mask(R, L), col].values for L in ('E180_MH', 'E180_noMH', 'MB116_nonpep')}
    out = {str(f): dict(d=float(dfun({L: v.mean() for L, v in parts.items()}, f))) for f in FS}
    if boot:
        rng = np.random.default_rng(seed)
        bs = {L: v[rng.integers(0, len(v), size=(2000, len(v)))].mean(1) for L, v in parts.items()}
        for f in FS:
            x = dfun(bs, f)
            out[str(f)]['ci'] = [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]
    return out


def base_frame():
    P = per76()
    return P[['panel', 'has_mh', 'sib', 'pep', 'gate', 'promoted', 'r_pc_c15', 'r_pc_raw', 'r_post', 'lib_max']].copy()


# ------------------------------------------------------------------ keys
def stage_keys():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    T = truth_tables()
    os.makedirs(os.path.join(OUT, 'keys'), exist_ok=True)
    P = per76()
    for panel in PANELS:
        pc = json.load(open(os.path.join(ROOT, PCW[panel], 'kroot/kaggle/working/pc_lists.json')))
        K = pmap(_mk, sorted({s for v in pc.values() for s in v['pc']}), 64)
        out, n_t = {}, 0
        for m, v in pc.items():
            ks = [K[s] for s in v['pc']]
            tk = T[m][0]
            ti = next((i for i, k in enumerate(ks) if k == tk), None)
            wi = next((i for i, k in enumerate(ks) if k is not None and k != tk), None)
            out[m] = dict(truth_idx=ti, top_wrong_idx=wi, n=len(ks))
            n_t += ti is not None
            r = P.at[m, 'r_pc_raw'] if m in P.index else np.nan
            assert (ti is None and pd.isna(r)) or (ti is not None and ti + 1 == r), (m, ti, r)   # p076 の r_pc_raw と一致
        json.dump(out, open(os.path.join(OUT, 'keys', f'{panel}.json'), 'w'))
        print(f'[p085 keys] {panel} mols {len(out)} truth_in_pc25 {n_t}', flush=True)


# ------------------------------------------------------------------ oracle (段 0)
def stage_oracle():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    T = truth_tables()
    B = base_frame()
    rows, meta = [], {}
    for panel in PANELS:
        V = pd.read_parquet(os.path.join(OUT, 'oracle', panel, 'p085_variants.parquet'))
        V = V[V.variant == 'post']
        S = {a: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for a, g in V.groupby('arm')}
        arms = sorted(S)
        lists = [(m, toks(S[a][m])) for a in arms for m in S[a]]
        Rk = Ranker(lists, T)
        meta[panel] = json.load(open(os.path.join(OUT, 'oracle', panel, 'p085_meta.json')))['arms']
        for m in S['none']:
            d = dict(panel=panel, molecule_id=m)
            r0, k0 = Rk.rank(m, toks(S['none'][m]))
            r76 = B.at[m, 'r_post']
            assert (r0 is None and pd.isna(r76)) or r0 == r76, (m, r0, r76)
            d['r_none'] = r0
            for a in ('O1', 'O2', 'Ow'):
                if a in S:
                    ra, ka = Rk.rank(m, toks(S[a][m]))
                    d[f'r_{a}'] = ra
                    d[{'O1': 'g1', 'O2': 'g2', 'Ow': 'hw'}[a]] = rr(ra) - rr(r0)
                    d[f'touched_{a}'] = ka != k0
            rows.append(d)
    R = pd.DataFrame(rows).merge(B.reset_index(), on=['panel', 'molecule_id'], how='left')
    for c in ('g1', 'g2', 'hw'):
        R[c] = R[c].fillna(0.0)
    os.makedirs(EV, exist_ok=True)
    R.to_parquet(os.path.join(EV, 'oracle_per_molecule.parquet'), index=False)
    out = dict(meta={p: {a: dict(n_modified=v.get('n_modified'), diff_vs_p076=v.get('diff_vs_p076')) for a, v in meta[p].items()} for p in meta})
    pcb = lambda r: 'none' if pd.isna(r) else ('1' if r == 1 else ('2-5' if r <= 5 else '6-25'))
    R['pcb'] = R.r_pc_c15.map(pcb)
    tab = {}
    for L in ('E180_MH', 'E180_noMH', 'MB116_nonpep', 'MB116'):
        sub = R[layer_mask(R, L)]
        tab[L] = {c: dict(sum=float(sub[c].sum()), mean=float(sub[c].mean()), up=int((sub[c] > 0).sum()), down=int((sub[c] < 0).sum()))
                  for c in ('g1', 'g2', 'hw')}
        tab[L]['by_pc_pos'] = {b: {c: float(g[c].sum()) for c in ('g1', 'g2', 'hw')} | dict(n=int(len(g)))
                               for b, g in sub.groupby('pcb')}
    out['layers'] = tab
    json.dump(out, open(os.path.join(EV, 'oracle.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(tab, ensure_ascii=False, indent=1, default=str))


# ------------------------------------------------------------------ 段 1
def stage1():
    from casmi.metric import rdkit_version_ok
    from scipy.stats import spearmanr
    assert rdkit_version_ok()
    rules = json.load(open(RULES))
    T = truth_tables()
    B = base_frame()
    O = pd.read_parquet(os.path.join(EV, 'oracle_per_molecule.parquet')).set_index('molecule_id')
    train = set(pd.read_parquet(os.path.join(ROOT, 'data/processed/label_keys.parquet'), columns=['metric_key']).metric_key.dropna())
    rows, logs = [], {}
    for panel in PANELS:
        w0 = 'data/processed/p071/e2/new'
        E0 = json.load(open(os.path.join(ROOT, w0, panel, 'eng_lists.json')))
        E1 = json.load(open(os.path.join(OUT, 'e2', E2ARM, panel, 'eng_lists.json')))
        X = pickle.load(open(os.path.join(OUT, 'e2', E2ARM, panel, 'p085_inj.pkl'), 'rb'))
        logs[panel] = {k: int(sum(v[k] for v in X['log'].values())) for k in ('n_pc', 'none', 'in_pool', 'dup', 'added')}
        logs[panel]['meta'] = json.load(open(os.path.join(OUT, 'e2', E2ARM, panel, 'meta.json')))
        lists = [(m, E0[m]['smiles']) for m in E0] + [(m, E1[m]['smiles']) for m in E1]
        Rk = Ranker(lists, T)
        x1k = pmap(_mk, sorted({E0[m]['smiles'][0] for m in E0 if E0[m]['smiles']}), 16)
        for m in E1:
            rec = X['rec'].get(m, {})
            inj = set(rec.get('inj_smiles', []))
            r0, _ = Rk.rank(m, E0[m]['smiles'], 40)
            r1, _ = Rk.rank(m, E1[m]['smiles'], 40)
            x0, x1 = (E0[m]['smiles'] or [None])[0], (E1[m]['smiles'] or [None])[0]
            tk = T[m][0]
            x1_inj = x1 in inj
            x1_inj_wrong = x1_inj and (Rk.K.get(x1) != tk)
            lib_x0 = None
            if x0 in rec.get('orig_smiles', []):
                lib_x0 = rec['orig_lib'][rec['orig_smiles'].index(x0)]
            sp = np.nan
            if len(rec.get('inj_pc_rank', [])) >= 5:
                sp = float(spearmanr(rec['inj_pc_rank'], rec['inj_blend_rank']).correlation)
            ppm = np.abs(np.asarray(rec.get('inj_ppm', []), float))
            rows.append(dict(panel=panel, molecule_id=m, r_e2_none=r0, r_e2=r1, x0_train=x1k.get(x0) in train if x0 else None, lib_x0=lib_x0,
                             x1_injected=x1_inj, x1_injected_wrong=x1_inj_wrong, n_inj=len(inj), spearman=sp,
                             n_inj_out_win=int((ppm > 10).sum()) if len(ppm) else 0))
    R = pd.DataFrame(rows).merge(B.reset_index(), on=['panel', 'molecule_id'], how='left')
    assert R[R.panel != 'mb116'].r_e2_none.isna().all(), 'E180 の正解が本線の engine 2 の 40 本にある (prep の 0/1,572 と違う)'
    R = R.merge(O[['g1', 'g2', 'hw']], left_on='molecule_id', right_index=True, how='left')
    for c in ('g1', 'g2', 'hw'):
        R[c] = R[c].fillna(0.0)
    gated = R.gate == 'untouched'
    # 予測: 正解 1 位 → g1 / 2 位 → g2 / それ以外で x1 が注入の誤答 → h_w / それ以外 0。門の分子は 0 (U7)
    pred = np.where(R.r_e2 == 1, R.g1, np.where(R.r_e2 == 2, R.g2, np.where(R.x1_injected_wrong, R.hw, 0.0)))
    R['pred'] = np.where(gated, 0.0, pred)
    os.makedirs(EV, exist_ok=True)
    R.to_parquet(os.path.join(EV, 'stage1_per_molecule.parquet'), index=False)
    mh = R[layer_mask(R, 'E180_MH') & R.r_pc_raw.notna()]
    q1, q2 = float((mh.r_e2 == 1).mean()), float((mh.r_e2 <= 2).mean())
    pcb = lambda r: 'none' if pd.isna(r) else ('1' if r == 1 else ('2-5' if r <= 5 else '6-25'))
    lay = {}
    for b, g in mh.assign(pcb=mh.r_pc_c15.map(pcb)).groupby('pcb'):
        lay[b] = dict(n=int(len(g)), q1=float((g.r_e2 == 1).mean()), q2=float((g.r_e2 <= 2).mean()),
                      x0_train={str(t): dict(n=int(len(gg)), q2=float((gg.r_e2 <= 2).mean())) for t, gg in g.groupby('x0_train')})
    p2 = mh[mh.r_pc_c15 >= 2]
    med = p2.lib_x0.median()
    r1_test = dict(n=int(len(p2)), q2_x0_train=float((p2[p2.x0_train == True].r_e2 <= 2).mean()) if (p2.x0_train == True).any() else None,
                   q2_x0_not_train=float((p2[p2.x0_train == False].r_e2 <= 2).mean()) if (p2.x0_train == False).any() else None,
                   lib_median=None if pd.isna(med) else float(med),
                   q2_lib_high=float((p2[p2.lib_x0 > med].r_e2 <= 2).mean()) if p2.lib_x0.notna().any() else None,
                   q2_lib_low=float((p2[p2.lib_x0 <= med].r_e2 <= 2).mean()) if p2.lib_x0.notna().any() else None)
    if r1_test['q2_x0_train'] is not None and r1_test['q2_x0_not_train'] is not None and r1_test['q2_lib_high'] is not None:
        r1_test['library_bias_refuted'] = bool(r1_test['q2_x0_train'] >= r1_test['q2_x0_not_train'] and abs(r1_test['q2_lib_high'] - r1_test['q2_lib_low']) <= 0.05)
    harm = {}
    e = R[R.panel != 'mb116']
    harm['E180_final2_x1_injected_wrong'] = dict(n=int((e.r_post == 2).sum()), x1_inj_wrong=int(((e.r_post == 2) & e.x1_injected_wrong & ~gated[e.index]).sum()))
    harm['E180_x1_injected_wrong'] = int((e.x1_injected_wrong & ~gated[e.index]).sum())
    mb = R[R.panel == 'mb116']
    harm['MB116'] = {f'{"nonpep" if not p else "pep"}|{"promoted" if pr else "not_promoted"}': dict(n=int(len(g)), x1_injected=int(g.x1_injected.sum()),
                     truth_lost_x1=int(((g.r_e2_none == 1) & (g.r_e2 != 1)).sum()))
                     for (p, pr), g in mb.groupby([mb.pep.astype(bool), mb.promoted.astype(bool)])}
    spear = float(np.nanmedian(R.spearman.values))
    D = d_of(R, 'pred', boot=False)
    st = rules['stage1_stop']
    stop = dict(q2_lt=q2 < st['q2_min'], predD040_lt0=D['0.4']['d'] < 0, spearman_ge=spear >= st['spearman_max'])
    out = dict(rules_sha256=open(os.path.join(ROOT, 'experiments/evidence/p085-prereg/sha256.txt')).read().split()[0],
               inj=logs, q1=q1, q2=q2, n_q=int(len(mh)), q_by_layer=lay, r1_library_bias=r1_test, harm=harm, spearman_median=spear,
               n_spearman=int(R.spearman.notna().sum()), pred_D=D,
               pred_layers={L: float(R.loc[layer_mask(R, L), 'pred'].mean()) for L in LAYERS},
               n_inj_out_win=int(R.n_inj_out_win.sum()), stop=stop, close=bool(any(stop.values())))
    json.dump(out, open(os.path.join(EV, 'stage1.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


# ------------------------------------------------------------------ 段 2
def lb_numbers(R, col):
    from math import erf, sqrt
    ws, xs = [], []
    for L, w in (('E180_MH', 0.40 * W_MH), ('E180_noMH', 0.40 * (1 - W_MH)), ('MB116_nonpep', 0.60)):
        v = R.loc[layer_mask(R, L), col].values
        ws.append(np.full(len(v), w / len(v))); xs.append(v)
    w, x = np.concatenate(ws), np.concatenate(xs)
    mu = float((w * x).sum()); sd = float(np.sqrt((w * (x - mu) ** 2).sum()))
    se = sd / sqrt(400)
    Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    tab = {str(dl): dict(standard=1 - Phi((0.003 - dl) / se), relaxed=1 - Phi((-0.003 - dl) / se)) for dl in (-0.005, 0.0, 0.003, 0.006, 0.010)}
    return dict(sigma_d=sd, se=se, kubun=('小' if sd < 0.075 else '大'), pass_prob=tab)


def stage2():
    from casmi.metric import paired_delta_ci, rdkit_version_ok
    assert rdkit_version_ok()
    rules = json.load(open(RULES))
    T = truth_tables()
    B = base_frame()
    S1 = pd.read_parquet(os.path.join(EV, 'stage1_per_molecule.parquet')).set_index(['panel', 'molecule_id'])
    rows, meta = [], {}
    for panel in PANELS:
        V = pd.read_parquet(os.path.join(OUT, 'replay', panel, 'p085_variants.parquet'))
        V = V[V.variant == 'post']
        S = {a: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for a, g in V.groupby('arm')}
        meta[panel] = json.load(open(os.path.join(OUT, 'replay', panel, 'p085_meta.json')))
        Rk = Ranker([(m, toks(S[a][m])) for a in S for m in S[a]], T)
        for m in S['none']:
            r0, k0 = Rk.rank(m, toks(S['none'][m]))
            r1, k1 = Rk.rank(m, toks(S['e2k25'][m]))
            r76 = B.at[m, 'r_post']
            assert (r0 is None and pd.isna(r76)) or r0 == r76, (m, r0, r76)
            rows.append(dict(panel=panel, molecule_id=m, r_none=r0, r_e2=r1, touched=k0 != k1))
    R = pd.DataFrame(rows).merge(B.reset_index(), on=['panel', 'molecule_id'], how='left')
    R = R.merge(S1[['r_e2_none', 'x1_injected_wrong']].rename(columns={'r_e2_none': 'eng_r_none'}).reset_index(), on=['panel', 'molecule_id'], how='left')
    S1r = S1['r_e2'].rename('eng_r_e2').reset_index()
    R = R.merge(S1r, on=['panel', 'molecule_id'], how='left')
    R['rr_none'] = R.r_none.map(rr); R['rr_e2'] = R.r_e2.map(rr); R['d'] = R.rr_e2 - R.rr_none
    gated = R.gate == 'untouched'
    R['path'] = np.where(gated, 'gated', np.where(R.eng_r_e2.notna() & R.eng_r_none.isna(), 'truth_new_in_e2',
                         np.where(R.x1_injected_wrong, 'x1_injected_wrong', 'other')))
    R.to_parquet(os.path.join(EV, 'per_molecule.parquet'), index=False)
    lay = {}
    for L in LAYERS:
        sub = R[layer_mask(R, L)]
        a, b = sub.rr_none.values, sub.rr_e2.values
        dm, ci = paired_delta_ci(a, b)
        lay[L] = dict(n_mol=int(len(sub)), base_mrr=float(a.mean()), dmrr=float(dm), ci=[float(x) for x in ci], touched=int(sub.touched.sum()),
                      up=int((b > a).sum()), down=int((b < a).sum()), rescue=int(((a < 1) & (b == 1)).sum()), break_=int(((a == 1) & (b < 1)).sum()),
                      by_path={p: dict(n=int(len(g)), sum_d=float(g.d.sum())) for p, g in sub.groupby('path')})
    D = d_of(R, 'd')
    rej = {L: bool(lay[L]['touched'] >= 10 and lay[L]['ci'][1] < 0) for L in ('MB116_nonpep', 'E180_sibless')}
    a_ok = all(D[str(f)]['d'] >= 0 for f in FS)
    c_ok = lay['E180_MH']['ci'][0] > 0
    lbn = lb_numbers(R, 'd')
    se_lb = lbn['se']
    fc = rules['forecast']
    center = fc['center_ratio'] * D['0.4']['d']
    band = [fc['low_ratio'] * D['0.25']['d'] - 2 * se_lb, fc['high_ratio'] * D['0.52']['d'] + 2 * se_lb]
    line = 'standard (Δ1 ≥ +0.003)' if center >= 0.003 else 'relaxed (Δ1 > −0.003)'
    out = dict(rules_sha256=open(os.path.join(ROOT, 'experiments/evidence/p085-prereg/sha256.txt')).read().split()[0],
               replay_meta={p: dict(gate=m['gate'], n_added=m['n_added'], arms={a: dict(diff_vs_p076=v['diff_vs_p076'], xf=v['xf'].get('n_moved'),
                                                                                       r2=v['r2'].get('n_changed'), gl2_missing_cand=v['gl2_missing_cand'])
                                                                              for a, v in m['arms'].items()}) for p, m in meta.items()},
               layers=lay, D=D, reject=rej, a_D3_ge0=a_ok, c_mh_ci_lo_gt0=c_ok, lb_candidate=bool(a_ok and not any(rej.values()) and c_ok),
               lb=lbn, forecast=dict(center=center, band=band, se_lb=se_lb, line=line))
    json.dump(out, open(os.path.join(EV, 'g0.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: out[k] for k in ('layers', 'D', 'reject', 'a_D3_ge0', 'c_mh_ci_lo_gt0', 'lb_candidate', 'forecast')}, ensure_ascii=False, indent=1, default=str))


# ------------------------------------------------------------------ 考察レビュー 1 巡目の集計 (B1-B4・R1・R2・R5、stage1.json の 'review' に足す)
def stage_review():
    rules = json.load(open(RULES))
    J = json.load(open(os.path.join(EV, 'stage1.json')))
    R = pd.read_parquet(os.path.join(EV, 'stage1_per_molecule.parquet'))
    KK = {}
    for panel in PANELS:
        KK.update({(panel, m): v for m, v in json.load(open(os.path.join(OUT, 'keys', f'{panel}.json'))).items()})
    X = {}
    for panel in PANELS:
        X[panel] = pickle.load(open(os.path.join(OUT, 'e2', E2ARM, panel, 'p085_inj.pkl'), 'rb'))['rec']
    gated = R.gate == 'untouched'
    rv = {}
    # B2: 予測 D(f) の分子単位の bootstrap (標本の揺れだけ、近似の誤差は含まない)
    rng = np.random.default_rng(85)
    parts = {L: R.loc[layer_mask(R, L), 'pred'].values for L in ('E180_MH', 'E180_noMH', 'MB116_nonpep')}
    bs = {L: v[rng.integers(0, len(v), size=(4000, len(v)))].mean(1) for L, v in parts.items()}
    dd = {}
    for f in FS:
        x = dfun(bs, f)
        dd[str(f)] = dict(d=float(dfun({L: v.mean() for L, v in parts.items()}, f)), ci=[float(np.quantile(x, .025)), float(np.quantile(x, .975))],
                          p_pos=float((x > 0).mean()))
    e_adj = W_MH * bs['E180_MH'] + (1 - W_MH) * bs['E180_noMH']
    fstar = -bs['MB116_nonpep'] / (e_adj - bs['MB116_nonpep'])
    e0 = W_MH * parts['E180_MH'].mean() + (1 - W_MH) * parts['E180_noMH'].mean(); m0 = parts['MB116_nonpep'].mean()
    rv['pred_D_boot'] = dd
    rv['break_even_f'] = dict(point=float(-m0 / (e0 - m0)), ci=[float(np.nanquantile(fstar, .025)), float(np.nanquantile(fstar, .975))])
    rv['mb116_nonpep_term'] = dict(d=float(m0), ci=[float(np.quantile(bs['MB116_nonpep'], .025)), float(np.quantile(bs['MB116_nonpep'], .975))])
    n_np = len(parts['MB116_nonpep'])
    rv['to_zero_D040'] = dict(e_adj=float(e0), mb_np_sum_rr=float(parts['MB116_nonpep'].sum()), n_mb_np=n_np,
                              mb_np_loss_needed_rr=float(-0.40 * e0 / 0.60 * n_np), e180_factor_needed=float(-0.60 * m0 / (0.40 * e0)))
    # R2: E180 MH の予測の場面の内訳
    mh = R[layer_mask(R, 'E180_MH')]
    sc = np.where(mh.gate == 'untouched', 'gate', np.where(mh.r_e2 == 1, 'g1', np.where(mh.r_e2 == 2, 'g2', np.where(mh.x1_injected_wrong, 'hw', 'zero'))))
    rv['e180_mh_scenarios'] = {k: int(v) for k, v in Counter(sc).items()}
    rv['lost105_q1'] = float((mh[(mh.r_pc_c15 == 1) & (mh.r_post != 1)].r_e2 == 1).mean())
    # B1・B3: x1 の置き換えの偶然の率・上位 5 本の注入・engine 2 の 1 位だった正解を保つか・x1 の注入の PubChem の位置
    rows = []
    for _, r in R.iterrows():
        rec = X[r.panel].get(r.molecule_id)
        if not rec:
            continue
        n_inj, n_c = len(rec['inj_smiles']), rec['n_cand']
        br = np.asarray(rec['inj_blend_rank']); pr = np.asarray(rec['inj_pc_rank'])
        top_pc = int(pr[np.argmin(br)]) if len(br) and br.min() == 1 else None
        rows.append(dict(panel=r.panel, molecule_id=r.molecule_id, n_cand=n_c, chance_x1=n_inj / n_c if n_c else np.nan, inj_top5=int((br <= 5).sum()),
                         chance_top5=5 * n_inj / n_c if n_c else np.nan, x1_inj_pc_rank=top_pc,
                         pc1_blend=int(br[pr == 1][0]) if (pr == 1).any() else None))
    Z = R.merge(pd.DataFrame(rows), on=['panel', 'molecule_id'], how='left')
    grp = np.where(Z.panel == 'mb116', np.where(Z.pep == False, 'MB116_nonpep', 'MB116_pep'), 'E180')
    ch = {}
    for g in ('E180', 'MB116_nonpep', 'MB116_pep'):
        z = Z[(grp == g) & ~(Z.gate == 'untouched')]
        ch[g] = dict(n=int(len(z)), x1_injected=float(z.x1_injected.mean()), chance_x1=float(z.chance_x1.mean()),
                     inj_top5=float(z.inj_top5.mean()), chance_top5=float(z.chance_top5.mean()),
                     n_cand_median=float(z.n_cand.median()))
        if g != 'E180':
            t1 = z[z.r_e2_none == 1]
            t2 = z[z.r_e2_none <= 2]
            ch[g].update(truth_e2top1_kept=f'{int((t1.r_e2 == 1).sum())}/{len(t1)}',
                         truth_e2top2_after_median=float(t2.r_e2.fillna(41).median()) if len(t2) else None,
                         truth_e2top2_kept=f'{int((t2.r_e2 <= 2).sum())}/{len(t2)}',
                         truth_e2top2_kept_pred0=int(((t2.r_e2 <= 2) & (t2.pred == 0)).sum()),
                         truth_e2top2_pushed=int((~(t2.r_e2 <= 2)).sum()), truth_e2top2_pushed_pred0=int((~(t2.r_e2 <= 2) & (t2.pred == 0)).sum()),
                         x1_inj_pc1=f'{int((z.x1_inj_pc_rank == 1).sum())}/{int(z.x1_injected.sum())}',
                         x1_inj_pc2_25=f'{int(((z.x1_inj_pc_rank >= 2)).sum())}/{int(z.x1_injected.sum())}')
    rv['x1_vs_chance'] = ch
    # B4: 派生 ③ の信号 (生の PubChem 1 位が engine 2 の blend で 2 位以内 = 合意、注入された分だけ。blend の順位は key の重複除去の前)
    e = Z[(Z.panel != 'mb116') & Z.pc1_blend.notna()]
    t_is1 = np.array([KK[(p, m)]['truth_idx'] == 0 for p, m in zip(e.panel, e.molecule_id)])
    agree = (e.pc1_blend <= 2).values
    mbz = Z[(Z.panel == 'mb116') & Z.pc1_blend.notna()]
    pro = e.promoted.astype(bool).values
    rv['deriv3_agreement'] = dict(
        e180_pc1_truth=dict(n=int(t_is1.sum()), agree=float(agree[t_is1].mean())),
        e180_pc1_wrong=dict(n=int((~t_is1).sum()), agree=float(agree[~t_is1].mean())),
        mb116_promoted=dict(n=int(mbz.promoted.sum()), agree=float((mbz[mbz.promoted.astype(bool)].pc1_blend <= 2).mean())),
        mb116_promoted_nonpep=dict(n=int((mbz.promoted.astype(bool) & (mbz.pep == False)).sum()),
                                   agree=float((mbz[mbz.promoted.astype(bool) & (mbz.pep == False)].pc1_blend <= 2).mean())),
        e180_promoted_p_truth_given_agree=float(t_is1[pro & agree].mean()) if (pro & agree).any() else None,
        e180_promoted_p_truth_given_disagree=float(t_is1[pro & ~agree].mean()) if (pro & ~agree).any() else None,
        n_e180_promoted=dict(agree=int((pro & agree).sum()), disagree=int((pro & ~agree).sum())))
    # 派生 ①: x1 の置き換えの注入の PubChem の位置 (MB116) と得の PubChem 1 位の層の割合
    o = json.load(open(os.path.join(EV, 'oracle.json')))['layers']['E180_MH']
    rv['deriv1'] = dict(gain_g1_pc1_share=o['by_pc_pos']['1']['g1'] / o['g1']['sum'])
    # B4 (c): e2k25 の再開条件 = pool の外を見分けて注入を絞ったとき D > 0 になる LR+ (TPR/FPR)
    rv['restart_lr_plus'] = {str(f): float((1 - f) * -m0 / (f * e0)) for f in (0.25, 0.40)}
    J['review'] = rv
    json.dump(J, open(os.path.join(EV, 'stage1.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(rv, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['keys', 'oracle', 'stage1', 'stage2', 'review'])
    a = ap.parse_args()
    {'keys': stage_keys, 'oracle': stage_oracle, 'stage1': stage1, 'stage2': stage2, 'review': stage_review}[a.stage]()
