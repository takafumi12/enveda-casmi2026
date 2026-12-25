"""PROP-079 の採点と読み (.venv = 公式 rdkit 2026.3.3、casmi.metric の key)。規則 experiments/evidence/p079-prereg/rules.json。

stage arms: scripts/p079_replay.py の腕 (none / A1 / A2 / lam0.5 / lam0.7 / lam1.3) の最終 list の正解の順位 → 層ごとの ΔMRR (paired CI)・
  触った / 救う / 壊す・D(f)・選ぶ側 / 読む側・§3.5 の拒否・LB の線の費用。none の順位は PROP-076 の r_post と全分子一致を assert。
stage lost: 再生 2 (E180 [M+H]+ で cell 15 の後の PubChem の 1 位が正解なのに最終で 1 位でない分子) の式の同異と z(GL2) の差。
出力: experiments/evidence/p079-replay/{arms.json,per_molecule_arms.parquet,lost.json,lost_per_molecule.csv}
usage:
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p079_score.py --stage arms
  CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p079_score.py --stage lost
"""
import argparse, hashlib, json, math, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
RP = os.path.join(ROOT, 'data/processed/p079/replay')
P76 = os.path.join(ROOT, 'data/processed/p076/replay')
EV = os.path.join(ROOT, 'experiments/evidence/p079-replay')
RULES = os.path.join(ROOT, 'experiments/evidence/p079-prereg/rules.json')
PANELS = ('e180_400', 'e180_rest1172', 'mb116')
W_MH = 0.788                       # J-np 250 分子のうち [M+H]+ を持つ割合 (197/250、rules.json)
FS = (0.25, 0.40, 0.52)
LAYERS = ('E180_MH', 'E180_noMH', 'E180_sibless', 'MB116', 'MB116_nonpep')
ARM_SRC = {'A1': ('nofwd', 'postA1'), 'A2': ('nofwd', 'post'), 'lam0.5': ('lam0.5', 'post'), 'lam0.7': ('lam0.7', 'post'),
           'lam1.3': ('lam1.3', 'post')}


def half(m):
    return 'sel' if int(hashlib.md5(('p079:' + m).encode()).hexdigest()[:12], 16) / 16 ** 12 < 0.5 else 'read'


def toks(s):
    return [x for x in str(s).split(';') if x and x != 'CCO']


# ------------------------------------------------------------------------------------------------ arms
def stage_arms():
    from concurrent.futures import ProcessPoolExecutor
    from casmi.metric import metric_key, paired_delta_ci, rdkit_version_ok
    assert rdkit_version_ok()
    os.makedirs(EV, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    P = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p076-funnel/per_molecule.parquet'))
    P['molecule_id'] = P.molecule_id.astype(str)
    rows, metas = [], {}
    with ProcessPoolExecutor(workers) as ex:
        for panel in PANELS:
            meta = json.load(open(os.path.join(RP, panel, 'p079_meta.json')))
            metas[panel] = meta
            V = pd.read_parquet(os.path.join(RP, panel, 'p079_variants.parquet'))
            S = {(a, v): dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for (a, v), g in V.groupby(['arm', 'variant'])}
            V76 = pd.read_parquet(os.path.join(P76, panel, 'p076_variants.parquet'))
            post76 = dict(zip(V76[V76.variant == 'post'].molecule_id.astype(str), V76[V76.variant == 'post'].smiles.astype(str)))
            tdir = 'mb116' if panel == 'mb116' else 'e180_all1572'
            T = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', tdir, 'truth.parquet'))
            truth = {str(m): k for m, k in zip(T.molecule_id, T.key)}
            Pp = P[P.panel == panel].set_index('molecule_id')
            mids = list(Pp.index)
            assert all(S[('none', 'post')][m] == post76[m] for m in mids), 'none の post が p076 と違う'
            # key は、none と文字列が違う分子の list の文字列だけに付ける (同じ list は順位も同じ = p076 の r_post)
            need = set()
            for arm, (a, v) in ARM_SRC.items():
                for m in mids:
                    if S[(a, v)][m] != post76[m]:
                        need.update(toks(S[(a, v)][m])); need.update(toks(post76[m]))
            need = sorted(need)
            K = dict(zip(need, ex.map(metric_key, need, chunksize=8)))
            print(f'[p079 score] {panel} keyed {len(K)}', flush=True)

            def keyseq(s):
                seen, out = set(), []
                for x in toks(s):
                    k = K[x]
                    if k is None or k in seen:
                        continue
                    seen.add(k); out.append(k)
                    if len(out) == 25:
                        break
                return out

            def rank(s, m):
                ks = keyseq(s)
                return ks.index(truth[m]) + 1 if truth[m] in ks else None
            nofwd = set(meta['nofwd'])
            for m in mids:
                r0 = Pp.at[m, 'r_post']
                r0 = None if pd.isna(r0) else int(r0)
                d = dict(panel=panel, molecule_id=m, has_mh=bool(Pp.at[m, 'has_mh']), sib=Pp.at[m, 'sib'], pep=Pp.at[m, 'pep'],
                         nofwd=m in nofwd, promoted=bool(Pp.at[m, 'promoted']), r_v4_76=Pp.at[m, 'r_v4'], r_none=r0, half=half(m))
                for arm, (a, v) in ARM_SRC.items():
                    s = S[(a, v)][m]
                    if s == post76[m]:
                        d[f'r_{arm}'], d[f'touched_{arm}'] = r0, False
                    else:
                        d[f'r_{arm}'] = rank(s, m)
                        d[f'touched_{arm}'] = keyseq(s) != keyseq(post76[m])
                rows.append(d)
    R = pd.DataFrame(rows)
    rr = lambda r: 0.0 if r is None or (isinstance(r, float) and math.isnan(r)) else 1.0 / r
    R['rr_none'] = R.r_none.map(rr)
    for arm in ARM_SRC:
        R[f'rr_{arm}'] = R[f'r_{arm}'].map(rr)
        R[f'd_{arm}'] = R[f'rr_{arm}'] - R.rr_none
    R.to_parquet(os.path.join(EV, 'per_molecule_arms.parquet'), index=False)
    res = analyse(R, metas, paired_delta_ci)
    json.dump(res, open(os.path.join(EV, 'arms.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print_summary(res)


def layer_mask(R, L):
    e = R.panel.str.startswith('e180')
    return {'E180_MH': e & R.has_mh, 'E180_noMH': e & ~R.has_mh, 'E180_sibless': e & (R.sib == False),
            'MB116': R.panel == 'mb116', 'MB116_nonpep': (R.panel == 'mb116') & (R.pep == False), 'E180': e}[L]


def dfun(means, f):
    e_adj = W_MH * means['E180_MH'] + (1 - W_MH) * means['E180_noMH']
    return f * e_adj + (1 - f) * means['MB116_nonpep']


def d_of(R, arm, boot=True, seed=0):
    """D(f) の点と、層ごとに独立に復元抽出した 95% 区間"""
    parts = {L: R.loc[layer_mask(R, L), f'd_{arm}'].values for L in ('E180_MH', 'E180_noMH', 'MB116_nonpep')}
    pt = {f: dfun({L: v.mean() for L, v in parts.items()}, f) for f in FS}
    out = {str(f): dict(d=pt[f]) for f in FS}
    raw = {str(f): f * R.loc[layer_mask(R, 'E180'), f'd_{arm}'].mean() + (1 - f) * R.loc[layer_mask(R, 'MB116'), f'd_{arm}'].mean() for f in FS}
    p78 = {str(f): f * parts['E180_MH'].mean() + (1 - f) * parts['MB116_nonpep'].mean() for f in FS}
    if boot:
        rng = np.random.default_rng(seed)
        bs = {L: v[rng.integers(0, len(v), size=(2000, len(v)))].mean(1) for L, v in parts.items()}
        for f in FS:
            x = dfun(bs, f)
            out[str(f)]['ci'] = [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]
    return dict(adj=out, raw_e180all_mb116all=raw, p078_form=p78, n={L: int(len(v)) for L, v in parts.items()})


def layer_stats(R, arm, paired_delta_ci):
    out = {}
    for L in LAYERS:
        sub = R[layer_mask(R, L)]
        a, b = sub.rr_none.values, sub[f'rr_{arm}'].values
        dm, ci = paired_delta_ci(a, b)
        out[L] = dict(n_mol=int(len(sub)), n_nofwd=int(sub.nofwd.sum()), base_mrr=float(a.mean()), dmrr=dm, ci=list(ci),
                      touched=int(sub[f'touched_{arm}'].sum()), up=int((b > a).sum()), down=int((b < a).sum()),
                      rescue=int(((a < 1) & (b == 1)).sum()), break_=int(((a == 1) & (b < 1)).sum()))
    return out


def reject(ls):
    return {L: bool(ls[L]['touched'] >= 10 and ls[L]['ci'][1] < 0) for L in ('MB116_nonpep', 'E180_sibless')}


def lb_cost(R, arm, f=0.40):
    """Δ1 の SE = σ_d / √400 (σ_d = D(0.40) の混合の分子ごとの Δ の重み付き SD) での型 (ii) の線の通過確率 [計]"""
    from math import erf, sqrt
    ws, xs = [], []
    for L, w in (('E180_MH', f * W_MH), ('E180_noMH', f * (1 - W_MH)), ('MB116_nonpep', 1 - f)):
        v = R.loc[layer_mask(R, L), f'd_{arm}'].values
        ws.append(np.full(len(v), w / len(v))); xs.append(v)
    w, x = np.concatenate(ws), np.concatenate(xs)
    mu = float((w * x).sum()); sd = float(np.sqrt((w * (x - mu) ** 2).sum()))
    touched = float(sum(wt * R.loc[layer_mask(R, L), f'touched_{arm}'].mean() for L, wt in
                        (('E180_MH', f * W_MH), ('E180_noMH', f * (1 - W_MH)), ('MB116_nonpep', 1 - f))))
    se = sd / sqrt(400)
    Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    tab = {str(dl): dict(standard=1 - Phi((0.003 - dl) / se) if se > 0 else float(dl >= 0.003),
                         relaxed=1 - Phi((-0.003 - dl) / se) if se > 0 else float(dl > -0.003)) for dl in (-0.005, 0.0, 0.003, 0.006, 0.010)}
    return dict(sigma_d=sd, se=se, touched_frac_mix=touched, kubun=('小' if sd < 0.075 else '大'), pass_prob=tab)


def choose(R, grid, zero):
    """選ぶ側で D(0.40) が最大の腕。zero (何もしない) は 0。最大が 0 以下なら zero。同値は grid の順 (先が優先)"""
    S = R[R.half == 'sel']
    vals = {zero: 0.0}
    for a in grid:
        if a != zero:
            vals[a] = d_of(S, a, boot=False)['adj']['0.4']['d']
    best = zero
    for a in grid:
        if vals[a] > vals[best] + 1e-12:
            best = a
    return best, vals


def analyse(R, metas, paired_delta_ci):
    res = dict(n_mol={p: int((R.panel == p).sum()) for p in PANELS}, nofwd={p: len(metas[p]['nofwd']) for p in PANELS},
               nofwd_layers={L: int(R.loc[layer_mask(R, L), 'nofwd'].sum()) for L in LAYERS + ('E180',)},
               replay_meta={p: {a: dict(secs=m['secs'], merge=m['merge'], xf_moved=m['xf'].get('n_moved'), r2_changed=m['r2'].get('n_changed'),
                                        gl2_missing_cand=m['gl2_missing_cand'], vs_p076=m['vs_p076'], n_fg_reordered=m['n_fg_reordered'])
                                for a, m in metas[p]['arms'].items()} for p in PANELS},
               arms={})
    for arm in ARM_SRC:
        ls = layer_stats(R, arm, paired_delta_ci)
        res['arms'][arm] = dict(full=dict(layers=ls, D=d_of(R, arm), reject=reject(ls), lb_cost=lb_cost(R, arm)),
                                sel=dict(D=d_of(R[R.half == 'sel'], arm)), read=dict(D=d_of(R[R.half == 'read'], arm),
                                layers=layer_stats(R[R.half == 'read'], arm, paired_delta_ci)))
    # 再生 1: 格子 {none, A1, A2}
    best1, v1 = choose(R, ['none', 'A1', 'A2'], 'none')
    r1 = dict(select_values=v1, selected=best1)
    if best1 != 'none':
        sel = res['arms'][best1]['sel']['D']['adj']['0.4']['d']; rd = res['arms'][best1]['read']['D']['adj']['0.4']['d']
        use = 'full' if np.sign(sel) != np.sign(rd) else 'read'
        Dr = res['arms'][best1][use]['D']['adj']
        r1.update(reading_source=use, D_read={f: Dr[f]['d'] for f in Dr}, reject=res['arms'][best1]['full']['reject'])
        r1['lb_candidate'] = bool(all(Dr[f]['d'] >= 0 for f in Dr) and not any(res['arms'][best1]['full']['reject'].values()))
    else:
        r1['lb_candidate'] = False
    # MB116 の損の側: 融合が誤った昇格から戻していた分子 (v4 で 1 位でない → 最終 1 位) のうち forward の点が無い分子
    mb = R[R.panel == 'mb116']
    r1['mb116_fusion_restored'] = dict(all=int(((mb.r_v4_76 != 1) & (mb.r_none == 1)).sum()),
                                       nofwd=int(((mb.r_v4_76 != 1) & (mb.r_none == 1) & mb.nofwd).sum()))
    res['replay1'] = r1
    # 再生 3: 較正 (λ 1.3 − 1.0、全分子) → 出たときだけ選ぶ
    c = res['arms']['lam1.3']['full']['D']['adj']
    calib = bool(all(c[f]['d'] < 0 for f in c) and c['0.4']['ci'][1] < 0)
    r3 = dict(calibration=dict(D={f: c[f] for f in c}, passed=calib))
    best3, v3 = choose(R, ['lam1.0', 'lam0.7', 'lam0.5'], 'lam1.0')
    r3['select_values_descriptive'] = v3
    if calib:
        r3['selected'] = best3
        if best3 != 'lam1.0':
            sel = res['arms'][best3]['sel']['D']['adj']['0.4']['d']; rd = res['arms'][best3]['read']['D']['adj']['0.4']['d']
            use = 'full' if np.sign(sel) != np.sign(rd) else 'read'
            Dr = res['arms'][best3][use]['D']['adj']
            r3.update(reading_source=use, D_read={f: Dr[f]['d'] for f in Dr}, reject=res['arms'][best3]['full']['reject'])
            r3['lb_candidate'] = bool(all(Dr[f]['d'] >= 0 for f in Dr) and not any(res['arms'][best3]['full']['reject'].values()))
        else:
            r3['lb_candidate'] = False
    else:
        r3['selected'] = None
        r3['lb_candidate'] = False
        r3['note'] = '較正が出ない → 再生では λ を読めない (下げる側は記述だけ)'
    res['replay3'] = r3
    return res


def print_summary(res):
    print(json.dumps(dict(nofwd=res['nofwd'], nofwd_layers=res['nofwd_layers'], replay1=res['replay1'], replay3=res['replay3']), ensure_ascii=False, indent=1, default=str))
    for arm, a in res['arms'].items():
        print(f'--- {arm}  D(f) adj', {f: round(v['d'], 4) for f, v in a['full']['D']['adj'].items()}, 'ci0.4', a['full']['D']['adj']['0.4'].get('ci'),
              'reject', a['full']['reject'])
        for L, s in a['full']['layers'].items():
            print(f'   {L:13s} n {s["n_mol"]:5d} nofwd {s["n_nofwd"]:5d} base {s["base_mrr"]:.4f} d {s["dmrr"]:+.4f} [{s["ci"][0]:+.4f},{s["ci"][1]:+.4f}] '
                  f'touched {s["touched"]} up {s["up"]} down {s["down"]} rescue {s["rescue"]} break {s["break_"]}')


# ------------------------------------------------------------------------------------------------ lost
def stage_lost():
    from concurrent.futures import ProcessPoolExecutor
    from casmi.metric import metric_key, rdkit_version_ok
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    sys.path.insert(0, os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p071-assets/casmi26-glacier'))
    import gl_fuse
    assert rdkit_version_ok()
    os.makedirs(EV, exist_ok=True)
    un = rdMolStandardize.Uncharger()

    def neu(s):
        """XF の _neu62 と同じ: 中性化した分子式と電荷が残るか"""
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            return s, True
        try:
            u = un.uncharge(Chem.Mol(m))
        except Exception:
            u = m
        return CalcMolFormula(u), any(a.GetFormalCharge() != 0 for a in u.GetAtoms())
    P = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p076-funnel/per_molecule.parquet'))
    P['molecule_id'] = P.molecule_id.astype(str)
    E = P[P.panel.str.startswith('e180') & P.has_mh]
    pop = E[(E.r_pc_c15 == 1) & (E.r_post != 1)]
    n_c15_1, n_final_1 = int((E.r_pc_c15 == 1).sum()), int((E.r_post == 1).sum())
    n_final1_not_c15 = int(((E.r_post == 1) & (E.r_pc_c15 != 1)).sum())
    T = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels/e180_all1572/truth.parquet'))
    truth = {str(m): (k, s) for m, k, s in zip(T.molecule_id, T.key, T.smiles)}
    lists, gl2 = {}, {}
    for panel in ('e180_400', 'e180_rest1172'):
        V = pd.read_parquet(os.path.join(P76, panel, 'p076_variants.parquet'))
        for st in ('c19', 'xf', 'post', 'pc_c15', 'base25', 'eng', 'v4'):
            g = V[V.variant == st]
            for m, s in zip(g.molecule_id.astype(str), g.smiles):
                lists[(st, m)] = toks(s)
        gl2.update(json.load(open(os.path.join(ROOT, 'data/processed/p062/g01', panel, 'gl_work/gl_out.json'))))
    need = set()
    for m in pop.molecule_id:
        need.update(lists[('c19', m)][:25]); need.update(lists[('xf', m)][:25]); need.update(lists[('pc_c15', m)][:3])
        need.update(lists[('base25', m)]); need.update(lists[('eng', m)][:40]); need.update(lists[('v4', m)][:1])
        need.update((gl2.get(m) or {}).keys())
    need = sorted(need)
    with ProcessPoolExecutor(int(os.environ.get('CASMI_MAX_WORKERS', '4'))) as ex:
        K = dict(zip(need, ex.map(metric_key, need, chunksize=16)))
    rows = []
    for m in pop.molecule_id:
        tk, ts = truth[m]
        xf, c19 = lists[('xf', m)], lists[('c19', m)]
        top1 = xf[0]
        assert K[top1] != tk, m
        pc1 = lists[('pc_c15', m)][0]
        assert K[pc1] == tk, f'{m}: pc_c15 の 1 位が正解でない'
        ft, fw = neu(ts), neu(top1)
        g = {k: v for k, v in (gl2.get(m) or {}).items() if v is not None and math.isfinite(v)}
        T10 = c19[:10]
        v = [g.get(x) for x in T10]
        fin = [x is not None for x in v]
        z = gl_fuse._z([x if f else None for x, f in zip(v, fin)]) if sum(fin) >= 2 else None
        xs = [x for x in v if x is not None]
        mu = float(np.mean(xs)) if len(xs) >= 2 else None
        sd = float(np.std(xs, ddof=1)) if len(xs) >= 2 else None
        # 正解の文字列 (2 回目の GL の点がある文字列のうち key が正解のもの、c19 の上位 10 本の中を優先)
        t_in10 = [i for i, x in enumerate(T10) if K.get(x) == tk]
        t_any = [x for x in g if K.get(x) == tk]
        zt, t_src = None, 'none'
        if z is not None and t_in10 and fin[t_in10[0]]:
            zt, t_src = z[t_in10[0]], 'top10'
        elif z is not None and t_any and sd:
            zt, t_src = (g[t_any[0]] - mu) / sd, 'extrapolated'
        w_i = [i for i, x in enumerate(T10) if x == top1]
        zw = z[w_i[0]] if (z is not None and w_i and fin[w_i[0]]) else ((g[top1] - mu) / sd if (z is not None and top1 in g and sd) else None)
        r_post = P.set_index('molecule_id').at[m, 'r_post']
        band = ('lost' if pd.isna(r_post) else '2' if r_post == 2 else '3' if r_post == 3 else '4-10' if r_post <= 10 else '11-25')
        r_c19 = P.set_index('molecule_id').at[m, 'r_c19']
        xf_cond = bool((not pd.isna(r_c19)) and r_c19 in (2, 3) and ft[0] != fw[0] and zt is not None and zw is not None and zt - zw >= 1.0)
        rows.append(dict(molecule_id=m, r_post=r_post, r_c19=r_c19, r_v4=P.set_index('molecule_id').at[m, 'r_v4'], band=band,
                         promoted=bool(P.set_index('molecule_id').at[m, 'promoted']), fuse_branch=P.set_index('molecule_id').at[m, 'fuse_branch'],
                         truth_formula=ft[0], top1_formula=fw[0], same_formula=ft[0] == fw[0], charged=bool(ft[1] or fw[1]),
                         top1_in_pc=top1 in lists[('pc_c15', m)] or K[top1] in {K.get(x) for x in lists[('pc_c15', m)][:3]},
                         z_truth=zt, z_top1=zw, dz=(zt - zw) if (zt is not None and zw is not None) else None, z_truth_src=t_src,
                         top1_src=('both' if K[top1] in {K.get(x) for x in lists[('base25', m)]} and K[top1] in {K.get(x) for x in lists[('eng', m)][:40]}
                                   else 'e1' if K[top1] in {K.get(x) for x in lists[('base25', m)]} else 'e2' if K[top1] in {K.get(x) for x in lists[('eng', m)][:40]} else 'other'),
                         top1_is_v4_top1=K[top1] == K.get(lists[('v4', m)][0]), truth_is_v4_top1=K.get(lists[('v4', m)][0]) == tk,
                         xf_cond=xf_cond, xf_moved=bool(P.set_index('molecule_id').at[m, 'xf_moved']), n_gl2=len(g)))
    L = pd.DataFrame(rows)
    L.to_csv(os.path.join(EV, 'lost_per_molecule.csv'), index=False)

    def dist(x):
        x = np.asarray([v for v in x if v is not None and not pd.isna(v)], dtype=float)
        if not len(x):
            return dict(n=0)
        return dict(n=int(len(x)), median=float(np.median(x)), q25=float(np.quantile(x, 0.25)), q75=float(np.quantile(x, 0.75)),
                    ge1=int((x >= 1.0).sum()), gt0=int((x > 0).sum()), le_m1=int((x <= -1.0).sum()))
    out = dict(population=dict(n=int(len(L)), n_c15_top1=n_c15_1, n_final_top1=n_final_1, n_final_top1_not_from_c15=n_final1_not_c15,
                               note='076 の「101」= 260 − 159 (最終 1 位の分子のうち cell 15 後に 1 位でなかった分子を含む差)'),
               formula=dict(same=int(L.same_formula.sum()), different=int((~L.same_formula).sum())),
               band={b: dict(same=int(((L.band == b) & L.same_formula).sum()), different=int(((L.band == b) & ~L.same_formula).sum()))
                     for b in ('2', '3', '4-10', '11-25', 'lost')},
               dz=dict(same=dist(L[L.same_formula].dz), different=dist(L[~L.same_formula].dz)),
               z_truth_src=L.z_truth_src.value_counts().to_dict(),
               xf=dict(cond_met=int(L.xf_cond.sum()), cond_met_not_moved=int((L.xf_cond & ~L.xf_moved).sum()), xf_moved=int(L.xf_moved.sum())),
               top1_from_pc=int(L.top1_in_pc.sum()), fuse_branch=L.fuse_branch.value_counts().to_dict(),
               promoted=int(L.promoted.sum()), top1_src=L.top1_src.value_counts().to_dict(),
               truth_is_v4_top1=int(L.truth_is_v4_top1.sum()), top1_is_v4_top1=int(L.top1_is_v4_top1.sum()),
               band_by_v4top1={b: int(((L.band == b) & L.truth_is_v4_top1).sum()) for b in ('2', '3', '4-10', '11-25', 'lost')})
    # 式違いで正解が 2-3 位なのに XF が動かさない理由
    d = L[(~L.same_formula) & L.r_c19.isin([2, 3])]
    out['xf_not_fired_reason'] = dict(n=int(len(d)), dz_missing=int(d.dz.isna().sum()), dz_lt1=int((d.dz < 1.0).sum()),
                                      charged=int(d.charged.sum()))
    json.dump(out, open(os.path.join(EV, 'lost.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['arms', 'lost'], required=True)
    a = ap.parse_args()
    stage_arms() if a.stage == 'arms' else stage_lost()
