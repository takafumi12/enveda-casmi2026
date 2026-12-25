"""PROP-083 gate 0 の採点と読み (.venv = 公式 rdkit 2026.3.3、casmi.metric の key)。規則 experiments/evidence/p083-prereg/rules.json。

腕 (n6 = 本線 / n12 / n20 / n30 / n20c) × 層 (E180_T2・E180・E180_MH・E180_noMH・E180_sibless・E180_e1out・MB116・MB116_nonpep) で
  届き方 reach_gen (生成物に正解の key) → in60 / in25 (engine 1 の list) → 最終 (stereo 除去後) の順位・MRR・1 位、
  ΔMRR (paired CI)・触った / 救う / 壊す・D(f)・選ぶ側 / 読む側・§3.5 の拒否・壁・費用。
  key は正解と同じ分子式 (中性化した CalcMolFormula) の文字列だけに付ける (式が違えば一致しえない)。n6 の最終の順位は p076 の r_post と全分子一致を assert。
出力: experiments/evidence/p083-g0/{g0.json,per_molecule.parquet}
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p083_score.py
"""
import hashlib, json, math, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import p079_score as S79  # noqa: E402
from p083_replay import load_engine, PANELS, OUT  # noqa: E402

EV = os.path.join(ROOT, 'experiments/evidence/p083-g0')
ARMS = ('n6', 'n12', 'n20', 'n30', 'n20c')
GRID = ('n6', 'n12', 'n20', 'n30')
LAYERS = ('E180_T2', 'E180', 'E180_MH', 'E180_noMH', 'E180_sibless', 'E180_e1out', 'MB116', 'MB116_nonpep')
HIDDEN_P071_H = 4.71          # p071 の hidden (PROP-071 §6、待ち行列込みの上限)
E1_HIDDEN_MIN = 4.0 * 400 / 60  # engine 1 の hidden: commit 12 分子 48 s → 4 s/分子 × ~400 分子 [計]


def half(m):
    return 'sel' if int(hashlib.md5(('p083:' + m).encode()).hexdigest()[:12], 16) / 16 ** 12 < 0.5 else 'read'


def toks(s):
    return [x for x in str(s).split(';') if x and x != 'CCO']


_FORM = {}


def neu_formula(s):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from rdkit.Chem.MolStandardize import rdMolStandardize
    try:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None
        return CalcMolFormula(rdMolStandardize.Uncharger().uncharge(m))
    except Exception:
        return None


def mask(R, L):
    e = R.panel.str.startswith('e180')
    return {'E180_T2': e & R.t2, 'E180': e, 'E180_MH': e & R.has_mh, 'E180_noMH': e & ~R.has_mh, 'E180_sibless': e & (R.sib == False),
            'E180_e1out': e & ~R.e1_win, 'MB116': R.panel == 'mb116', 'MB116_nonpep': (R.panel == 'mb116') & (R.pep == False)}[L]


def layer_table(R, arm, paired_delta_ci):
    out = {}
    for L in LAYERS:
        sub = R[mask(R, L)]
        a, b = sub.rr_none.values, sub[f'rr_{arm}'].values
        dm, ci = paired_delta_ci(a, b) if arm != 'n6' else (0.0, (0.0, 0.0))
        out[L] = dict(n_mol=int(len(sub)), reach_gen=int(sub[f'gen_{arm}'].sum()), in60=int(sub[f'in60_{arm}'].sum()),
                      in25=int(sub[f'in25_{arm}'].sum()), top1=int((sub[f'r_{arm}'] == 1).sum()), mrr=float(b.mean()),
                      dmrr=dm, ci=list(ci), touched=int(sub[f'touched_{arm}'].sum()), up=int((b > a).sum()), down=int((b < a).sum()),
                      rescue=int(((a < 1) & (b == 1)).sum()), break_=int(((a == 1) & (b < 1)).sum()),
                      gen_top1=int(((sub[f'r_{arm}'] == 1) & sub[f'gen_{arm}']).sum()),
                      n_gen_med=float(sub[f'ngen_{arm}'].median()), cap_hit=int(sub[f'cap_{arm}'].sum()),
                      samegen=int(sub[f'samegen_{arm}'].sum()), noise_touched=int((sub[f'samegen_{arm}'] & sub[f'touched_{arm}']).sum()))
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor
    from casmi.metric import metric_key, paired_delta_ci, rdkit_version_ok
    assert rdkit_version_ok()
    os.makedirs(EV, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    P = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p076-funnel/per_molecule.parquet'))
    P['molecule_id'] = P.molecule_id.astype(str)
    T2 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p073/targets.parquet'))
    t2 = set(T2[T2.set == 'T2'].molecule_id.astype(str))
    rows, cost, rmeta = [], {}, {}
    caps = {'n6': 150, 'n12': 300, 'n20': 500, 'n30': 750, 'n20c': 150}
    with ProcessPoolExecutor(workers) as ex:
        for panel in PANELS:
            res, emeta = load_engine(panel)
            meta = json.load(open(os.path.join(OUT, 'replay', panel, 'p083_meta.json')))
            noise = set(meta['id_noise'])
            rmeta[panel] = {a: dict(secs=m['secs'], merge=m['merge'], diff_vs_p076=m['diff_vs_p076'], diff_out=m['diff_vs_p076_outside_noise'], gl2_missing_cand=m['gl2_missing_cand'],
                                    xf_moved=m['xf'].get('n_moved'), r2_changed=m['r2'].get('n_changed')) for a, m in meta['arms'].items()}
            rmeta[panel]['n_added'] = meta['n_added']
            V = pd.read_parquet(os.path.join(OUT, 'replay', panel, 'p083_variants.parquet'))
            Sv = {(a, v): dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for (a, v), g in V.groupby(['arm', 'variant'])}
            tdir = 'mb116' if panel == 'mb116' else 'e180_all1572'
            T = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', tdir, 'truth.parquet'))
            truth = {str(m): k for m, k in zip(T.molecule_id, T.key)}
            tsmi = {str(m): s for m, s in zip(T.molecule_id, T.smiles)}
            Pp = P[P.panel == panel].set_index('molecule_id')
            mids = list(Pp.index)
            # 正解と同じ中性の分子式の文字列だけ key を付ける
            strs = set()
            for arm in ARMS:
                for m in mids:
                    strs.update(g[0] for g in res[arm][m]['gen']); strs.update(res[arm][m]['smis'])
                    strs.update(toks(Sv[(arm, 'post')][m]))
            strs = sorted(strs | set(tsmi[m] for m in mids))
            F = dict(zip(strs, ex.map(neu_formula, strs, chunksize=256)))
            tfs = {F[tsmi[m]] for m in mids}
            postk = {x for arm in ARMS for m in mids for x in toks(Sv[(arm, 'post')][m])}     # 最終 list は全部 key (dedupe を公式どおりに)
            need = sorted({s for s in strs if F[s] is not None and F[s] in tfs} | postk)
            K = dict(zip(need, ex.map(metric_key, need, chunksize=16)))
            print(f'[p083 score] {panel} strings {len(strs)} keyed {len(need)}', flush=True)

            def kseq(ss, tf, n=25):
                seen, out = set(), []
                for x in ss:
                    k = K[x] if x in K else ('~' + x)      # key の無い文字列 = 正解と式が違う (engine の list は score_key で重複除去済み)
                    if k is None or k in seen:
                        continue
                    seen.add(k); out.append(k)
                    if len(out) == n:
                        break
                return out
            post6 = Sv[('n6', 'post')]
            for m in mids:
                tf, tk = F[tsmi[m]], truth[m]
                d = dict(panel=panel, molecule_id=m, has_mh=bool(Pp.at[m, 'has_mh']), sib=Pp.at[m, 'sib'], pep=Pp.at[m, 'pep'],
                         e1_win=bool(Pp.at[m, 'e1_win']), t2=m in t2, half=half(m), nofwd=False)
                r76 = Pp.at[m, 'r_post']; r76 = None if pd.isna(r76) else int(r76)
                ks6 = kseq(toks(post6[m]), tf)
                for arm in ARMS:
                    e = res[arm][m]
                    d[f'gen_{arm}'] = any(K.get(g[0]) == tk for g in e['gen'])
                    d[f'ngen_{arm}'] = len(e['gen'])
                    d[f'cap_{arm}'] = len(e['gen']) >= caps[arm]
                    k60 = kseq(e['smis'], tf, 60)
                    d[f'in60_{arm}'] = tk in k60
                    d[f'in25_{arm}'] = tk in k60[:25]
                    d[f't_{arm}'] = e['t']
                    ks = kseq(toks(Sv[(arm, 'post')][m]), tf)
                    d[f'r_{arm}'] = ks.index(tk) + 1 if tk in ks else None
                    d[f'touched_{arm}'] = ks != ks6
                d['id_noise'] = m in noise
                assert d['r_n6'] == r76 or m in noise, (m, d['r_n6'], r76)     # rules_amend_1
                g6 = {g[1] for g in res['n6'][m]['gen']}
                for arm in ARMS:
                    d[f'samegen_{arm}'] = {g[1] for g in res[arm][m]['gen']} == g6
                rows.append(d)
            cost[panel] = {arm: dict(t_sum=float(sum(res[arm][m]['t'] for m in mids)), n_gen=int(sum(len(res[arm][m]['gen']) for m in mids)),
                                     cap_hit=int(sum(len(res[arm][m]['gen']) >= caps[arm] for m in mids))) for arm in ARMS}
            c = json.load(open(os.path.join(OUT, 'cands', panel, 'cands_meta.json')))
            for arm in ARMS:
                cost[panel][arm]['ice_gl_cand'] = c['per_arm'][arm]['cand']
    R = pd.DataFrame(rows)
    rr = lambda r: 0.0 if r is None or (isinstance(r, float) and math.isnan(r)) else 1.0 / r
    R['rr_none'] = R.r_n6.map(rr)
    for arm in ARMS:
        R[f'rr_{arm}'] = R[f'r_{arm}'].map(rr)
        R[f'd_{arm}'] = R[f'rr_{arm}'] - R.rr_none
    R.to_parquet(os.path.join(EV, 'per_molecule.parquet'), index=False)
    # 費用: engine 1 の時間の比 (3 panel の合計) → hidden の見積もり
    tot = {arm: sum(cost[p][arm]['t_sum'] for p in PANELS) for arm in ARMS}
    cand = {arm: sum(cost[p][arm]['ice_gl_cand'] for p in PANELS) for arm in ARMS}
    hid = {arm: dict(ratio_e1=tot[arm] / tot['n6'], ratio_ice_gl_cand=cand[arm] / cand['n6'],
                     hidden_h=HIDDEN_P071_H + (tot[arm] / tot['n6'] - 1) * E1_HIDDEN_MIN / 60) for arm in ARMS}
    out = dict(rules_sha256=open(os.path.join(ROOT, 'experiments/evidence/p083-prereg/sha256.txt')).read().split()[0],
               n_mol={p: int((R.panel == p).sum()) for p in PANELS}, replay_meta=rmeta, cost=cost, hidden=hid, arms={})
    for arm in ARMS:
        a = dict(layers=layer_table(R, arm, paired_delta_ci))
        if arm != 'n6':
            a.update(D=S79.d_of(R, arm), reject=S79.reject(S79.layer_stats(R, arm, paired_delta_ci)), lb_cost=S79.lb_cost(R, arm),
                     sel=dict(D=S79.d_of(R[R.half == 'sel'], arm)), read=dict(D=S79.d_of(R[R.half == 'read'], arm),
                                                                           layers=layer_table(R[R.half == 'read'], arm, paired_delta_ci)))
        out['arms'][arm] = a
    grid = [g for g in GRID if hid[g]['hidden_h'] <= 8.0]
    best, vals = S79.choose(R, grid, 'n6')
    sel = dict(grid=grid, select_values=vals, selected=best)
    if best != 'n6':
        s_ = out['arms'][best]['sel']['D']['adj']['0.4']['d']; r_ = out['arms'][best]['read']['D']['adj']['0.4']['d']
        use = 'full' if np.sign(s_) != np.sign(r_) else 'read'
        Dr = (out['arms'][best]['D'] if use == 'full' else out['arms'][best]['read']['D'])['adj']
        sel.update(reading_source=use, D_read={f: Dr[f]['d'] for f in Dr}, reject=out['arms'][best]['reject'])
        sel['lb_candidate'] = bool(all(Dr[f]['d'] >= 0 for f in Dr) and not any(out['arms'][best]['reject'].values()))
    else:
        sel['lb_candidate'] = False
    # 壁: 腕で T2 の reach_gen が上がるのに T2 の 1 位が増えない
    L6 = out['arms']['n6']['layers']['E180_T2']
    wall = {}
    for arm in ([best] if best != 'n6' else ['n12', 'n20', 'n30']):
        La = out['arms'][arm]['layers']['E180_T2']
        wall[arm] = dict(reach_gen=(L6['reach_gen'], La['reach_gen']), in60=(L6['in60'], La['in60']), in25=(L6['in25'], La['in25']),
                         top1=(L6['top1'], La['top1']), wall=bool(La['reach_gen'] > L6['reach_gen'] and La['top1'] <= L6['top1']))
    sel['wall'] = wall
    out['selection'] = sel
    json.dump(out, open(os.path.join(EV, 'g0.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(dict(selection=sel, hidden=hid), ensure_ascii=False, indent=1, default=str))
    for arm in ARMS:
        a = out['arms'][arm]
        print(f'--- {arm}', {f: round(v['d'], 4) for f, v in a['D']['adj'].items()} if 'D' in a else '', a.get('reject', ''))
        for L, s in a['layers'].items():
            print(f'   {L:13s} n {s["n_mol"]:5d} gen {s["reach_gen"]:4d} in60 {s["in60"]:4d} in25 {s["in25"]:4d} top1 {s["top1"]:4d} mrr {s["mrr"]:.4f} '
                  f'd {s["dmrr"]:+.4f} [{s["ci"][0]:+.4f},{s["ci"][1]:+.4f}] touched {s["touched"]} up {s["up"]} down {s["down"]} '
                  f'rescue {s["rescue"]} break {s["break_"]} cap {s["cap_hit"]} noise {s["noise_touched"]}/{s["samegen"]}')


if __name__ == '__main__':
    main()
