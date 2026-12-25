"""PROP-113 段 0 (viii)(ii)(vi) の集計 (.venv、CPU)。p113_replay の出力 (分子ごとの正解の順位) を読む。
--stage id  : identity の腕 (lam0・const・base_end) と base の順位の照合 (base の順位 = 保存の submission.csv を p085_score.Ranker で採点した順位、全分子)、
              (ii) c19 の群の地図: 分岐 (gl・ice・fg・none) × 群の大きさ (2 本 / 3 本以上) × 側 (得 = 正解が群の 1 位でない / 害 = 1 位) の分子の数と base の RR
--stage map : 合成 XS の格子 (a_g, a_h, λ, 分岐の組) × 乱数 20 本 → 層ごとの ΔMRR (post、乱数の平均) と SE (MM2-A は兄弟の塊、他は分子の bootstrap 2,000 回、
              乱数 1 本の Δ の SE の平均 = 本物の XS 1 本の SE)。a = 0.75 (0.7 と 0.8 の平均) で D(f) = 0.2 Δ_A + 0.8 Δ_novel 最大の (分岐, λ) を選び、
              a_req (Δ_A の点が 1.96 SE に届く a、80% の検出力の a) を補間で出す。(vi) a = 1.0 で得の側の分子が直る向きに動くか
出力: experiments/evidence/p113-g0pre/{id.json, map.json, map_grid.csv} (集計だけ)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p113_map.py --stage id|map
"""
import argparse, json, os, pickle, sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402
import p113_common as CM  # noqa: E402

OUT_EV = os.path.join(CM.EV, 'p113-g0pre')
NB = 2000
TAG = os.environ.get('P113_TAG', 'map')
NOVEL = ('e180_400', 'rest1172')
W_A = 0.2


def rr(r):
    r = np.asarray(r, float)
    return np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)


def clusters():
    P1 = pd.read_parquet(os.path.join(CM.PR, 'p110/e1_per_molecule.parquet'))
    P1 = P1[P1.panel == 'mm2a']
    return dict(zip(P1.molecule_id.astype(str), P1.cluster))


def boot_idx(groups, n=NB, seed=113):
    """塊の bootstrap の index (塊ごとの和と数の行列で使う)。groups: 分子ごとの塊 id"""
    u, inv = np.unique(np.asarray(groups), return_inverse=True)
    rng = np.random.default_rng(seed)
    return inv, rng.integers(0, len(u), (n, len(u))), len(u)


def boot_mean(d, inv, idx, nu):
    """d: (..., n_mol) → bootstrap 平均 (..., NB)"""
    d = np.atleast_2d(d)
    s = np.stack([np.bincount(inv, weights=x, minlength=nu) for x in d])     # (k, nu)
    c = np.bincount(inv, minlength=nu).astype(float)
    return s[:, idx].sum(-1) / c[idx].sum(-1)     # (k, NB)


def load(spec, tag):
    d = os.path.join(CM.OUT, 'replay', spec, tag)
    R = pd.read_parquet(os.path.join(d, 'ranks.parquet'))
    meta = json.load(open(os.path.join(d, 'meta.json')))
    rec = pickle.load(open(os.path.join(d, 'c19rec.pkl'), 'rb'))
    return R, meta, rec


def stage_id():
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src'))
    t = pd.read_parquet(CM.TRUTH_MM2A)
    T = S85.truth_tables(); T.update({str(m): (k, s) for m, k, s in zip(t.molecule_id, t.key, t.smiles)})
    out, rows = {}, []
    for lay, specs in CM.LAYERS.items():
        for sp in specs:
            R, meta, rec = load(sp, TAG)
            s = CM.spec(sp)
            sub = pd.read_csv(os.path.join(s['root'], s['panel'], 'kroot/kaggle/working/submission.csv'))
            L = {str(m): S85.toks(x) for m, x in zip(sub.molecule_id, sub.smiles)}
            B = R[R.arm == 'base'].set_index('molecule_id')
            Rk = S85.Ranker([(m, L[m]) for m in B.index], T)
            r_sub = {m: (Rk.rank(m, L[m])[0] or 0) for m in B.index}
            n_bad = int(sum(r_sub[m] != B.r_post[m] for m in B.index))
            # (ii) 群の地図
            ks = pickle.load(open(os.path.join(CM.OUT, 'keys', f'{sp}.pkl'), 'rb'))
            for m, (fin, fout, br) in rec['rec'].items():
                side = rec['side'].get(m, 'na')
                kk = ks[m]
                tpos = [i for i, q in enumerate(fout) if kk['K'].get(q) == kk['tk'] and kk['tk'] is not None]
                gsz = 0
                if tpos:
                    from rdkit import Chem
                    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
                    fm = lambda q: (CalcMolFormula(Chem.MolFromSmiles(q)) if Chem.MolFromSmiles(q) is not None else q)
                    f0 = fm(fout[tpos[0]])
                    gsz = sum(fm(q) == f0 for q in fout)
                rows.append(dict(layer=lay, spec=sp, molecule_id=m, branch=br, side=side, gsz=gsz, r_c19=int(B.r_c19.get(m, 0)), r_post=int(B.r_post.get(m, 0))))
            out[sp] = dict(n_mol=meta['n_mol'], identity_post_str=meta['identity'], check=meta['check'], rank_vs_submission_n_diff=n_bad,
                           branches=meta['branches'], side=meta['side'], secs_pre=meta['secs_pre'], secs_arm=meta['secs_arm_mean'])
            print(sp, json.dumps(out[sp], ensure_ascii=False), flush=True)
    G = pd.DataFrame(rows)
    G['rr'] = rr(G.r_post)
    G['gcls'] = np.where(G.gsz >= 3, '3+', np.where(G.gsz == 2, '2', '-'))
    G.to_parquet(os.path.join(CM.OUT, 'c19_groups.parquet'), index=False)
    tab = {}
    for lay, x in G.groupby('layer'):
        t2 = x[x.side != 'na'].groupby(['branch', 'gcls', 'side']).agg(n=('rr', 'size'), rr_mean=('rr', 'mean')).round(3).reset_index()
        tab[lay] = dict(n_mol=int(len(x)), n_in_group=int((x.side != 'na').sum()), side=dict(Counter(x.side)), branch=dict(Counter(x.branch)),
                        rows=t2.to_dict('records'),
                        gain_rr_upper=round(float((1 - x[x.side == 'gain'].rr).sum()), 2))
    out['groups'] = tab
    out['all_identity_ok'] = all(v['rank_vs_submission_n_diff'] == 0 and v['identity_post_str'] and
                                 all(c['n_diff_c19'] == 0 and c['n_diff_post'] == 0 and c['consistent'] for c in v['check'].values())
                                 for k, v in out.items() if k in CM.SPECS_ALL)
    return out


def stage_map():
    cl = clusters()
    per = {}
    for lay, specs in CM.LAYERS.items():
        Rs = []
        for sp in specs:
            R, meta, rec = load(sp, TAG)
            Rs.append(R)
        R = pd.concat(Rs)
        mids = sorted(R[R.arm == 'base'].molecule_id.unique())
        W = R.pivot_table(index='arm', columns='molecule_id', values='r_post', aggfunc='first')[mids]
        base = rr(W.loc['base'].values)
        arms = [a for a in W.index if a.startswith('s_')]
        D = rr(W.loc[arms].values) - base[None, :]
        g = [cl[m] for m in mids] if lay == 'mm2a' else mids
        inv, idx, nu = boot_idx(g)
        bs = boot_mean(D, inv, idx, nu)                   # (n_arm, NB)
        se1 = bs.std(1, ddof=1)
        cfg = pd.DataFrame([CM.parse_arm(a) for a in arms], index=arms)
        cfg['br'] = [a.split('_')[4] for a in arms]
        cfg['d'] = D.mean(1); cfg['se1'] = se1
        cfg['n_touch'] = (np.abs(D) > 1e-12).sum(1)
        A = cfg.groupby(['a_g', 'a_h', 'lam', 'br']).agg(d=('d', 'mean'), d_sd_r=('d', 'std'), se1=('se1', 'mean'), n_touch=('n_touch', 'mean')).reset_index()
        # 乱数の平均 (分子ごと) の CI (地図そのものの不確かさ)
        A['n_mol'] = len(mids)
        per[lay] = A
        print(lay, len(mids), 'arms', len(arms), flush=True)
    M = None
    for lay, A in per.items():
        A = A.rename(columns={c: f'{c}_{lay}' for c in ('d', 'd_sd_r', 'se1', 'n_touch', 'n_mol')})
        M = A if M is None else M.merge(A, on=['a_g', 'a_h', 'lam', 'br'])
    M['d_novel'] = (M['d_e180_400'] * 400 + M['d_rest1172'] * 1172) / 1572
    M['Df'] = W_A * M['d_mm2a'] + (1 - W_A) * M['d_novel']
    M.to_csv(os.path.join(OUT_EV, 'map_grid.csv'), index=False)
    S = M[M.a_g == M.a_h].copy()
    # a = 0.75 の点 (0.7 と 0.8 の平均) で D(f) 最大の (分岐, λ)
    p75 = S[S.a_g.isin([0.7, 0.8])].groupby(['br', 'lam'])[['Df', 'd_mm2a', 'd_novel', 'd_mb32']].mean()
    best = p75.Df.idxmax()
    out = dict(choice=dict(br=best[0], lam=best[1], rule='a = 0.75 (0.7 と 0.8 の平均) で D(f) = 0.2 Δ_A + 0.8 Δ_novel 最大'),
               p75=p75.round(4).reset_index().to_dict('records'))
    C = S[(S.br == best[0]) & (S.lam == best[1])].sort_values('a_g')
    C75 = C[C.a_g.isin([0.7, 0.8])]
    out['touch75'] = {lay: round(float(C75[f'n_touch_{lay}'].mean()), 1) for lay in ('mm2a', 'mb32', 'e180_400', 'rest1172')}
    a, d, se = C.a_g.values, C.d_mm2a.values, C.se1_mm2a.values

    def a_at(k):
        z = d - k * se
        for i in range(1, len(a)):
            if z[i - 1] < 0 <= z[i]:
                return round(float(a[i - 1] + (a[i] - a[i - 1]) * (-z[i - 1]) / (z[i] - z[i - 1])), 3)
        return '>1.0' if z[-1] < 0 else float(a[0])
    out['curve'] = C[['a_g', 'd_mm2a', 'se1_mm2a', 'd_novel', 'd_e180_400', 'd_rest1172', 'd_mb32', 'Df']].round(4).to_dict('records')
    out['a_req'] = dict(p50=a_at(1.96), p80=a_at(1.96 + 0.84), note='p50 = Δ_A の点が 1.96 SE (CI の下端 > 0 の線) に届く a、p80 = 検出力 80% の a。SE = 乱数 1 本の SE の平均')
    # 構造が新しい層の a_req (その層だけで正になる a)
    zn = C.d_novel.values
    out['a_zero_novel'] = next((float(x) for x, v in zip(a, zn) if v > 0), None)
    out['asym'] = M[(M.a_g != M.a_h) & (M.br == best[0]) & (M.lam == best[1])][['a_g', 'a_h', 'd_mm2a', 'd_novel', 'Df']].round(4).to_dict('records')
    # (vi) 向き: a = 1.0 で MM2-A の Δ > 0
    out['direction_a1'] = {f'{b}_l{l}': round(float(v), 4) for (b, l), v in S[S.a_g == 1.0].groupby(['br', 'lam']).d_mm2a.mean().items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    a = ap.parse_args()
    os.makedirs(OUT_EV, exist_ok=True)
    res = dict(id=stage_id, map=stage_map)[a.stage]()
    json.dump(res, open(os.path.join(OUT_EV, f'{a.stage}.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(f'[p113 map] {a.stage} DONE', flush=True)


if __name__ == '__main__':
    main()
