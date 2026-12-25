"""PROP-082 害の確認の採点と読み (.venv = 公式 rdkit 2026.3.3、casmi.metric の key)。規則 experiments/evidence/p082-g0/rules.json。

stage arms: scripts/p082_replay.py の腕 (none / d19 / d19ng) の最終 list の正解の順位 → 層ごとの ΔMRR (paired CI)・触った / 救う / 壊す・
  D(f)・§3.5 の拒否・大きな害の判定・LB の線の通過確率 (SE と帯 ±0.02)・lost90 (PROP-079 再生 2 の 90 分子)・MB116 の正解の MSG 内外。
  集計の関数は scripts/p079_score.py をそのまま使う。none の順位は p076 の r_post と全分子一致を assert。
stage J: J の A v2 の list (PROP-081 の rr) で門つきの判別器の rr (記述)。J-alt MSG 外は p081_model の rr_scores_d と同じ作り
  (門なし・区間 all の rr が PROP-081 の per_molecule の rr_all と一致を assert)、J-np は対の行の B0 で作る。
出力: experiments/evidence/p082-g0/{arms.json,per_molecule_arms.parquet,J.json}
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p082_score.py --stage arms
"""
import argparse, json, math, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import p079_score as S9  # noqa: E402

RP = os.path.join(ROOT, os.environ.get('P082_RP', 'data/processed/p082/replay2'))
P76 = os.path.join(ROOT, 'data/processed/p076/replay')
EV = os.path.join(ROOT, os.environ.get('P082_EV', 'experiments/evidence/p082-g0'))
ASSET = os.path.join(ROOT, 'data/processed/p082/assets')
PANELS = ('e180_400', 'e180_rest1172', 'mb116')
ARMS = tuple(os.environ.get('P082_ARMS', 'd19g,d19,d19ng').split(','))       # d19g = 主 (群の門、rules_addendum.json)・d19 = 最初に登録した対の門・d19ng = 門なし (記述)


def toks(s):
    return [x for x in str(s).split(';') if x and x != 'CCO']


def band_pass(mu, half=0.02):
    """帯 ±0.02 を 95% の幅とした正規 (σ = 0.02/1.96) での型 (ii) の線の通過確率"""
    from math import erf, sqrt
    sd = half / 1.96
    Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    return dict(standard=1 - Phi((0.003 - mu) / sd), relaxed=1 - Phi((-0.003 - mu) / sd))


def stage_arms():
    from concurrent.futures import ProcessPoolExecutor
    from casmi.metric import metric_key, paired_delta_ci, rdkit_version_ok
    assert rdkit_version_ok()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    msg = set(open(os.path.join(ASSET, 'msg_keys.txt')).read().split())
    P = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p076-funnel/per_molecule.parquet'))
    P['molecule_id'] = P.molecule_id.astype(str)
    lost = pd.read_csv(os.path.join(ROOT, 'experiments/evidence/p079-replay/lost_per_molecule.csv'))
    lost90 = set(lost[(lost.same_formula == True) & lost.dz.notna()].molecule_id.astype(str))  # noqa: E712  (= p079 lost.json の dz same n 90)
    assert len(lost90) == 90, len(lost90)
    rows, metas = [], {}
    with ProcessPoolExecutor(workers) as ex:
        for panel in PANELS:
            meta = json.load(open(os.path.join(RP, panel, 'p082_meta.json')))
            metas[panel] = meta
            V = pd.read_parquet(os.path.join(RP, panel, 'p082_variants.parquet'))
            S = {(a, v): dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for (a, v), g in V.groupby(['arm', 'variant'])}
            V76 = pd.read_parquet(os.path.join(P76, panel, 'p076_variants.parquet'))
            post76 = dict(zip(V76[V76.variant == 'post'].molecule_id.astype(str), V76[V76.variant == 'post'].smiles.astype(str)))
            tdir = 'mb116' if panel == 'mb116' else 'e180_all1572'
            T = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', tdir, 'truth.parquet'))
            truth = {str(m): k for m, k in zip(T.molecule_id, T.key)}
            Pp = P[P.panel == panel].set_index('molecule_id')
            mids = list(Pp.index)
            assert all(S[('none', 'post')][m] == post76[m] for m in mids), 'none の post が p076 と違う'
            need = set()
            for arm in ARMS:
                for m in mids:
                    if S[(arm, 'post')][m] != post76[m]:
                        need.update(toks(S[(arm, 'post')][m])); need.update(toks(post76[m]))
            need = sorted(need)
            K = dict(zip(need, ex.map(metric_key, need, chunksize=8)))
            print(f'[p082 score] {panel} keyed {len(K)}', flush=True)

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
            for m in mids:
                r0 = Pp.at[m, 'r_post']
                r0 = None if pd.isna(r0) else int(r0)
                d = dict(panel=panel, molecule_id=m, has_mh=bool(Pp.at[m, 'has_mh']), sib=Pp.at[m, 'sib'], pep=Pp.at[m, 'pep'],
                         nofwd=False, promoted=bool(Pp.at[m, 'promoted']), r_v4_76=Pp.at[m, 'r_v4'], r_none=r0,
                         lost90=m in lost90, truth_in_msg=truth[m] in msg)
                for arm in ARMS:
                    s = S[(arm, 'post')][m]
                    if s == post76[m]:
                        d[f'r_{arm}'], d[f'touched_{arm}'] = r0, False
                    else:
                        ks = keyseq(s)
                        d[f'r_{arm}'] = ks.index(truth[m]) + 1 if truth[m] in ks else None
                        d[f'touched_{arm}'] = ks != keyseq(post76[m])
                    d[f'c19_changed_{arm}'] = S[(arm, 'c19')][m] != S[('none', 'c19')][m]
                rows.append(d)
    R = pd.DataFrame(rows)
    rr = lambda r: 0.0 if r is None or (isinstance(r, float) and math.isnan(r)) else 1.0 / r
    R['rr_none'] = R.r_none.map(rr)
    for arm in ARMS:
        R[f'rr_{arm}'] = R[f'r_{arm}'].map(rr)
        R[f'd_{arm}'] = R[f'rr_{arm}'] - R.rr_none
    R.to_parquet(os.path.join(EV, 'per_molecule_arms.parquet'), index=False)
    res = dict(n_mol={p: int((R.panel == p).sum()) for p in PANELS}, arms={},
               replay_meta={p: {a: dict(secs=m['secs'], vs_p076={k: v['n_diff_vs_p076'] for k, v in m['vs_p076'].items()},
                                        p082_stats=m.get('p082_stats'), p082_lookup=m.get('p082_lookup'), xf_moved=m['xf'].get('n_moved'),
                                        r2_changed=m['r2'].get('n_changed'))
                                for a, m in metas[p]['arms'].items()} for p in PANELS})
    for arm in ARMS:
        ls = S9.layer_stats(R, arm, paired_delta_ci)
        extra = {}
        for name, mask in (('lost90', R.lost90), ('MB116_truth_msg_in', (R.panel == 'mb116') & R.truth_in_msg),
                           ('MB116_truth_msg_out', (R.panel == 'mb116') & ~R.truth_in_msg),
                           ('MB116_nonpep_msg_in', (R.panel == 'mb116') & (R.pep == False) & R.truth_in_msg),  # noqa: E712
                           ('E180_MH_truth_msg_in', R.panel.str.startswith('e180') & R.has_mh & R.truth_in_msg),
                           ('E180_MH_sibless', R.panel.str.startswith('e180') & R.has_mh & (R.sib == False)),  # noqa: E712
                           ('E180_MH_sib', R.panel.str.startswith('e180') & R.has_mh & (R.sib == True))):  # noqa: E712
            sub = R[mask]
            a, b = sub.rr_none.values, sub[f'rr_{arm}'].values
            if len(sub):
                dm, ci = paired_delta_ci(a, b)
            else:
                dm, ci = float('nan'), (float('nan'), float('nan'))
            extra[name] = dict(n_mol=int(len(sub)), base_mrr=float(a.mean()) if len(a) else None, dmrr=dm, ci=list(ci),
                               touched=int(sub[f'touched_{arm}'].sum()), up=int((b > a).sum()), down=int((b < a).sum()),
                               rescue=int(((a < 1) & (b == 1)).sum()), break_=int(((a == 1) & (b < 1)).sum()),
                               r1_after=int((b == 1).sum()))
        D = S9.d_of(R, arm)
        rej = S9.reject(ls)
        big = bool(any(rej.values()) or D['adj']['0.4']['ci'][1] < 0)
        lbc = S9.lb_cost(R, arm)
        res['arms'][arm] = dict(layers=ls, extra=extra, D=D, reject=rej, big_harm=big, lb_cost=lbc,
                                band_pass={str(mu): band_pass(mu) for mu in (0.0, 0.001, 0.002, 0.003)},
                                c19_changed={p: int(R.loc[R.panel == p, f'c19_changed_{arm}'].sum()) for p in PANELS})
    res['verdict'] = {a: dict(rule='rules.json harm_rule', big_harm=res['arms'][a]['big_harm'], reject=res['arms'][a]['reject'],
                              D040=res['arms'][a]['D']['adj']['0.4']) for a in ARMS}
    res['verdict']['main_arm'] = 'd19g (rules_addendum.json)'
    json.dump(res, open(os.path.join(EV, 'arms.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    for arm, x in res['arms'].items():
        print(f'--- {arm} D(f)', {f: round(v['d'], 4) for f, v in x['D']['adj'].items()}, 'ci0.4', x['D']['adj']['0.4'].get('ci'),
              'reject', x['reject'], 'big_harm', x['big_harm'], 'c19_changed', x['c19_changed'])
        for L, s in list(x['layers'].items()) + list(x['extra'].items()):
            print(f'   {L:22s} n {s["n_mol"]:5d} d {s["dmrr"]:+.4f} [{s["ci"][0]:+.4f},{s["ci"][1]:+.4f}] touched {s["touched"]} '
                  f'up {s["up"]} down {s["down"]} rescue {s["rescue"]} break {s["break_"]}')
    print(json.dumps(res['verdict'], ensure_ascii=False, default=str))


def stage_J():
    import lightgbm as lgb
    from casmi.metric import metric_key, paired_delta_ci, rdkit_version_ok
    from concurrent.futures import ProcessPoolExecutor
    from p075_read import Scores, half, rr_of
    from p081_model import rr_scores_d
    from p082_feat import logits
    assert rdkit_version_ok()
    man = json.load(open(os.path.join(ASSET, 'manifest.json')))
    anti, sym, k_b0 = man['disc']['anti'], man['disc']['sym'], man['disc']['k_b0']
    B = lgb.Booster(model_file=os.path.join(ASSET, 'p082_disc.txt'))
    msg = set(open(os.path.join(ASSET, 'msg_keys.txt')).read().split())
    J = pd.read_parquet(os.path.join(ROOT, 'data/processed/p081/feat/J.parquet'))
    J = J[J.ctx == 'rr'].copy()
    J['L'] = logits(B, J.to_dict('records'), anti, sym)
    c = pd.read_parquet(os.path.join(ROOT, 'data/processed/p003/cand_table.parquet'))
    c = c[c.in_rerank].sort_values(['qid', 'a_pos'])
    smis = sorted(set(J.a) | set(J.b))
    with ProcessPoolExecutor(int(os.environ.get('CASMI_MAX_WORKERS', '8'))) as ex:
        km = dict(zip(smis, ex.map(metric_key, smis, chunksize=16)))
    inm = {s: (k in msg) if k else True for s, k in km.items()}          # key が作れない候補は門を閉じる
    lists = {}
    for qid, g in c.groupby('qid'):
        lists[qid] = {'smis': g.smiles.tolist(), 'base': g.a_score.astype(float).tolist(), 'forms': g.formula.tolist(),
                      'truth': g.is_truth.tolist()}
    res = {}
    # J-alt MSG 外 (PROP-081 と同じ B0 の作り)
    cs = pd.read_parquet(os.path.join(ROOT, 'data/processed/p075/diag/cand_spec.parquet'))
    sc = Scores(cs)
    layer = cs.groupby('mid').layer.first()
    p81 = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p081-gate/per_molecule.parquet'))
    for lay in ('J-alt_msg_out', 'J-np_msg_out', 'J-np_msg_in'):
        R_ = J[J.layer == lay]
        Lp = {m: {(a, b): (L, pp) for a, b, L, pp in zip(g.a, g.b, g.L, g.s_pp)} for m, g in R_.groupby('mid')}
        Lg = {m: {k: v for k, v in d.items() if not inm[k[0]] and not inm[k[1]]} for m, d in Lp.items()}
        pre0 = 'J-alt' if lay.startswith('J-alt') else 'J-np'

        def group_gate(m):              # 群の門: 群の候補 (list の同じ式) に MSG の key が 1 つでもあれば、その群の対は全部使わない
            lst = lists[f'{pre0}:{m}']
            f_of = dict(zip(lst['smis'], lst['forms']))
            bad = {f_of[s_] for s_ in f_of if s_ in inm and inm[s_]}   # key は対の行にある候補 (= covered) だけで作っている
            return {k: v for k, v in Lp.get(m, {}).items() if f_of.get(k[0]) not in bad}
        pre = 'J-alt' if lay.startswith('J-alt') else 'J-np'
        if lay == 'J-alt_msg_out':
            mids = [q.split(':', 1)[1] for q in lists if q.startswith('J-alt:') and q.split(':', 1)[1] in sc.spec
                    and layer.get(q.split(':', 1)[1]) == lay]
            b0of = lambda m, lst: dict(zip(lst['smis'], sc.get('B0', m, lst['smis'])))
        else:
            mids = sorted(set(R_.mid))
            bm = {}
            for m, a, b, x, y in zip(R_.mid, R_.a, R_.b, R_.B0a, R_.B0b):
                bm.setdefault(m, {})[a] = x; bm[m][b] = y
            b0of = lambda m, lst: {s: bm[m].get(s, np.nan) for s in lst['smis']}
        out = {'none': {}, 'ng': {}, 'gate': {}, 'gateg': {}}
        n_pairs = dict(all=0, gated_in=0, group_gated_in=0)
        for m in mids:
            lst = lists[f'{pre}:{m}']
            b0 = b0of(m, lst)
            LG = group_gate(m)
            n_pairs['group_gated_in'] += len(LG)
            for arm, L in (('none', None), ('ng', Lp.get(m, {})), ('gate', Lg.get(m, {})), ('gateg', LG)):
                reg = None if arm == 'none' else (-9.0, 9.0)
                g = rr_scores_d(lst, b0, L or {}, k_b0, reg)
                out[arm][m] = rr_of(lst, {k: v for k, v in g.items() if np.isfinite(v)}, 1.0)
            n_pairs['all'] += len(Lp.get(m, {})); n_pairs['gated_in'] += len(Lg.get(m, {}))
        if lay == 'J-alt_msg_out':
            assert len(mids) == 540
            ref = p81.rr_all.reindex(mids).dropna()                 # p081 の per_molecule は対の表の 378 分子だけ
            assert len(ref) > 300 and np.allclose(ref.to_numpy(), pd.Series(out['ng']).reindex(ref.index).to_numpy(), atol=1e-12), \
                '門なしの rr が PROP-081 とずれる'
            blk_check = int(len(ref))
        base = np.array([out['none'][m] for m in mids])
        blk = {'n_mol': len(mids), 'pairs': n_pairs, 'base_mrr': float(base.mean())}
        if lay == 'J-alt_msg_out':
            blk['check_ng_equals_p081_rr_all_mols'] = blk_check
        for arm in ('ng', 'gate', 'gateg'):
            v = np.array([out[arm][m] for m in mids])
            dm, ci = paired_delta_ci(base, v)
            blk[arm] = dict(d=dm, ci=list(ci), up=int((v > base).sum()), down=int((v < base).sum()))
            if lay == 'J-alt_msg_out':
                for h in ('select', 'read'):
                    idx = [i for i, m in enumerate(mids) if half(m) == h]
                    dm2, ci2 = paired_delta_ci(base[idx], v[idx])
                    blk[arm][h] = dict(d=dm2, ci=list(ci2))
        res[lay] = blk
        print(lay, json.dumps(blk, ensure_ascii=False, default=float), flush=True)
    res['cand_in_msg_frac'] = float(np.mean(list(inm.values())))
    json.dump(res, open(os.path.join(EV, 'J.json'), 'w'), indent=1, ensure_ascii=False, default=float)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['arms', 'J'], required=True)
    a = ap.parse_args()
    stage_arms() if a.stage == 'arms' else stage_J()
