"""PROP-106 §8 の記述 (読むだけ): L4 の 4 分子で、engine 1 の ranker が 1 位の異性体を正解より上に置く寄与を特徴の群ごとに分ける。

ranker = p2nodv_s11 (δ′4 の ranker、141 列) と p2s11 (測る版、160 列)、eval 行 = p2/rows_fn_s11 (D7 は測る版 s11)。
寄与 = LightGBM の pred_contrib (top_feats の値は (上, 正解) の特徴の値) (SHAP、booster 4 本の平均) の (1 位の異性体 − 正解)。対照 = MB32 で正解が 1 位かつ 2 位が同じ組成の分子の (2 位の異性体 − 正解)。
出力: experiments/evidence/p106-g0/shap_l4.json (群ごとの和と上位の特徴だけ。分子 id・SMILES は出さない)
usage: CASMI_MAX_WORKERS=8 CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p106_shap.py
"""
import json, os, pickle, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p106_e1 as E  # noqa: E402


TIE5 = {'mass_ppm_rank': 'mass_ppm', 'sf_rank': 'sf_int', 'lib_max_rank': 'lib_max', 'fr_rank': 'fr_int', 'ap_rank': 'ap'}
MASS = TSID = None


def grp(f):
    if '__' in f:
        return f.split('__')[0]
    for p, g in (('lib', 'lib'), ('ap', 'analog'), ('best_tan', 'analog'), ('top_tan', 'analog'), ('mean_tan', 'analog'), ('top_sim', 'analog'),
                 ('n_analog', 'analog'), ('tan_zero', 'analog'), ('a1', 'analog'), ('fz', 'fz_Q'), ('fp_', 'fp_Q'), ('el_', 'formula'),
                 ('formula', 'formula'), ('n_formula', 'formula'), ('mass', 'formula'), ('fr_', 'frag'), ('sf_', 'frag'), ('xs_', 'xs'),
                 ('gen', 'gen'), ('is_gen', 'gen'), ('n_gen', 'gen'), ('agree', 'agree'), ('n_heavy', 'size'), ('fp_bits', 'size')):
        if f.startswith(p):
            return g
    return 'query'


def contrib(rk, X):
    import lightgbm as lgb
    B = [lgb.Booster(model_str=s) for s in rk['boosters']]
    return np.mean([b.predict(X, pred_contrib=True, num_threads=E.NTH) for b in B], 0)[:, :-1]


def main():
    import p105_score as SC
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    T = SC.truth()
    L4, G2, MB32, _, _ = E.l4_g2()
    P = E.pop1()
    global MASS, TSID
    import pandas as pd
    pm = pd.read_parquet(os.path.join(E.PR, 'p103/s2/tables_v1/pool/pool_meta.parquet'), columns=['pid', 'mass', 'train_sid'])
    assert (pm.pid.values == np.arange(len(pm))).all()
    MASS, TSID = pm.mass.values.astype(np.float64), pm.train_sid.values
    rec, pos = E.load_eval(os.path.join(E.P2K.rows_dir('p2s11'), 'eval', 'mb116'))
    RK = {'nodv_s11': pickle.load(open(os.path.join(E.PR, 'p103/s3/nodv/rankers/p2nodv_s11.pkl'), 'rb')),
          'p2s11': pickle.load(open(os.path.join(E.P2, 'rankers', 'p2s11.pkl'), 'rb'))}
    out = dict(note='寄与 = SHAP (booster 平均) の 上の候補 − 正解、点の単位 (生の点)。z ではない', arms={})
    for a, rk in RK.items():
        ci = [pos[f] for f in rk['features']]
        G = sorted({grp(f) for f in rk['features']})
        rows = {'L4': [], 'ctrl': []}
        for m in MB32:
            r = rec[m]
            X = np.ascontiguousarray(r['M'][:, ci], dtype=np.float32)
            sc = np.mean([__import__('lightgbm').Booster(model_str=s).predict(X, num_threads=E.NTH) for s in rk['boosters']], 0)
            L = E.order(sc, r, P)
            Rk = E.S85.Ranker([(m, L['smis'])], T)
            t = Rk.rank(m, L['smis'], n=60)[0]
            if t is None:
                continue
            kidx = {}
            for i, k in enumerate(r['key']):
                kidx.setdefault(k, i)
            if m in L4 and t > 1:
                hi, ti, kind = kidx[L['keys'][0]], kidx[L['keys'][t - 1]], 'L4'
                same = L['forms'][0] == L['forms'][t - 1] if L.get('forms') else None
            elif t == 1 and len(L['keys']) > 1 and L.get('forms') and L['forms'][1] == L['forms'][0]:
                hi, ti, kind, same = kidx[L['keys'][1]], kidx[L['keys'][0]], 'ctrl', True
            else:
                continue
            C = contrib(rk, X[[hi, ti]])
            d = C[0] - C[1]
            # 同点の割り方の 5 列: 元の量が同じ (mass は float64 で 1e-6 Da 以内、他は M で完全一致) なら値を入れ替えて点を出し直す
            sw, Xs, Xm = {}, X.copy(), X.copy()
            for c, u in TIE5.items():
                if c not in rk['features']:
                    continue
                j = rk['features'].index(c)
                if c == 'mass_ppm_rank':
                    eq = r['pid'][hi] >= 0 and r['pid'][ti] >= 0 and abs(MASS[r['pid'][hi]] - MASS[r['pid'][ti]]) < 1e-6
                else:
                    eq = r['M'][hi, pos[u]] == r['M'][ti, pos[u]]
                sw[c] = bool(eq)
                if eq:
                    Xs[hi, j], Xs[ti, j] = X[ti, j], X[hi, j]
                    Xm[hi, j] = Xm[ti, j] = (X[hi, j] + X[ti, j]) / 2   # 中点 = 中立化の近似
            sc2 = np.mean([__import__('lightgbm').Booster(model_str=s_).predict(Xs[[hi, ti]], num_threads=E.NTH) for s_ in rk['boosters']], 0)
            e1r = {}
            for nm, XX in (('swap', Xs), ('mid', Xm)):   # e1 の順 (z + 0.15·pop、order_list) で正解の順位を数え直す (考察レビュー C3)
                s3 = sc.copy(); s3[[hi, ti]] = np.mean([__import__('lightgbm').Booster(model_str=s_).predict(XX[[hi, ti]], num_threads=E.NTH) for s_ in rk['boosters']], 0)
                L3 = E.order(s3, r, P); e1r[nm] = Rk.rank(m, L3['smis'], n=60)[0]
            oth = np.delete(sc, [hi, ti]).max() if len(sc) > 2 else -np.inf
            tr = lambda i: None if r['pid'][i] < 0 else bool(TSID[r['pid'][i]] >= 0)
            row = dict(rank_truth=int(t), same_formula=same, raw_gap=float(sc[hi] - sc[ti]),
                       tie5_shap=round(float(sum(d[rk['features'].index(c)] for c in TIE5 if c in rk['features'])), 4),
                       tie5_equal=sw, raw_gap_tie_swapped=float(sc2[0] - sc2[1]),
                       truth_beats_all_others_after_swap=bool(sc2[1] > max(sc2[0], oth)),
                       in_train_upper=tr(hi), in_train_truth=tr(ti), e1_rank_swap=e1r['swap'], e1_rank_mid=e1r['mid'],
                       groups={g: round(float(sum(d[j] for j, f in enumerate(rk['features']) if grp(f) == g)), 4) for g in G},
                       top_feats=[(rk['features'][j], round(float(d[j]), 4), round(float(X[hi, j]), 4), round(float(X[ti, j]), 4))
                                  for j in np.argsort(-np.abs(d))[:6]])
            rows[kind].append(row)
        summ = {}
        for kind, rs in rows.items():
            if rs:
                summ[kind] = dict(n=len(rs), tie5_shap=[x['tie5_shap'] for x in rs], raw_gap=[round(x['raw_gap'], 3) for x in rs],
                                  e1_rank=[x['rank_truth'] for x in rs], e1_rank_swap=[x['e1_rank_swap'] for x in rs], e1_rank_mid=[x['e1_rank_mid'] for x in rs],
                                  n_gap_sign_flips_after_swap=int(sum(x['raw_gap_tie_swapped'] < 0 for x in rs)),
                                  n_upper_in_train=int(sum(bool(x['in_train_upper']) for x in rs)), n_truth_in_train=int(sum(bool(x['in_train_truth']) for x in rs)), mean_groups={g: round(float(np.mean([x['groups'][g] for x in rs])), 4) for g in G},
                                  n_pos_groups={g: int(sum(x['groups'][g] > 0 for x in rs)) for g in G})
        out['arms'][a] = dict(L4=rows['L4'], ctrl=[{k: x[k] for k in ('e1_rank_swap', 'e1_rank_mid', 'raw_gap', 'raw_gap_tie_swapped', 'tie5_shap', 'tie5_equal', 'in_train_upper', 'in_train_truth')} for x in rows['ctrl']], ctrl_summary=summ.get('ctrl'), L4_summary=summ.get('L4'))
        print(a, json.dumps(summ, ensure_ascii=False)[:1500], flush=True)
    os.makedirs(os.path.join(ROOT, 'experiments/evidence/p106-g0'), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p106-g0/shap_l4.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
