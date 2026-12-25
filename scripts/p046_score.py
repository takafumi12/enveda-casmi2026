"""PROP-046 g-C・g-pc の採点: p046_replay.py の変種を外部 panel の正解で採点し、D(f) で読む (線は p046-prereg で固定)。

採点は p042_score.py と同じ (stereo 除去 + casmi.metric の key で重複除去・25 本、25 位の外は 26 位 = 0 点)。基準 = A+p4+q1q2 (攻めの本線)。
  ΔPO (pool 外、E180) = 0.84 · ΔE180-MH (408) + 0.16 · ΔE180-noMH (1,164)   (test の [M+H]+ あり 84% / なし 16% = np-examples)
  ΔPI (pool 内) = ΔMB116 (116)
  D(f) = f · ΔPO + (1 − f) · ΔPI、f = 0.40 / 0.52 / 0.60。CI は panel ごとに分子を復元抽出 (2,000 回、seed 46)
  線 (g-C・g-pc 共通): identity が通り (MB116 116/116・E180 ≥ 99%)、正解の順位が動いた分子 (E180 全体 + MB116) ≥ 8、
    D(0.40) > 0 かつ D(0.52) ≥ +0.004 → 通過。動いた分子 < 8 → 測定不能。g-pc は τ* = D(0.52) 最大の τ で読み、
    4 点から選ぶ分の手当てとして D(0.52) の 95% CI の下端 > 0 も課す
  参考 (g-C): 算術の天井 = E180-MH で正解が PubChem list (cell 15 の並べ替えの後) の 6-8 位の分子が枠の位置に入ったときの Σ(1/slot − 1/r_now) / 408
出力: experiments/evidence/p046-gC/{gC_pc.json, per_molecule.parquet, table.csv}
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p046_score.py
"""
import json, os, sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import dedupe_candidates, metric_key, rdkit_version_ok  # noqa: E402

REP = os.path.join(ROOT, 'data/processed/p046/replay')
PAN = os.path.join(ROOT, 'data/processed/p033/panels')
EV33 = os.path.join(ROOT, 'experiments/evidence/p033-parts')
OUT = os.path.join(ROOT, 'experiments/evidence/p046-gC')
BASE = 'A+p4+q1q2'
ARMS_C = ['C8a', 'C8b']
TAUS = [0.3, 0.5, 0.7, 0.9]
ARMS_PC = [f'pcT{t}' for t in TAUS] + ['pcAll']
FS = (0.40, 0.52, 0.60)
W_MH = 0.84
LINE_D52, MIN_MOVED = 0.004, 8
SLOTS = {'C8a': ([2, 4, 6, 8, 10, 12, 14, 16], [4, 8, 12, 16, 20, 22, 24, 25]),
         'C8b': ([2, 3, 4, 5, 6, 8, 9, 10], [4, 6, 8, 10, 12, 14, 16, 20])}


def _mk(s):
    try:
        return s, metric_key(s)
    except Exception:
        return s, None


def main():
    assert rdkit_version_ok()
    os.makedirs(OUT, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    meta = {p: json.load(open(os.path.join(REP, p, 'p046_replay_meta.json'))) for p in ('mb116', 'e180_400', 'e180_rest1172')}
    df = pd.concat([pd.read_parquet(os.path.join(REP, p, 'p046_variants.parquet')).assign(src=p) for p in meta])
    dg = pd.concat([pd.read_parquet(os.path.join(REP, p, 'p046_diag.parquet')).assign(src=p) for p in meta]).set_index('molecule_id')
    df = df[~df.variant.str.endswith(':v4')]
    truth = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'truth.parquet')) for p in meta])
    tk = dict(zip(truth.molecule_id, truth.key))
    lists = {}
    for v, s in zip(df.variant + '\t' + df.molecule_id, df.smiles):
        lists[v] = dedupe_candidates([x for x in str(s).split(';') if x and x != 'CCO'], 25)
    uniq = sorted({x for l in lists.values() for x in l})
    with Pool(workers) as P:
        KEY = dict(P.map(_mk, uniq, chunksize=64))
    R = {}
    for vm, l in lists.items():
        v, m = vm.split('\t')
        ks = [KEY[x] for x in l]
        R.setdefault(v, {})[m] = ks.index(tk[m]) + 1 if tk[m] in ks else 26
    # identity (配線): 再生 vs p042 の同名の変種
    idn = {p: meta[p]['identity'] for p in meta}
    id_ok = all(idn['mb116'][v]['n_same'] == idn['mb116'][v]['n'] for v in idn['mb116']) and \
        all(idn[p][v]['frac'] >= 0.99 for p in ('e180_400', 'e180_rest1172') for v in idn[p])
    mids = sorted(tk)
    mh = dg.adducts.str.contains(r'\[M\+H\]\+', regex=True)
    pan = {'MB116': [m for m in mids if m.startswith('mb_')],
           'E180_MH': [m for m in mids if m.startswith('e180_') and mh[m]],
           'E180_noMH': [m for m in mids if m.startswith('e180_') and not mh[m]]}
    assert [len(pan[k]) for k in pan] == [116, 408, 1164], [len(pan[k]) for k in pan]
    rr = lambda r: 1.0 / r if r <= 25 else 0.0
    rows = []
    for m in mids:
        row = dict(molecule_id=m, panel=next(k for k in pan if m in pan[k]), lib_max=float(dg.at[m, 'lib_max']),
                   has_gl=bool(dg.at[m, 'has_gl']), ice_dict=bool(dg.at[m, 'ice_dict']), merged=bool(dg.at[m, 'merged']),
                   aggressive=bool(dg.at[m, 'aggressive']), promoted=bool(dg.at[m, 'promoted']))
        for v in R:
            row[f'r_{v}'] = R[v][m]
        rows.append(row)
    pm = pd.DataFrame(rows).set_index('molecule_id')
    rng = np.random.default_rng(46)
    boot_idx = {k: rng.integers(0, len(v), size=(2000, len(v))) for k, v in pan.items()}

    def arm_stats(arm):
        d = {k: np.array([rr(pm.at[m, f'r_{arm}']) - rr(pm.at[m, f'r_{BASE}']) for m in v]) for k, v in pan.items()}
        dpo = W_MH * d['E180_MH'].mean() + (1 - W_MH) * d['E180_noMH'].mean()
        dpi = d['MB116'].mean()
        bpo = W_MH * d['E180_MH'][boot_idx['E180_MH']].mean(1) + (1 - W_MH) * d['E180_noMH'][boot_idx['E180_noMH']].mean(1)
        bpi = d['MB116'][boot_idx['MB116']].mean(1)
        out = dict(dPO=round(float(dpo), 5), dPI_MB116=round(float(dpi), 5),
                   dE180_MH=round(float(d['E180_MH'].mean()), 5), dE180_noMH=round(float(d['E180_noMH'].mean()), 5))
        for f in FS:
            b = f * bpo + (1 - f) * bpi
            out[f'D{f:.2f}'] = round(float(f * dpo + (1 - f) * dpi), 5)
            out[f'D{f:.2f}_ci'] = [round(float(np.percentile(b, 2.5)), 5), round(float(np.percentile(b, 97.5)), 5)]
        moved = 0
        for k, v in pan.items():
            up = int((d[k] > 0).sum()); dn = int((d[k] < 0).sum())
            ch = int(sum(lists[f'{arm}\t{m}'] != lists[f'{BASE}\t{m}'] for m in v))
            t1 = int(sum(lists[f'{arm}\t{m}'][:1] != lists[f'{BASE}\t{m}'][:1] for m in v))
            out[k] = dict(n=len(v), list_changed=ch, top1_changed=t1, up=up, down=dn,
                          sign_p=float(binomtest(up, up + dn).pvalue) if up + dn else None,
                          mrr_base=round(float(np.mean([rr(pm.at[m, f'r_{BASE}']) for m in v])), 4))
            moved += up + dn
        out['n_moved'] = moved
        out['measurable'] = bool(moved >= MIN_MOVED)
        out['pass_line'] = bool(id_ok and out['measurable'] and out['D0.40'] > 0 and out['D0.52'] >= LINE_D52)
        return out
    res = dict(identity=idn, identity_ok=id_ok, base=BASE, w_mh=W_MH, line=dict(D040='>0', D052=LINE_D52, min_moved=MIN_MOVED))
    res['base_mrr'] = {k: round(float(np.mean([rr(pm.at[m, f'r_{BASE}']) for m in v])), 4) for k, v in pan.items()}
    res['gC'] = {a: arm_stats(a) for a in ARMS_C}
    res['gpc'] = {a: arm_stats(a) for a in ARMS_PC}
    # g-pc: τ ごとの対象分子 (lib_max < τ ∧ GL あり ∧ ICE の dict あり) の数
    for t in TAUS:
        for k, v in pan.items():
            sub = pm.loc[v]
            res['gpc'][f'pcT{t}'][k]['n_target'] = int(((sub.lib_max < t) & sub.has_gl & sub.ice_dict).sum())
    sub = pm.loc[pan['MB116'] + pan['E180_MH'] + pan['E180_noMH']]
    for k, v in pan.items():
        s2 = pm.loc[v]
        res['gpc']['pcAll'][k]['n_target'] = int((s2.has_gl & s2.ice_dict).sum())
    tau_star = max(TAUS, key=lambda t: res['gpc'][f'pcT{t}']['D0.52'])
    st = res['gpc'][f'pcT{tau_star}']
    res['gpc_verdict'] = dict(tau_star=tau_star, pass_line=bool(st['pass_line'] and st['D0.52_ci'][0] > 0))
    res['gC_verdict'] = {a: res['gC'][a]['pass_line'] for a in ARMS_C}
    # g-C の算術の天井 (参考): 正解が cell 15 の後の PubChem list の 6-8 位 (runner の key、routes の A)
    routes = pd.concat([pd.read_parquet(os.path.join(EV33, f'routes_{p}.parquet')) for p in ('e180_400', 'e180_rest1172')])
    routes = routes[routes.variant == 'A'].set_index('molecule_id')
    ceil = {}
    for a, (agg, gen) in SLOTS.items():
        g, n68 = 0.0, 0
        for m in pan['E180_MH']:
            pc = list(routes.at[m, 'pc']); bk = set(routes.at[m, 'base'])
            pcs = [k for k in pc if k not in bk]
            if tk[m] in pcs and 6 <= pcs.index(tk[m]) + 1 <= 8 and pm.at[m, 'merged']:
                n68 += 1
                slot = (agg if pm.at[m, 'aggressive'] else gen)[pcs.index(tk[m])]
                g += max(0.0, 1.0 / slot - rr(pm.at[m, f'r_{BASE}']))
        ceil[a] = dict(n_truth_pc6to8=n68, ceiling_E180_MH=round(g / len(pan['E180_MH']), 5))
    res['gC_arith_ceiling'] = ceil
    pm.reset_index().to_parquet(os.path.join(OUT, 'per_molecule.parquet'), index=False)
    tab = []
    for g_, arms in (('gC', ARMS_C), ('gpc', ARMS_PC)):
        for a in arms:
            s = res[g_][a]
            tab.append(dict(gate=g_, arm=a, dPO=s['dPO'], dPI=s['dPI_MB116'], D040=s['D0.40'], D052=s['D0.52'], D060=s['D0.60'],
                            D052_lo=s['D0.52_ci'][0], D052_hi=s['D0.52_ci'][1], moved=s['n_moved'],
                            mb_up=s['MB116']['up'], mb_down=s['MB116']['down'], mh_up=s['E180_MH']['up'], mh_down=s['E180_MH']['down'],
                            pass_line=s['pass_line']))
    pd.DataFrame(tab).to_csv(os.path.join(OUT, 'table.csv'), index=False)
    json.dump(res, open(os.path.join(OUT, 'gC_pc.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(pd.DataFrame(tab).to_string())
    print(json.dumps({k: res[k] for k in ('identity_ok', 'base_mrr', 'gC_verdict', 'gpc_verdict', 'gC_arith_ceiling')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
