"""PROP-096 段 2: (a) の損の仕組み (CPU、.venv)。E180 で腕 Q の最終の 25 本から正解が落ちた分子・入った分子と、全 E180 MH の分子の
段ごとの正解の順位 (枠の生の 25 本 → c15 (cell 19 の GL/ICE による枠の並べ替え) → v4 (cell 23 の merge・昇格) → post) と、
merge の分岐 (gentle / aggressive / 昇格)・rel・S・合意を腕ごとに再現し、正解を押し出した候補の出どころ (枠 / base = engine 1 の list) を数える。
入力: data/processed/p096/replay/{replay,cands}/<panel>/、data/processed/p097/inputs/<panel>.pkl (BASE・腕 none の PC)、
data/processed/p086/e2p84/e2k25/<panel>/p086_agree.json、data/processed/p096/s2_per_molecule.parquet。
出力: experiments/evidence/p096-s2/mech.json (集計)、data/processed/p096/s2_mech_per_mol.parquet (git 外)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p096_s2_mech.py
"""
import json, os, pickle, sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
RP = os.path.join(MAIN, 'processed/p096/replay')
EV = os.path.join(ROOT, 'experiments/evidence/p096-s2')
REL = {'none': 150.0, 'Q': 146.4936}
REL_TH = {'none': 600.0, 'Q': 609.5675}
S_TAU, POP_TAU, LIB_TAU = 6.0, 5.0, 0.9
SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]


def main():
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    kc = {}

    def key(s):
        if s not in kc:
            kc[s] = metric_key(s)
        return kc[s]

    def toks(s):
        return [x for x in str(s).split(';') if x and x != 'CCO']

    def rank(L, tk):
        seen = []
        for s in L:
            k = key(s)
            if k and k not in seen:
                seen.append(k)
                if k == tk:
                    return len(seen)
        return None
    R = pd.read_parquet(os.path.join(MAIN, 'processed/p096/s2_per_molecule.parquet'))
    tt = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels/e180_all1572/truth.parquet'))
    TK = dict(zip(tt.molecule_id.astype(str), tt.key))
    rows = []
    for panel in ('e180_400', 'e180_rest1172'):
        V = pd.read_parquet(os.path.join(RP, 'replay', panel, 'p096_variants.parquet'))
        S = {(a, v): dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for (a, v), g in V.groupby(['arm', 'variant'])}
        I = pickle.load(open(os.path.join(MAIN, 'processed/p097/inputs', f'{panel}.pkl'), 'rb'))
        PC = {'none': I['PC'], 'Q': json.load(open(os.path.join(RP, 'cands', panel, 'pc_abq.json')))}
        AG = json.load(open(os.path.join(MAIN, 'processed/p086/e2p84/e2k25', panel, 'p086_agree.json')))
        sub = R[(R.panel == panel) & R.has_mh]
        for r in sub.itertuples():
            m = r.molecule_id
            tk = TK[m]
            base = I['BASE'][m]
            row = dict(panel=panel, molecule_id=m, rr_none=r.rr_none, rr_Q=r.rr_Q, lib_max=float(base[2]),
                       lost=bool(r.rec_none > 0 and r.rec_Q == 0), gained=bool(r.rec_none == 0 and r.rec_Q > 0),
                       truth_in_base=rank(base[0][:60], tk))
            for a in ('none', 'Q'):
                p = PC[a].get(m) or {}
                rel = ((p['fz_top'] if p.get('fz_top') is not None else p['pc_fz'][0]) - p['best_pool_fz']
                       if p.get('pc') and np.isfinite(p['best_pool_fz']) else (1e9 if p.get('pc') else np.nan))
                d = AG.get(str(m))
                ag = bool(p.get('pc') and d and p['pc'][0] in d['inj'] and d['rank'].get(p['pc'][0], 99) <= 2)
                Sx, pt = p.get('S'), float(p.get('top_pop') or 0.0)
                gate = bool(p.get('pc')) and base[2] < LIB_TAU
                prom = gate and bool((Sx is not None and float(Sx) > S_TAU and pt >= POP_TAU) or rel > REL[a] or ag)
                v4 = toks(S[(a, 'v4')][m])[:25]
                c15 = toks(S[(a, 'pc_c15')][m])
                pcset = {key(s) for s in c15}
                bset = {key(s) for s in base[0][:60]}
                row.update({f'{a}_rel': rel, f'{a}_S': Sx, f'{a}_agree': ag, f'{a}_prom': prom,
                            f'{a}_slots': ('agg' if rel > REL_TH[a] else 'gentle') if gate else 'none',
                            f'{a}_pc_raw': rank(p.get('pc', []), tk), f'{a}_pc_c15': rank(c15, tk), f'{a}_v4': rank(v4, tk),
                            f'{a}_post': rank(toks(S[(a, 'post')][m]), tk),
                            f'{a}_v4_from_pc': sum(1 for s in v4 if key(s) in pcset and key(s) not in bset),
                            f'{a}_pc_top1_key': key(p['pc'][0]) if p.get('pc') else None})
            row['pc_top1_changed'] = row['none_pc_top1_key'] != row['Q_pc_top1_key']
            rows.append(row)
    D = pd.DataFrame(rows)
    D.to_parquet(os.path.join(MAIN, 'processed/p096/s2_mech_per_mol.parquet'), index=False)
    L = D[D.lost]
    G = D[D.gained]

    def summ(X):
        return dict(n=int(len(X)),
                    prom_none_Q=Counter(zip(X.none_prom, X.Q_prom)).most_common(),
                    slots_none_Q=Counter(zip(X.none_slots, X.Q_slots)).most_common(),
                    pc_top1_changed=int(X.pc_top1_changed.sum()),
                    truth_where_none_v4=dict(in_base=int(X.truth_in_base.notna().sum()), in_pc_c15_top5=int((X.none_pc_c15 <= 5).sum())),
                    truth_pc_c15_none=list(X.none_pc_c15), truth_pc_c15_Q=list(X.Q_pc_c15), truth_v4_none=list(X.none_v4), truth_v4_Q=list(X.Q_v4),
                    truth_base_rank=list(X.truth_in_base), v4_from_pc_none=list(X.none_v4_from_pc), v4_from_pc_Q=list(X.Q_v4_from_pc),
                    rel_none=[round(x, 1) for x in X.none_rel], rel_Q=[round(x, 1) for x in X.Q_rel])
    gate = D[D.none_slots != 'none']
    out = dict(lost=summ(L), gained=summ(G),
               e180_mh=dict(n=int(len(D)), gate=int(len(gate)),
                            prom_none=int(D.none_prom.sum()), prom_Q=int(D.Q_prom.sum()),
                            prom_new=int((~D.none_prom & D.Q_prom).sum()), prom_lost=int((D.none_prom & ~D.Q_prom).sum()),
                            pc_top1_changed=int(D.pc_top1_changed.sum()),
                            pc_top1_changed_and_prom_both=int((D.pc_top1_changed & D.none_prom & D.Q_prom).sum()),
                            truth_pc_c15_top1_none=int((D.none_pc_c15 == 1).sum()), truth_pc_c15_top1_Q=int((D.Q_pc_c15 == 1).sum()),
                            truth_v4_top25_none=int(D.none_v4.notna().sum()), truth_v4_top25_Q=int(D.Q_v4.notna().sum()),
                            truth_pc_raw_top25_none=int(D.none_pc_raw.notna().sum()), truth_pc_raw_top25_Q=int(D.Q_pc_raw.notna().sum()),
                            truth_pc_c15_top25_none=int(D.none_pc_c15.notna().sum()), truth_pc_c15_top25_Q=int(D.Q_pc_c15.notna().sum()),
                            truth_pc_c15_top5_none=int((D.none_pc_c15 <= 5).sum()), truth_pc_c15_top5_Q=int((D.Q_pc_c15 <= 5).sum())))
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'mech.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, ensure_ascii=False, default=str, indent=1))


if __name__ == '__main__':
    main()
