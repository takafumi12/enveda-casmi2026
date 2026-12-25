"""PROP-060 候補 2 の記述 (判定に使わない): 公開 rajrajak99 apex-v360 の後処理「1 位は固定、2-25 位を Borda-RRF で融合し直す」を
本線の再生の最終 list (p059 の A+p4+q1q2+mf、stereo 除去前) に当てて、list が変わる分子数と ΔMRR@25 を数える。

v360 の Cell 32 のうち、1 位の固定と 2-25 位の融合 (最終 list の 2-40 位 w 1.0 K 2.5 / engine 2 の 1-40 位 w 0.45 K 3 / cell 17 の list の
1-40 位 w 0.35 K 3、key = stereo 除去 → tautomer → IK14) だけを写す。library shield (lib_max ≥ 0.9 の 1 位固定) と GM の埋め足し
(Enveda180 DreaMS 索引) は再生に lib_max・索引が無いので外す (どちらも本線ではほぼ発火しない見込み、要確認)。
2 段: `make` (.venv_fwd = 主 rdkit 2025.3.6、v360 と同じ版で key を作る) → `score` (.venv、casmi.metric で採点)。
usage: scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p060_v360.py make
       scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p060_v360.py score
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P59 = os.path.join(ROOT, 'data/processed/p059/local/{}/kroot/kaggle/working')
OUT = os.path.join(ROOT, 'data/processed/p060/v360')
EV = os.path.join(ROOT, 'experiments/evidence/p060-local')
PANELS = ('mb116', 'e180_400', 'e180_rest1172')


def make():
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def ik(s):   # v360 の _audit_ik14 と同じ
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                return None
            Chem.RemoveStereochemistry(m)
            m = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
            return Chem.MolToInchiKey(m)[:14]
        except Exception:
            try:
                return Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]
            except Exception:
                return None

    os.makedirs(OUT, exist_ok=True)
    for p in PANELS:
        if os.path.exists(os.path.join(OUT, f'{p}.parquet')):   # 途中で止まったら済んだ panel は飛ばす
            continue
        wk = P59.format(p)
        V = pd.read_parquet(os.path.join(wk, 'p059_variants.parquet'))
        fin = dict(zip(*V[V.variant == 'A+p4+q1q2+mf'][['molecule_id', 'smiles']].values.T))
        D = pd.read_parquet(os.path.join(wk, 'p059_diag.parquet'))
        ENG = json.load(open(os.path.join(wk, 'eng_lists.json')))
        rows = []
        for r in D.itertuples():
            mid = r.molecule_id
            pref = [x for x in str(r.cands).split(';') if x][:r.n_v] if r.cands else []
            e007 = [s for s in fin[mid].split(';') if s and s != 'CCO']
            eng = (ENG.get(mid) or {}).get('smiles') or []
            sc, rep = {}, {}
            for lst, w, k0, start, sl in ((e007, 1.0, 2.5, 2, slice(1, 40)), (eng, 0.45, 3.0, 1, slice(0, 40)), (pref, 0.35, 3.0, 1, slice(0, 40))):
                for rank, s in enumerate(lst[sl], start):
                    k = ik(s)
                    if k:
                        sc[k] = sc.get(k, 0.0) + w / (k0 + rank); rep.setdefault(k, s)
            top1 = e007[0] if e007 else None
            cands = [top1] if top1 else []
            seen = {ik(top1)} if top1 and ik(top1) else set()
            for k in sorted(sc, key=lambda k: -sc[k]):
                if k not in seen:
                    seen.add(k); cands.append(rep[k])
            for s in e007:
                k = ik(s)
                if k and k not in seen:
                    seen.add(k); cands.append(s)
            rows += [('base', mid, fin[mid]), ('v360', mid, ';'.join(cands[:25]) if cands else 'CCO')]
        pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(OUT, f'{p}.parquet'), index=False)
        print(p, len(rows) // 2, flush=True)


def score():
    import numpy as np, pandas as pd
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi.metric import dedupe_candidates, metric_key, paired_delta_ci, rdkit_version_ok
    assert rdkit_version_ok()
    kc = {}

    def keys_of(s):
        out = []
        for g in dedupe_candidates([x for x in str(s).split(';') if x and x != 'CCO'], 25):
            if g not in kc:
                kc[g] = metric_key(g)
            out.append(kc[g])
        return out

    res = {}
    for panel, parts in (('mb116', ['mb116']), ('e180_all1572', ['e180_400', 'e180_rest1172'])):
        V = pd.concat([pd.read_parquet(os.path.join(OUT, f'{p}.parquet')) for p in parts])
        truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'truth.parquet'))
        tk = dict(zip(truth.molecule_id.astype(str), truth.key))
        mids = sorted(tk)
        S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
        L = {v: {m: keys_of(S[v][m]) for m in mids} for v in S}
        R = {v: np.array([(L[v][m].index(tk[m]) + 1) if tk[m] in L[v][m] else 26 for m in mids]) for v in L}
        rr = {v: np.where(R[v] <= 25, 1.0 / R[v], 0.0) for v in R}
        d, (lo, hi) = paired_delta_ci(rr['base'], rr['v360'])
        res[panel] = dict(n_mol=len(mids), mrr25_base=float(rr['base'].mean()), mrr25_v360=float(rr['v360'].mean()),
                          delta=float(d), ci95=[float(lo), float(hi)], n_up=int((R['v360'] < R['base']).sum()),
                          n_down=int((R['v360'] > R['base']).sum()),
                          n_list_changed=int(sum(L['v360'][m] != L['base'][m] for m in mids)),
                          n_top1_changed=int(sum(L['v360'][m][:1] != L['base'][m][:1] for m in mids)))
        print(panel, json.dumps(res[panel]), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'v360_summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    {'make': make, 'score': score}[sys.argv[1]]()
