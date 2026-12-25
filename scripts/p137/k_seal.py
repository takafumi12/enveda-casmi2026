"""PROP-137 段 0 K-seal: 封印の例外の台帳を作り、例外の器 (casmi.roles.assert_sealed_queries_x) で近い分子を数える (§2.2・§2.4)。
正解の順位・点は読まない (p137-rule の前の段)。

1. 台帳 experiments/seal/p137_seal_registry.json を書く: 交差の割り 5 通り × 2 本 (k_split の salt) と全学習 (NP_full) の sha、
   legacy_ok の重み (np を学んでいない既存の LightGBM の txt、p128・p133・p134・p135 の data/processed の下を数え上げ)。
   台帳の sha は p137-rule の seal_registry_sha に入れる (器は ledger の行と照らす。この script は登録の前なので照らさずに読む)
2. 割りごとに near (学習側の np に近い EV1 の分子) を数え、両側に近い分子を割り 5 通りの和集合で 1 つの「外す集合」にする (上限 5)
3. near_full (241 の全部に近い EV1 の分子) を層 (source) ごとに
4. 守り 3 つ (MM2-A・MB32・E180) の正解と np の 241 の重なり (key・同じ塊・Tc >= 0.85) を組ごとに
5. 土台の H の問い (H・hx) の正解と np の 241 の key の重なり 0 を assert

起動: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p137/k_seal.py
"""
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import pandas as pd
from rdkit import DataStructs

import casmi.roles as R

D = Path('/path/to/enveda/data/processed').resolve()
EV = Path(__file__).resolve().parents[2] / 'experiments/evidence/p137-s0'
OUT = D / 'p137'
GUARD = {'mm2a': ['mm2a_0', 'mm2a_1', 'mm2a_2'], 'mb32': ['mb32'], 'e180': ['e180_400', 'rest_0', 'rest_1', 'rest_2']}
LEGACY_DIRS = ['p128', 'p133', 'p134', 'p135']


def legacy_weights():
    out = {}
    for d in LEGACY_DIRS:
        for p in sorted((D / d).rglob('*.txt')):
            if p.stat().st_size < 10_000:
                continue
            with open(p, 'rb') as f:
                if not f.read(4) == b'tree':
                    continue
            sha = R.file_sha(p)
            out.setdefault(sha, dict(kind='legacy_ok', name=str(p.relative_to(D)), n_copies=0))
            out[sha]['n_copies'] += 1
    return out


def main():
    ks = pd.read_parquet(OUT / 'k_split.parquet')
    sj = json.load(open(EV / 'k_split.json'))
    salts = sj['used_salts']
    allnp = frozenset(ks.key)
    assert allnp == R.np_keys(), 'k_split の 241 と台帳の np が違う'
    cross = {}
    for s in salts:
        for h in (0, 1):
            cross[f'{s}/{h}'] = R.CrossSplit(s, h, frozenset(ks.key[ks[s] == h]), frozenset(ks.key[ks[s] != h]))
    ft = R.FinalTrain(allnp)
    reg = dict(prop='PROP-137', note='封印の例外の台帳 (§2.4)。sha を p137-rule の seal_registry_sha に入れる',
               cross_splits={k: v.sha() for k, v in cross.items()}, final_trains={'final': ft.sha()},
               k_split_sha=sj['split_sha'], np_keys_sha=sj['np_keys_sha'], weights=legacy_weights())
    R.SEAL_REG.parent.mkdir(parents=True, exist_ok=True)
    R.SEAL_REG.write_text(json.dumps(reg, ensure_ascii=False, indent=1, sort_keys=True))
    reg_sha = R.file_sha(R.SEAL_REG)
    R._registry = lambda: reg          # p137-rule の前なので ledger と照らさない (この script だけ)

    S = R._structs()
    src = dict(zip(S.key, S.source)); lay = dict(zip(S.key, S.layer0)); role = dict(zip(S.key, S.role))
    rep = dict(prop='PROP-137', stage='段 0 K-seal', seal_registry_sha=reg_sha, n_legacy_weights=len(reg['weights']),
               n_legacy_files=sum(v['n_copies'] for v in reg['weights'].values()), splits={})
    near = {}
    for k, cx in cross.items():
        r = R.assert_sealed_queries_x(cx.train_np, f'K-seal {k}', cross=cx)
        near[k] = set(r['near'])
        rep['splits'][k] = dict(n_train_np=len(cx.train_np), n_near=r['n_near'],
                                near_by_source=pd.Series([src[x] for x in r['near']]).value_counts().to_dict() if r['near'] else {})
    both = {s: near[f'{s}/0'] & near[f'{s}/1'] for s in salts}
    excl = set().union(*both.values())
    rep['both_side_near'] = {s: len(v) for s, v in both.items()}
    rep['excl_union'] = dict(n=len(excl), by_source=pd.Series([src[x] for x in excl]).value_counts().to_dict() if excl else {},
                             sha=hashlib.sha256(json.dumps(sorted(excl)).encode()).hexdigest(), cap=5, over_cap=len(excl) > 5)
    rf = R.assert_sealed_queries_x(allnp, 'K-seal final', final=ft)
    nf = set(rf['near'])
    ev1 = S[S.role == 'dev']
    rep['near_full'] = dict(n=len(nf), sha=hashlib.sha256(json.dumps(sorted(nf)).encode()).hexdigest(),
                            by_source={s: dict(n_layer=int((ev1.source == s).sum()), n_near=int(sum(src[x] == s for x in nf)))
                                       for s in sorted(ev1.source.unique())},
                            by_layer0={l: dict(n_layer=int((ev1.layer0 == l).sum()), n_near=int(sum(lay[x] == l for x in nf)))
                                       for l in sorted(ev1.layer0.unique())})
    for v in rep['near_full']['by_layer0'].values():
        v['drop_frac'] = v['n_near'] / v['n_layer']
    rep['near_full']['recompute_s_needed'] = any(v['drop_frac'] > 0.05 for v in rep['near_full']['by_layer0'].values())
    # ---- 守り 3 つの正解と np の重なり
    mem = pd.read_parquet(D / 'p114/member.parquet', columns=['lane', 'molecule_id', 'smiles'])
    cache = pickle.load(open(D / 'p133/fit_truth_mkey_cache.pkl', 'rb'))
    from casmi import metric
    SA = R._all_structs()
    npS = SA[SA.key.isin(allnp)]
    npfp = R._fps(npS.smiles_orig.tolist())
    npcl = set(npS.cluster.dropna())
    kcl = dict(zip(S.key, S.cluster))
    rep['guard_overlap'] = {}
    for g, lanes in GUARD.items():
        m = mem[mem.lane.isin(lanes)].drop_duplicates(['lane', 'molecule_id'])
        sm = m.smiles.astype(str).tolist()
        keys = [cache.get(s) or metric.metric_key(s) for s in sm]
        assert all(keys), g
        kh = [k in allnp for k in keys]
        ch = [isinstance(kcl.get(k), str) and kcl[k] in npcl for k in keys]
        fps = R._fps(sm)
        th = [max(DataStructs.BulkTanimotoSimilarity(f, npfp)) >= R.TC_SIB for f in fps]
        anyh = [a or b or c for a, b, c in zip(kh, ch, th)]
        rep['guard_overlap'][g] = dict(n_mol=len(m), key=sum(kh), cluster=sum(ch), tc=sum(th), any=sum(anyh))
        pd.DataFrame(dict(lane=m.lane.values, molecule_id=m.molecule_id.astype(str).values, np_overlap=anyh)).to_parquet(
            OUT / f'guard_np_overlap_{g}.parquet', index=False)
    # ---- H の問いと np の key の重なり 0
    hk = {}
    for nm, p in (('h', D / 'p096/panels/h/truth.parquet'), ('hx', D / 'p133/hx/panel/truth.parquet')):
        t = pd.read_parquet(p)
        ksx = [cache.get(s) or metric.metric_key(s) for s in t.smiles.astype(str)]
        hk[nm] = len(set(ksx) & allnp)
    rep['h_np_key_overlap'] = hk
    assert all(v == 0 for v in hk.values()), ('H の問いと np の key が重なる', hk)
    with open(OUT / 'k_seal_sets.json', 'w') as f:      # 外す集合・near の key (git 外)
        json.dump(dict(excl_union=sorted(excl), near_full=sorted(nf), near={k: sorted(v) for k, v in near.items()}), f)
    json.dump(rep, open(EV / 'k_seal.json', 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != 'splits'}, ensure_ascii=False, default=str))
    print({k: v['n_near'] for k, v in rep['splits'].items()})


if __name__ == '__main__':
    sys.exit(main())
