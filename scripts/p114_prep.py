"""PROP-114 段 2b の前処理 (.venv、rdkit 2026.3.3): spec ごとに v5 の BASE と key の表を作る (再生 p114_replay は .venv_fwd で読むだけ)。

BASE (v5): capture (p112/e1/dprime/<lane> と p111/e1/dprime/{jnp_c1,mm2a}、どれも aa48 の BASE) の行列に 9c′ の ranker
  (p112/own_9c/p103_p2nodv_s11.pkl) を当て → p100_score.order_list(s, r, pop_v1) → BASE[m] = (smis, keys, lib_max, scs, forms)。
  capture に無い分子は空 (p111_score.identity_a の empty_base と同じ)。p114_proxy.v5_e1 と同じ組み立てで 60 本まで返す。
keys: p113_keys と同じ型 (universe = v5 の BASE の 60 本 ∪ 枠の pc ∪ engine 2 の list、正解と組成が同じか分子の中で組成が重なる文字列だけ key)。
出力: data/processed/p114/base_v5/<spec>.pkl・data/processed/p114/keys/<spec>.pkl (git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p114_prep.py e180_400 rest_0 ... mm2a_0 ...
"""
import json, os, pickle, sys
from collections import Counter

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402
import p114_spec as SP  # noqa: E402


def build_base(name):
    from p111_score import ranker, predict, pop_v1
    from p100_score import order_list
    sp = SP.spec(name)
    d = pickle.load(open(sp['capture'], 'rb'))
    assert d['sha']['p103_p2nodv_s11.pkl'][1].startswith('aa48ddfb'), name
    rk = ranker(SP.RANKER_9C); pop = pop_v1()
    te = pd.read_parquet(os.path.join(sp['comp'], 'test.parquet'), columns=['molecule_id'])
    mids = sorted(set(te.molecule_id.astype(str)))
    mol = {str(m): r for m, r in d['mol'].items()}
    B0 = {str(m): v for m, v in d['BASE'].items()}
    out, n_empty = {}, 0
    for m in mids:
        r = mol.get(m)
        if r is None:
            assert not (B0.get(m) or {}).get('smis'), f'{name} {m}: capture に無いのに BASE が空でない'
            out[m] = ([], [], float((B0.get(m) or {}).get('lib_max', 0.0)), [], []); n_empty += 1
            continue
        s = predict(r['M'], d['cols'], rk)
        idx, scs, forms = order_list(s, r, pop)
        out[m] = ([r['smiles'][i] for i in idx], [r['key'][i] for i in idx], float(B0[m]['lib_max']), [float(x) for x in scs], list(forms))
    assert sum(len(v[0]) for v in out.values()) > 0, name
    return out, dict(n_mol=len(mids), n_empty=n_empty, n_capture=len(mol))


def universe(name, B):
    kw = SP.spec(name)['kw']
    ENG = json.load(open(os.path.join(kw, 'eng_lists.json')))
    PC = json.load(open(os.path.join(kw, 'pc_lists.json')))
    U = {}
    for m, v in B.items():
        s = list(v[0]) + list((PC.get(m) or {}).get('pc') or []) + list((ENG.get(m) or {}).get('smiles') or [])
        U[m] = list(dict.fromkeys(x for x in s if isinstance(x, str) and x and x != 'CCO'))
    return U


def main():
    os.makedirs(os.path.join(SP.OUT, 'base_v5'), exist_ok=True); os.makedirs(os.path.join(SP.OUT, 'keys'), exist_ok=True)
    for name in sys.argv[1:]:
        B, info = build_base(name)
        pickle.dump(B, open(os.path.join(SP.OUT, 'base_v5', f'{name}.pkl'), 'wb'))
        T = SP.truth(name)
        U = universe(name, B)
        assert set(U) <= set(T), (name, len(set(U) - set(T)))
        mids = list(U)
        strs = sorted({s for m in mids for s in U[m]} | {T[m][1] for m in mids})
        C = S85.pmap(S85.comp, strs, 256)
        need = set()
        for m in mids:
            tc = C[T[m][1]]
            cnt = Counter(C[s] for s in U[m])
            need.update(s for s in U[m] if C[s] == tc or cnt[C[s]] > 1)
        K = S85.pmap(S85._mk, sorted(need), 16)
        out = {m: dict(tk=T[m][0], tc=C[T[m][1]], C={s: C[s] for s in U[m]}, K={s: K[s] for s in U[m] if s in K}) for m in mids}
        n_t = sum(any(v == o['tk'] for v in o['K'].values()) for o in out.values())
        pickle.dump(out, open(os.path.join(SP.OUT, 'keys', f'{name}.pkl'), 'wb'))
        print(f'[p114 prep] {name}: {json.dumps(info)} str {len(strs)} keyed {len(need)} 正解が universe にある分子 {n_t}', flush=True)


if __name__ == '__main__':
    main()
