"""PROP-113 段 0: 再生の list に出うる文字列 (BASE の 60・PubChem の枠 pc・engine 2 の list) の重原子の組成と公式 key (casmi.metric、
.venv = rdkit 2026.3.3) を spec ごとに作る。p113_replay (.venv_fwd) が合成 XS の正解の印と分子ごとの正解の順位 (p085_score.Ranker と同じ規則)
に使う。key を付けるのは正解と組成が同じ文字列と、分子の文字列の中で組成が重なる文字列だけ (Ranker の need の上位集合)。
出力: data/processed/p113/keys/<spec>.pkl = {mid: dict(tk=正解の key, tc=正解の組成, C={smiles: 組成}, K={smiles: key})} (git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p113_keys.py mm2a_0 mm2a_1 ...
"""
import json, os, pickle, sys
from collections import Counter

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402
import p104_replay as P  # noqa: E402  (unpickler だけ)
import p113_common as CM  # noqa: E402


class _U2(P._U):
    """capture の pkl を torch の無い .venv で読む (casmi.engine と torch の物は stub)"""
    def find_class(self, module, name):
        if module.startswith('torch'):
            return P._Stub
        return super().find_class(module, name)


def truth_all():
    T = S85.truth_tables()
    t = pd.read_parquet(CM.TRUTH_MM2A)
    T.update({str(m): (k, s) for m, k, s in zip(t.molecule_id, t.key, t.smiles)})
    return T


def universe(name):
    sp = CM.spec(name)
    kw = os.path.join(sp['root'], sp['panel'], 'kroot/kaggle/working')
    te = pd.read_parquet(os.path.join(sp['comp'], 'test.parquet'))
    mids = sorted(set(te.molecule_id.astype(str)))
    if sp['mode'] == 'files' and name.startswith('mm2a'):
        d = pickle.load(open(CM.FEATS_MM2A, 'rb'))
        B = {str(m): list(v['smis']) for m, v in d['BASE'].items()}
    else:
        with open(sp['base10'], 'rb') as f:
            B = {str(m): list(v[0]) for m, v in _U2(f).load()['names']['BASE'].items()}
    ENG = json.load(open(os.path.join(kw, 'eng_lists.json')))
    PC = json.load(open(os.path.join(kw, 'pc_lists.json')))
    U = {}
    for m in mids:
        s = list(B.get(m, []))
        s += list((PC.get(m) or {}).get('pc') or [])
        s += list((ENG.get(m) or {}).get('smiles') or [])
        U[m] = list(dict.fromkeys(x for x in s if isinstance(x, str) and x and x != 'CCO'))
    assert sum(len(v) for v in U.values()) > 0, name
    return U


def main():
    T = truth_all()
    os.makedirs(os.path.join(CM.OUT, 'keys'), exist_ok=True)
    for name in sys.argv[1:]:
        U = universe(name)
        mids = [m for m in U if m in T]
        assert len(mids) == len(U), (name, len(mids), len(U))
        strs = sorted({s for m in mids for s in U[m]} | {T[m][1] for m in mids})
        C = S85.pmap(S85.comp, strs, 256)
        need = set()
        for m in mids:
            tc = C[T[m][1]]
            cnt = Counter(C[s] for s in U[m])
            need.update(s for s in U[m] if C[s] == tc or cnt[C[s]] > 1)
        K = S85.pmap(S85._mk, sorted(need), 16)
        out = {}
        for m in mids:
            out[m] = dict(tk=T[m][0], tc=C[T[m][1]], C={s: C[s] for s in U[m]}, K={s: K[s] for s in U[m] if s in K})
        n_t = sum(any(v == o['tk'] for v in o['K'].values()) for o in out.values())
        pickle.dump(out, open(os.path.join(CM.OUT, 'keys', f'{name}.pkl'), 'wb'))
        print(f'[p113 keys] {name}: mol {len(out)} str {len(strs)} keyed {len(need)} 正解が universe にある分子 {n_t}', flush=True)


if __name__ == '__main__':
    main()
