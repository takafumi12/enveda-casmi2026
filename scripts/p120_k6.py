"""PROP-120 段 0c K6: A の集合 (A_a_inB) の候補で GL・ICE の点が無い数を lane ごとに数える (.venv、CPU)。
点 = v5 の保存 (kw/gl_work/gl_out.json・kw/ice_work/ice_out.json、mm2a は kw_add も) + p119/add/<lane>{,_r2}。SMILES → casmi.metric.metric_key で
a_out の key (metric key) と突き合わせる。分子の扱い: GL は保存の GL に有限の点がある分子 ([M+H]+) だけ、ICE は有限の ICE がある分子だけを
「付く分子」とする (v5 の範囲)。H・h_c1 は保存が無い (全部足す) ので、問いの数と行の数だけ。
出力: experiments/evidence/p120-s0c/k6.json
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p120_k6.py
"""
import json, math, os, sys
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd  # noqa: E402
import p114_spec as SP  # noqa: E402
from casmi.metric import metric_key  # noqa: E402

mk = lru_cache(maxsize=None)(metric_key)
EV = os.path.join(ROOT, 'experiments/evidence/p120-s0c')


def fin(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def load_scores(lane, kind):
    sp = SP.spec(lane)
    rel = {'gl': 'gl_work/gl_out.json', 'ice': 'ice_work/ice_out.json'}[kind]
    out = {}
    for kw in [sp['kw']] + sp['kw_add']:
        f = os.path.join(kw, rel)
        if os.path.exists(f):
            for m, d in json.load(open(f)).items():
                out.setdefault(str(m), {}).update({s: v for s, v in (d or {}).items() if fin(v)})
    app = {m for m, d in out.items() if d}
    n_add = 0
    for sfx in ('', '_r2', '_r3'):
        f = os.path.join(SP.PR, 'p119/add', lane + sfx, f'{kind}_out.json')
        if os.path.exists(f):
            for m, d in json.load(open(f)).items():
                dd = {s: v for s, v in (d or {}).items() if fin(v)}
                n_add += len(dd)
                out.setdefault(str(m), {}).update(dd)
    keys = {m: {mk(s) for s in d} for m, d in out.items()}
    return keys, app, n_add


def a_set(lane):
    if lane == 'jnp_c1':
        a = pd.read_parquet(os.path.join(SP.PR, 'p121/a0/A/jnp_c1.parquet'))
    else:
        a = pd.read_parquet(os.path.join(SP.PR, 'p118/a_out', f'{lane}.parquet'))
    return a[a.A_a_inB][['molecule_id', 'key']]


def main():
    res = {}
    for lane in SP.SPECS:
        A = a_set(lane)
        r = dict(rows=int(len(A)), mols=int(A.molecule_id.nunique()))
        for kind in ('gl', 'ice'):
            K, app, n_add = load_scores(lane, kind)
            inapp = A.molecule_id.isin(app).values
            has = [k in K.get(m, ()) for m, k in zip(A.molecule_id, A.key)]
            has = pd.Series(has, index=A.index)
            miss = (~has) & inapp
            r[kind] = dict(mols_app=int(A[inapp].molecule_id.nunique()), rows_app=int(inapp.sum()), rows_have=int((has & inapp).sum()),
                           rows_miss=int(miss.sum()), miss_frac_app=round(float(miss.sum() / max(inapp.sum(), 1)), 4), n_add_saved=n_add)
        res[lane] = r
        print(lane, r, flush=True)
    for l in ('h', 'h_c1'):
        a = pd.read_parquet(os.path.join(SP.PR, 'p120/a_out', f'{l}.parquet'))
        a = a[a.A_a_inB]
        res[l] = dict(rows=int(len(a)), mols=int(a.molecule_id.nunique()), note='保存の GL/ICE なし = 全部足す ([M+H]+ の問いだけ GL)')
        print(l, res[l], flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'k6.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
