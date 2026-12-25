"""PROP-121 実装レビュー B2: A を作れない分子の経路の単体検査 (CPU、.venv_fwd)。
e180_400 の先頭 N 分子に 3 つの故障を入れて a121.nb.build_A → a121.alpha.transform → 健全性のセル (c35) の会計を回す:
  zero_z   : z を全部 0 にした分子            → cannot 'zero_z'
  no_mass  : precursor_mz を NaN にした分子    → cannot 'no_mass'
  exception: AF.probe が raise する分子 (monkeypatch) → cannot 'exception:RuntimeError' (probe_safe、traceback あり)
見るもの: (1) 3 分子の cannot と理由・n_exception 1 (2) 3 分子の BASE・PC・ENG・_ag86 が transform の後も v5 と同一 (3) 他の分子の A の表が
A′ (data/processed/p121/a0/A/e180_400.parquet) と全列で差 0 (4) n_built + n_cannot = 分子数 (c35 の会計)
出力: experiments/evidence/p121-smoke/cannot_check.json
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p121_cannot_check.py
"""
import copy, json, os, pickle, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p121_a  # noqa: E402

N = 40


def main():
    import pandas as pd
    import a121.feat as AF, a121.head as AH, a121.alpha as AL, a121.nb as NB
    p = p121_a.lane_paths('e180_400')
    te = pd.read_parquet(p['test']); te['molecule_id'] = te.molecule_id.astype(str)
    mids = list(dict.fromkeys(te.molecule_id))[:N]
    te = te[te.molecule_id.isin(mids)].reset_index(drop=True)
    mz, mm, mx = mids[3], mids[11], mids[25]
    te.loc[te.molecule_id == mm, 'precursor_mz'] = np.nan
    d = np.load(p['z']); qz = dict(zip(d['molecule_id'].astype(str), d['z']))
    qz = {m: qz[m] for m in mids}; qz[mz] = np.zeros_like(qz[mz])
    orig = AF.probe

    def bad(task):
        if task[0] == mx:
            raise RuntimeError('p121 B2 の故障注入')
        return orig(task)
    AF.probe = bad
    n0b = json.load(open(os.path.join(ROOT, 'experiments/evidence/p121-a0/n0b.json')))
    boosters, _ = AH.load_heads(os.path.join(p121_a.PR, 'p121/head'), {k: v['sha256'] for k, v in n0b['models'].items()})
    B = pickle.load(open(p['base'], 'rb')); B = {str(k): v for k, v in B.items()}
    eng = json.load(open(p['eng']))
    A, res, cannot, meta = NB.build_A({k: p[k] for k in ('probe_dir', 'code', 'pcdir', 'pool', 'pop', 'work', 'e2')}, te, qz,
                                      {m: list(B[m][1]) for m in mids}, eng, boosters, int(os.environ.get('CASMI_MAX_WORKERS', '8')))
    from casmi import chem
    cw = dict(cannot)
    out = dict(lane='e180_400', n_mol=N, inject=dict(zero_z=mz, no_mass=mm, exception=mx), cannot=cannot, n_exception=meta['n_exception'],
               traceback_kept=bool(res.get(mx, {}).get('traceback')), n_built=meta['n_built'])
    out['reasons_ok'] = (cw.get(mz) == 'zero_z' and cw.get(mm) == 'no_mass' and str(cw.get(mx)) == 'exception:RuntimeError'
                         and len(cannot) == 3 and meta['n_exception'] == 1)
    # (2) transform で v5 のまま
    PC = json.load(open(os.path.join(p['probe_dir'], 'pc_lists.json'))); AG = json.load(open(os.path.join(p['probe_dir'], 'p086_agree.json')))
    St = AL.lane_sets(A)
    same, changed_other = {}, 0
    for m in mids:
        b0, p0, e0, a0 = copy.deepcopy(B[m]), copy.deepcopy(PC.get(m)), copy.deepcopy(eng.get(m)), copy.deepcopy(AG.get(m))
        b, pp, e, ag, info = AL.transform(St, m, B[m], PC.get(m), eng.get(m), AG.get(m), chem.score_key)
        eq = (b == b0 and pp == p0 and e == e0 and ag == a0)
        if m in cw:
            same[m] = dict(eq=eq, cannot_flag=bool(info.get('cannot')))
        else:
            changed_other += int(not eq)
    out['cannot_lists_v5'] = same
    out['n_changed_built'] = changed_other
    # (3) 他の分子の A = A′
    R = pd.read_parquet(os.path.join(p121_a.PR, 'p121/a0/A/e180_400.parquet'))
    R = R[R.molecule_id.isin(set(mids) - set(cw))].reset_index(drop=True)
    An = A.reset_index(drop=True)
    eqA = list(An.columns) == list(R.columns) and An.shape == R.shape
    diff = {}
    if eqA:
        for c in An.columns:
            if pd.api.types.is_numeric_dtype(An[c]) or pd.api.types.is_bool_dtype(An[c]):
                n = int((~np.isclose(An[c].values.astype(float), R[c].values.astype(float), rtol=0, atol=0, equal_nan=True)).sum())
            else:
                a, r = An[c].astype(object).values, R[c].astype(object).values
                n = int((~((a == r) | (pd.isna(a) & pd.isna(r)))).sum())
            if n:
                diff[c] = n
    out['A_vs_Aprime'] = dict(shape=[list(An.shape), list(R.shape)], cols_diff=diff, pass_=eqA and not diff)
    out['accounting'] = dict(n_built_plus_cannot=meta['n_built'] + len(cannot), n_mol=N, pass_=meta['n_built'] + len(cannot) == N)
    out['pass'] = bool(out['reasons_ok'] and out['traceback_kept'] and all(v['eq'] and v['cannot_flag'] for v in same.values()) and len(same) == 3
                       and out['A_vs_Aprime']['pass_'] and out['accounting']['pass_'])
    json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p121-smoke/cannot_check.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: out[k] for k in ('pass', 'reasons_ok', 'n_exception', 'n_changed_built', 'A_vs_Aprime', 'accounting')}, default=str))


if __name__ == '__main__':
    main()
