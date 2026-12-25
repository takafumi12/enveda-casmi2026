"""偵察 2026-10-21 (S1 GEMS 型の gate 0 の前段): 正解は自前 FPNet の点で「自分の 1 手近傍」の中の最大か (局所最大率 q)。
FP で導く局所探索 (GEMS 型) は、正解の近傍を通って正解で止まる必要がある → hit@1 の上限の目安が q。
対象 = PROP-073 の targets (T1 J-alt nowhere 288 / T2 E180 nowhere 87)、logits = PROP-073 の FPNet A (logits.npz)。
近傍 = PROP-037 の 1 手 (move/swap/shift) ∪ 重原子の 2-switch (同じ次数の結合 2 本 a-b, c-d → a-c, b-d / a-d, b-c)。
正解と metric key が同じ近傍 (互変異性など) は競合から除く。同点は悲観 (正解より上か同点を全部上に数える)。
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd

ROOT = '/path/to/enveda'
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from casmi.metric import metric_key, rdkit_version_ok
from casmi.pubchem import skeleton
from casmi.fp import _gen, loglik
from p037_reach import prep, neighbors, _finish

RDLogger.DisableLog('rdApp.*')
P = os.path.join(ROOT, 'data/processed/p073')
G = {}


def two_switch(base, f0):
    out = {}
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondType()) for b in base.GetBonds()]
    adj = {(i, j) for i, j, _ in bonds} | {(j, i) for i, j, _ in bonds}
    for x in range(len(bonds)):
        a, b, t = bonds[x]
        for y in range(x + 1, len(bonds)):
            c, d, u = bonds[y]
            if u != t or len({a, b, c, d}) < 4:
                continue
            for p, q in (((a, c), (b, d)), ((a, d), (b, c))):
                if p in adj or q in adj:
                    continue
                rw = Chem.RWMol(base)
                rw.RemoveBond(a, b); rw.RemoveBond(c, d)
                rw.AddBond(p[0], p[1], t); rw.AddBond(q[0], q[1], t)
                _finish(rw, f0, out)
    try:
        out.pop(Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(base))), None)
    except Exception:
        pass
    return out


def _init():
    G['logits'] = dict(np.load(os.path.join(P, 'logits.npz')))
    G['gen'] = _gen()


def bits_of(smis):
    gen = G['gen']
    out, ok = [], []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        out.append(gen.GetFingerprintAsNumPy(m).astype(bool)); ok.append(s)
    return ok, (np.stack(out) if out else np.zeros((0, 2048), bool))


def work(task):
    mid, sname, tsmi, tkey = task
    tsmi = tsmi.split(',')[0]
    L = G['logits'][mid.replace(':', '__')]
    base, f0 = prep(tsmi)
    r = dict(molecule_id=mid, set=sname)
    if base is None:
        r['prep_ok'] = False
        return r
    tm = Chem.MolFromSmiles(tsmi); Chem.RemoveStereochemistry(tm)
    tcan = Chem.MolToSmiles(tm); tsk = skeleton(tcan)
    nb37 = neighbors(base, f0)
    nb2s = two_switch(base, f0)
    _, tb = bits_of([tcan])
    st = float(np.mean([loglik(L[j], tb) for j in range(len(L))], 0)[0])
    # 予測 FP と正解 FP の Tanimoto (σ>0.5、spectrum 平均の logits)
    pb = (L.mean(0) > 0)
    tt = tb[0]
    r['tc_pred'] = float((pb & tt).sum() / max(1, (pb | tt).sum()))
    for name, nb in (('p037', nb37), ('sw2', nb2s), ('union', {**nb37, **nb2s})):
        smis = [s for s in nb if not (skeleton(s) == tsk and metric_key(s) == tkey)]
        smis, B = bits_of(smis)
        r[f'n_{name}'] = len(smis)
        if len(smis) == 0:
            r[f'rank_{name}'] = 1; r[f'max_{name}'] = True
            continue
        sc = np.mean([loglik(L[j], B) for j in range(len(L))], 0)
        rank = int((sc >= st).sum()) + 1
        r[f'rank_{name}'] = rank
        r[f'max_{name}'] = rank == 1
        r[f'frac_above_{name}'] = float((sc >= st).mean())
        if name == 'union':  # 陽性対照: 正解の FP そのものを logits にすると正解が最大 (ECFP4 が同じ近傍だけが同点で残る)
            Lo = (tb[0].astype(np.float32) * 2 - 1) * 8
            so = loglik(Lo, B); sto = float(loglik(Lo, tb)[0])
            r['rank_union_oracle'] = int((so >= sto).sum()) + 1
            r['n_same_ecfp'] = int((B == tb[0]).all(1).sum())
    r['prep_ok'] = True
    return r


def main():
    assert rdkit_version_ok()
    tg = pd.read_parquet(os.path.join(P, 'targets.parquet'))
    tasks = list(zip(tg.molecule_id, tg.set, tg.truth_smiles, tg.truth_key))
    lim = int(os.environ.get('LIMIT', 0))
    if lim:
        tasks = tasks[:lim] + [t for t in tasks if t[1] == 'T2'][:lim]
    nw = int(os.environ.get('CASMI_MAX_WORKERS', 2))
    with Pool(nw, initializer=_init) as p:
        res = list(p.imap_unordered(work, tasks, chunksize=2))
    df = pd.DataFrame(res)
    out = os.environ.get('OUT', 'data/processed/info_s1_localmax/s1_localmax.parquet')
    df.to_parquet(out)
    summ = {}
    for s, d in df[df.prep_ok].groupby('set'):
        e = dict(n=len(d), tc_pred_median=float(d.tc_pred.median()))
        for name in ('p037', 'sw2', 'union'):
            e[f'q_{name}'] = float(d[f'max_{name}'].mean())
            e[f'n_{name}_median'] = float(d[f'n_{name}'].median())
            e[f'rank_{name}_median'] = float(d[f'rank_{name}'].median())
            e[f'frac_above_{name}_median'] = float(d[f'frac_above_{name}'].median())
        e['q_union_oracle'] = float((d.rank_union_oracle == 1).mean())
        e['frac_any_same_ecfp'] = float((d.n_same_ecfp > 0).mean())
        hi = d[d.tc_pred >= 0.5]
        e['n_tc_ge_0.5'] = len(hi)
        e['q_union_tc_ge_0.5'] = float(hi['max_union'].mean()) if len(hi) else None
        summ[s] = e
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
