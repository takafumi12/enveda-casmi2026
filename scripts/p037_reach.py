"""PROP-037 gate 0: 「どこにも無い」正解が、既存候補から分子式を保つ局所編集の何手で届くかを数える。

既存候補 = pool_v1 (j_group == -1) ∪ PubChem 索引、正解の中性換算質量 ±10 ppm の窓。正解の metric key は候補から除く
(pconly・e180 は PubChem に正解があるので、除いて「擬似新規」にする)。
編集 (Kekulé 形・stereo 除去・重原子グラフ、3 型とも可逆):
  move  : 単結合 a-b を外して a-c に付け替え (c は H を持つ)
  swap  : 元素の違う 2 原子の元素を入れ替え (式が変わるものは捨てる)
  shift : 多重結合 1 本を 1 次下げ、別の結合を 1 次上げる
1 手 = N1(種) に正解 (canonical 一致、または重原子の次数列が同じものだけ metric key で照合)。
2 手 = N1(種) ∩ N1(正解) ≠ ∅ (canonical SMILES の一致 = key 一致より厳しい → 下限側)。
種: oracle = 窓の同式候補を正解との Tanimoto 順に上位 20 / list = F100+R1 の t0 上位 25 (J-alt 集合のみ)。
usage: CASMI_MAX_WORKERS=24 scripts/run_limited.sh --cores 24 .venv/bin/python scripts/p037_reach.py [--limit N] [--sets a,b]
"""
import argparse, json, os, sys, time, zlib
from collections import Counter
from multiprocessing import Pool

import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFMCS
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from rdkit.Chem import rdFingerprintGenerator
from casmi.metric import metric_key, rdkit_version_ok
from casmi.pubchem import PubChemIndex, heavy_formula, hform_hash, skeleton, H_ATOM

RDLogger.DisableLog('rdApp.*')
SETS = ['jalt_nowhere', 'jalt_pconly', 'e180_400']
SET_DIR = os.path.join(ROOT, 'data/processed/p036/sets')
OUT = os.path.join(ROOT, 'data/processed/p037')
EVD = os.path.join(ROOT, 'experiments/evidence/p037-g0')
LIST_PATH = os.path.join(ROOT, 'data/processed/p020/judge_f100r1/s_all/t0/cands_s0.parquet')
POOL_M1C = os.path.join(ROOT, 'data/processed/p020/pool_m1c/pool.parquet')
POOL_V1 = os.path.join(ROOT, 'data/processed/candidate_db/pool_v1/pool.parquet')
PPM, S_ORACLE, S_LIST = 10.0, 20, 25
_MFG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
SINGLE, DOUBLE, TRIPLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE
UP = {SINGLE: DOUBLE, DOUBLE: TRIPLE}
DOWN = {DOUBLE: SINGLE, TRIPLE: DOUBLE}


# ---------------------------------------------------------------- 編集の列挙
def prep(smiles):
    """stereo 除去 → Kekulé 形・H は暗黙に戻す。式が変わるなら None (ラジカル等)。"""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None, None
    Chem.RemoveStereochemistry(m)
    f0 = CalcMolFormula(m)
    k = Chem.RWMol(m)
    Chem.Kekulize(k, clearAromaticFlags=True)
    for a in k.GetAtoms():
        if a.GetNumRadicalElectrons():
            return None, f0
        a.SetNoImplicit(False)
        a.SetNumExplicitHs(0)
    try:
        Chem.SanitizeMol(k)
        Chem.Kekulize(k, clearAromaticFlags=True)
    except Exception:
        return None, f0
    if CalcMolFormula(k) != f0:
        return None, f0
    return k.GetMol(), f0


def degsig(m):
    return tuple(sorted((a.GetAtomicNum(), a.GetDegree()) for a in m.GetAtoms()))


def _finish(rw, f0, out):
    try:
        Chem.SanitizeMol(rw)
    except Exception:
        return
    if len(Chem.GetMolFrags(rw)) != 1 or CalcMolFormula(rw) != f0:
        return
    s = Chem.MolToSmiles(rw)
    if s not in out:
        out[s] = degsig(rw)


def neighbors(base, f0, ops=('move', 'swap', 'shift')):
    """1 手の近傍 {canonical SMILES: 重原子の (元素, 次数) 列}。種自身は除く。ops で編集の型を絞れる (型別の内訳用)。"""
    out = {}
    n = base.GetNumAtoms()
    hs = [a.GetTotalNumHs() for a in base.GetAtoms()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondType()) for b in base.GetBonds()]
    adj = {(i, j) for i, j, _ in bonds} | {(j, i) for i, j, _ in bonds}
    # move (move_sub = 環外の結合だけ = 置換基の付け替え。環の拡大縮小・骨格の付け替えを含まない)
    ring = base.GetRingInfo()
    for bi0, (i, j, t) in enumerate(bonds if ('move' in ops or 'move_sub' in ops) else []):
        if t != SINGLE or ('move' not in ops and ring.NumBondRings(bi0)):
            continue
        for a, x in ((i, j), (j, i)):
            for c in range(n):
                if c in (a, x) or hs[c] < 1 or (a, c) in adj:
                    continue
                rw = Chem.RWMol(base)
                rw.RemoveBond(a, x)
                rw.AddBond(a, c, SINGLE)
                _finish(rw, f0, out)
    # swap
    z = [a.GetAtomicNum() for a in base.GetAtoms()]
    q = [a.GetFormalCharge() for a in base.GetAtoms()]
    for i in (range(n) if 'swap' in ops else []):
        for j in range(i + 1, n):
            if z[i] == z[j] or q[i] or q[j]:
                continue
            rw = Chem.RWMol(base)
            rw.GetAtomWithIdx(i).SetAtomicNum(z[j])
            rw.GetAtomWithIdx(j).SetAtomicNum(z[i])
            _finish(rw, f0, out)
    # shift
    for bi, (i, j, t) in (enumerate(bonds) if 'shift' in ops else []):
        if t not in DOWN:
            continue
        for bk, (k, l, u) in enumerate(bonds):
            if bk == bi or u not in UP:
                continue
            rw = Chem.RWMol(base)
            rw.GetBondWithIdx(bi).SetBondType(DOWN[t])
            rw.GetBondWithIdx(bk).SetBondType(UP[u])
            _finish(rw, f0, out)
    try:
        self_s = Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(base)))
    except Exception:
        self_s = None
    out.pop(self_s, None)
    return out


def hit_in(nb, truth):
    """nb (N1) に正解がいるか: canonical 一致、または次数列が同じものを metric key で照合。"""
    if truth['can'] in nb:
        return True
    for s, sig in nb.items():
        if sig == truth['sig'] and skeleton(s) == truth['skel'] and metric_key(s) == truth['key']:
            return True
    return False


# ---------------------------------------------------------------- 窓
_G = {}


def _init():
    pool = pd.read_parquet(POOL_V1, columns=['key', 'smiles', 'formula', 'mass', 'j_group'])
    pool = pool[pool['j_group'] < 0].sort_values('mass', kind='stable').reset_index(drop=True)
    if os.environ.get('P037_NO_TRAIN') == '1':
        # review B3: 学習 fold にだけある構造を種から外す (COCONUT にもある構造は残す = test でも pool に入る)
        from casmi.pool import train_structures
        coco = set(pd.read_parquet(os.path.join(ROOT, 'data/processed/candidate_db/coconut_2026-10.parquet'), columns=['key'])['key'])
        tr_only = set(train_structures()['key']) - coco
        n0 = len(pool)
        pool = pool[~pool['key'].isin(tr_only)].reset_index(drop=True)
        assert len(pool) < n0, '学習 fold だけの構造が 1 件も除けていない'
        print(f'P037_NO_TRAIN: pool {n0:,} → {len(pool):,}', flush=True)
    _G['pool'] = pool
    _G['pmass'] = pool['mass'].to_numpy(float)
    _G['pc'] = PubChemIndex()


def window(m, f0, hf):
    """(同式の候補 SMILES の list, 窓の全候補 SMILES の list)。stereo 除去済みの canonical で一意化。"""
    pool, pm, pc = _G['pool'], _G['pmass'], _G['pc']
    lo, hi = np.searchsorted(pm, m * (1 - PPM * 1e-6)), np.searchsorted(pm, m * (1 + PPM * 1e-6), 'right')
    sub = pool.iloc[lo:hi]
    allc = list(sub['smiles'])
    same = list(sub.loc[sub['formula'] == f0, 'smiles'])
    rows = pc.window([m], PPM)
    psmi = pc.smiles(rows)
    allc += psmi
    hfr = np.asarray(pc.hform[rows]) if len(rows) else np.zeros(0, np.int64)
    for s, h in zip(psmi, hfr):
        if h == hf:
            mm = Chem.MolFromSmiles(s)
            if mm is not None and CalcMolFormula(mm) == f0:
                same.append(s)
    return same, allc


def fp(s):
    m = Chem.MolFromSmiles(s)
    return _MFG.GetFingerprint(m) if m is not None else None


def mcs_stats(tm, s):
    nm = Chem.MolFromSmiles(s)
    if nm is None:
        return None, None
    r = rdFMCS.FindMCS([tm, nm], timeout=2, ringMatchesRingOnly=True, bondCompare=rdFMCS.BondCompare.CompareOrder)
    try:
        sc = MurckoScaffoldSmiles(mol=nm) == MurckoScaffoldSmiles(mol=tm)
    except Exception:
        sc = None
    return r.numAtoms / tm.GetNumAtoms(), sc


def work(task):
    t0 = time.time()
    mid, sname, tsmi, tkey, list_smis = task
    tsmi = tsmi.split(',')[0]
    tm = Chem.MolFromSmiles(tsmi)
    Chem.RemoveStereochemistry(tm)
    base_t, f0 = prep(tsmi)
    r = dict(molecule_id=mid, set=sname, n_heavy=tm.GetNumAtoms(), formula=f0)
    q = Chem.GetFormalCharge(tm)
    m = ExactMolWt(tm) - q * H_ATOM
    hf = hform_hash(heavy_formula(tm))
    same, allc = window(m, f0, hf)
    can_t = Chem.MolToSmiles(tm)
    truth = dict(can=can_t, key=tkey, skel=skeleton(can_t), sig=degsig(tm))
    # 正解を候補から除く (key 一致の必要条件 = 骨格一致のものだけ key を計算)
    def is_truth(s):
        return skeleton(s) == truth['skel'] and metric_key(s) == tkey
    same = list(dict.fromkeys(same))
    n_same_raw = len(same)
    same = [s for s in same if not is_truth(s)]
    allc = list(dict.fromkeys(allc))  # 正解は下の最近傍の探索で is_truth により除く
    r.update(n_window=len(allc), n_same=len(same), n_same_truth_removed=n_same_raw - len(same))
    # 最近傍 (同式 / 式問わず)
    tfp = _MFG.GetFingerprint(tm)
    sf = [(s, fp(s)) for s in same]
    sf = [(s, f) for s, f in sf if f is not None]
    tan_same = DataStructs.BulkTanimotoSimilarity(tfp, [f for _, f in sf]) if sf else []
    order = np.argsort(-np.asarray(tan_same)) if sf else []
    oracle = [sf[i][0] for i in order[:S_ORACLE]]
    r['tc_same_max'] = float(tan_same[order[0]]) if sf else np.nan
    af = [(s, fp(s)) for s in allc]
    af = [(s, f) for s, f in af if f is not None and s not in set(same)]
    # 正解そのもの (pconly・e180) を最近傍に拾わないよう、式問わずの側も骨格一致 → key で除く
    tan_all = DataStructs.BulkTanimotoSimilarity(tfp, [f for _, f in af]) if af else []
    oa = np.argsort(-np.asarray(tan_all)) if af else []
    near_any = None
    for i in oa[:50]:
        if not is_truth(af[i][0]):
            near_any = (af[i][0], float(tan_all[i]))
            break
    r['tc_any_max'] = max(r['tc_same_max'] if sf else 0.0, near_any[1] if near_any else 0.0)
    r['mcs_same'], r['scaf_same'] = mcs_stats(tm, oracle[0]) if oracle else (np.nan, None)
    if near_any:
        r['mcs_diff'], r['scaf_diff'] = mcs_stats(tm, near_any[0])
        r['tc_diff_max'] = near_any[1]
    # 編集
    r['prep_ok'] = base_t is not None
    if base_t is None:
        r['sec'] = time.time() - t0
        return r
    nt = neighbors(base_t, f0)
    r['n1_truth'] = len(nt)
    nt_set = set(nt)

    def reach(seed):
        if is_truth(seed):
            return 0, 0  # 種が正解そのもの (list に PubChem の正解が入っている pconly)
        b, fs = prep(seed)
        if b is None:
            return None, 0
        nb = neighbors(b, fs)
        if fs != f0:
            return 99, len(nb)
        if hit_in(nb, truth):
            return 1, len(nb)
        if nt_set & set(nb) or Chem.MolToSmiles(Chem.MolFromSmiles(seed)) in nt_set:
            return 2, len(nb)
        return 3, len(nb)  # 3 = 「3 手以上」

    od, on = [], []
    for s in oracle:
        d, k = reach(s)
        od.append(d if d is not None else -1)
        on.append(k)
    r['oracle_d'], r['oracle_n1'] = od, on
    if list_smis is not None:
        ld, ln = [], []
        for s in list_smis:
            d, k = reach(s)
            ld.append(d if d is not None else -1)
            ln.append(k)
        r['list_d'], r['list_n1'] = ld, ln
        r['list_same'] = [1 if (prep(s)[1] == f0) else 0 for s in list_smis]
    r['sec'] = time.time() - t0
    return r


def control(task):
    """陽性対照: 正解の 1 手編集を種にすると 1 手で届く・正解自身は N1(正解) に無い。"""
    mid, tsmi, tkey = task
    tsmi = tsmi.split(',')[0]
    b, f0 = prep(tsmi)
    if b is None:
        return None
    nt = neighbors(b, f0)
    tm = Chem.MolFromSmiles(tsmi)
    Chem.RemoveStereochemistry(tm)
    can_t = Chem.MolToSmiles(tm)
    assert can_t not in nt, f'正解自身が N1 に入った: {mid}'
    if not nt:
        return dict(molecule_id=mid, n1=0, ok=None)
    rng = np.random.default_rng(zlib.crc32(mid.encode()))  # 2026-10-09 review R9: hash() は PYTHONHASHSEED で変わる (main の実行は hash() 版)
    seed = list(nt)[rng.integers(len(nt))]
    bs, fs = prep(seed)
    truth = dict(can=can_t, key=tkey, skel=skeleton(can_t), sig=degsig(tm))
    ok = hit_in(neighbors(bs, fs), truth) if bs is not None else None
    return dict(molecule_id=mid, n1=len(nt), ok=ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--sets', default=','.join(SETS))
    ap.add_argument('--tag', default='main')
    ap.add_argument('--oracle-only', action='store_true')
    a = ap.parse_args()
    assert rdkit_version_ok()
    os.makedirs(OUT, exist_ok=True); os.makedirs(EVD, exist_ok=True)
    lst = pd.read_parquet(LIST_PATH)
    lst = lst.sort_values(['qid', 'pos']).drop_duplicates(['qid', 'key'])
    pm = pd.read_parquet(POOL_M1C, columns=['key', 'smiles']).drop_duplicates('key').set_index('key')['smiles']
    tasks, ctl = [], []
    for sname in a.sets.split(','):
        d = pd.read_parquet(os.path.join(SET_DIR, f'{sname}.parquet'))
        if a.limit:
            d = d.head(a.limit)
        for mid, ts, tk in zip(d['molecule_id'], d['truth_smiles'], d['truth_key']):
            ls = None
            if sname.startswith('jalt') and not a.oracle_only:
                assert (lst['qid'] == mid).any(), f'list に分子が無い: {mid}'
                keys = lst.loc[lst['qid'] == mid, 'key'].dropna().head(S_LIST)  # 候補 0 件の分子は key = NaN の 1 行だけ
                ls = [pm[k] for k in keys if k in pm.index]
                assert len(ls) == len(keys), f'list の key に SMILES が無い: {mid}'
            tasks.append((mid, sname, ts, tk, ls))
            if len(ctl) < 60 and sname == 'jalt_nowhere':
                ctl.append((mid, ts, tk))
    nw = int(os.environ.get('CASMI_MAX_WORKERS', 4))
    print(f'分子 {len(tasks)}・worker {nw}', flush=True)
    with Pool(nw, initializer=_init) as p:
        cres = [c for c in p.map(control, ctl) if c]
        okn = sum(1 for c in cres if c['ok']); tot = sum(1 for c in cres if c['ok'] is not None)
        print(f'陽性対照: 1 手編集を種にして 1 手で届く {okn}/{tot}', flush=True)
        assert tot > 0 and okn == tot, '陽性対照が失敗 (編集の可逆性 or 照合の配線)'
        res = []
        for i, r in enumerate(p.imap_unordered(work, tasks, chunksize=1)):
            res.append(r)
            if (i + 1) % 50 == 0:
                print(f'{i + 1}/{len(tasks)}', flush=True)
    df = pd.DataFrame(res)
    df.to_parquet(os.path.join(OUT, f'reach_{a.tag}.parquet'))
    json.dump(dict(control_ok=okn, control_n=tot, n=len(df)), open(os.path.join(EVD, f'control_{a.tag}.json'), 'w'))
    # 配線の中止条件: 種の N1 が 0 件の割合
    n1 = np.concatenate([np.asarray(x, float) for x in df['oracle_n1'].dropna()] or [np.zeros(0)])
    if len(n1):
        z = float((n1 == 0).mean())
        print(f'種の N1 = 0 の割合 {z:.3f}', flush=True)
        assert z <= 0.05, '編集の列挙が 5% 超の種で 0 件'
    print('done', flush=True)


if __name__ == '__main__':
    main()
