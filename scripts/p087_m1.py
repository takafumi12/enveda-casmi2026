"""PROP-087 考察レビュー m1: 既存の生成物 (gen.jsonl) から 2 指標を集計する (計算の追加なし)。

  ① 重原子の組成の一致率: 有効な生成物のうち、重原子の式 (H を除く元素ごとの数) が与えた式と一致する割合
  ② 1 位と正解の Tanimoto (Morgan r2 2048): 1 位 = metric key で束ねた出現回数の最多 (p087_score と同じ並べ方)
腕: P0 式だけ (P0_tree)・P0 並べ替え (P0_shuf、元素ごとのダミーで作った版)・A 式だけ (A1_t_all)・P0 repo 経路 (正解の並び順)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p087_m1.py --out experiments/evidence/p087-g0/m1.json
"""
import argparse, json, os, sys
from collections import Counter
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import metric_key, rdkit_version_ok
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')

RUN = os.path.join(DATA, 'processed/p087/run')
SETS = os.path.join(DATA, 'processed/p087/sets')
ARMS = [('P0_formula_only', 'P0.parquet', 'P0_tree/gen.jsonl'),
        ('P0_shuffle_grouped_dummy', 'P0.parquet', 'P0_shuf/gen.jsonl'),
        ('P0_repo_true_order', 'P0.parquet', 'P0repo/gen.jsonl'),
        ('A_formula_only', 'A.parquet', 'A1_t_all.jsonl')]


def heavy(m):
    c = Counter(a.GetSymbol() for a in m.GetAtoms() if a.GetSymbol() != 'H')
    return dict(c)


def heavy_of_formula(f):
    import re
    out = {}
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f or ''):
        if el != 'H':
            out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def fp(m):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    assert rdkit_version_ok()
    res = {}
    for name, setf, genf in ARMS:
        s = pd.read_parquet(os.path.join(SETS, setf)).set_index('molecule_id')
        gp = os.path.join(RUN, genf)
        assert os.path.exists(gp), gp
        comp_ok = comp_n = 0
        tcs = []
        for line in open(gp):
            g = json.loads(line)
            r = s.loc[g['molecule_id']]
            want = heavy_of_formula(r.truth_formula)
            tm = Chem.MolFromSmiles(r.truth_smiles)
            cnt, first, mol_of = Counter(), {}, {}
            pos = 0
            for pf in g['per_form']:
                for smi in pf['smiles']:
                    m = Chem.MolFromSmiles(smi)
                    if m is None:
                        continue
                    comp_n += 1
                    comp_ok += heavy(m) == want
                    k = metric_key(smi)
                    if not k:
                        continue
                    cnt[k] += 1
                    if k not in first:
                        first[k], mol_of[k] = pos, m
                    pos += 1
            if cnt and tm is not None:
                top = sorted(cnt, key=lambda k: (-cnt[k], first[k]))[0]
                tcs.append(DataStructs.TanimotoSimilarity(fp(mol_of[top]), fp(tm)))
            else:
                tcs.append(np.nan)
        t = np.array([x for x in tcs if not np.isnan(x)])
        res[name] = dict(n_mol=len(tcs), n_with_top1=int(len(t)), n_valid_gen=comp_n,
                         heavy_formula_match_rate=round(comp_ok / comp_n, 4) if comp_n else None,
                         top1_tc_median=round(float(np.median(t)), 3) if len(t) else None,
                         top1_tc_p90=round(float(np.quantile(t, 0.9)), 3) if len(t) else None,
                         top1_tc_ge_0_7=int((t >= 0.7).sum()), top1_tc_eq_1=int((t >= 0.999).sum()))
        print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
