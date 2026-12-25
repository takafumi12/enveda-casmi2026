"""PROP-036 (review B2・R9): 生成の当たりを「MIST の学習に入った構造か」で分け、正解 key の取り方の差を確かめる。

MSG の構造は MassSpecGym.tsv (1.0、MIST mist_msg.pt の学習元) の SMILES を casmi.metric の metric_key にして照合 (p003 の msg_keys と同じ key)。
  in_msg_any   : MSG の全 fold のどこかにある
  in_msg_train : MSG の fold == 'train' にある (MIST が学習した構造)
R9: p036_score は正解 key 1 つ (metric_key(truth_smiles))。J の集合は truth_pc の truth_keys (集合) でも照合し、hit の差を数える。
出力: <evidence>/msg_split.json と per_molecule_msg.parquet (分子ごとの flag と順位)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p036_msg_split.py
"""
import json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import dedupe_candidates, rank_of_truth, rdkit_version_ok

EVD = os.path.join(ROOT, 'experiments/evidence/p036-denovo')
SETS = ['jalt_nowhere', 'jalt_pconly', 'e180_400']


def clopper_upper(k, n, a=0.05):
    from scipy.stats import beta
    return float(beta.ppf(1 - a / 2, k + 1, n - k)) if k < n else 1.0


def main():
    assert rdkit_version_ok()
    mk = pd.read_parquet(os.path.join(ROOT, 'data/processed/p003/msg_keys.parquet'))   # smiles → metric key (p003_msg_overlap.py)
    kmap = dict(zip(mk.smiles, mk.key))
    msg = pd.read_csv(os.path.join(ROOT, 'data/external/massspecgym/MassSpecGym.tsv'), sep='\t', usecols=['smiles', 'fold'])
    msg['key'] = msg.smiles.map(kmap)
    assert msg.key.notna().mean() > 0.99, msg.key.notna().mean()
    k_any = set(msg.key.dropna()); k_train = set(msg.key[msg.fold == 'train'].dropna())
    tp = pd.read_parquet(os.path.join(ROOT, 'data/processed/p010/truth_pc_v2/truth_pc.parquet'), columns=['qid', 'truth_keys'])
    tkeys = {q: set(k) for q, k in zip(tp.qid, tp.truth_keys)}
    rows = []
    for s in SETS:
        st = pd.read_parquet(os.path.join(ROOT, 'data/processed/p036/sets', f'{s}.parquet')).set_index('molecule_id')
        pm = pd.read_parquet(os.path.join(EVD, s, 'per_molecule.parquet')).set_index('molecule_id')
        for l in open(os.path.join(ROOT, 'data/processed/p036/gen', s, 'gen.jsonl')):
            rec = json.loads(l); mid = rec['molecule_id']
            key = st.loc[mid, 'truth_key']
            ks = tkeys.get(mid, {key})
            lst = dedupe_candidates([x for e in rec['per_form'] for x in e['smiles']], k=25)
            r_set = rank_of_truth(lst, ks) or 0
            rows.append(dict(set=s, molecule_id=mid, rank=int(pm.loc[mid, 'b431_rank']), rank_keyset=r_set,
                             in_msg_any=key in k_any or bool(ks & k_any), in_msg_train=key in k_train or bool(ks & k_train)))
    d = pd.DataFrame(rows)
    d.to_parquet(os.path.join(EVD, 'per_molecule_msg.parquet'))
    out = dict(msg_source='MassSpecGym.tsv (1.0) の SMILES → metric_key (data/processed/p003/msg_keys.parquet)',
               n_msg_keys_any=len(k_any), n_msg_keys_train=len(k_train),
               r9_rank_diff_molecules=int((d['rank'] != d.rank_keyset).sum()), by={})
    for col in ('in_msg_any', 'in_msg_train'):
        for flag in (False, True):
            sub = d[d[col] == flag]
            k = int((sub['rank'] == 1).sum()); n = len(sub)
            out['by'][f'{col}={flag}'] = dict(n=n, hit1=k, hit1_rate=k / n if n else None, hit1_ci95_upper=clopper_upper(k, n) if n else None,
                                              hit25=int((sub['rank'] > 0).sum()),
                                              per_set={s: [int(((sub.set == s) & (sub['rank'] == 1)).sum()), int((sub.set == s).sum())] for s in SETS})
    k = int((d['rank'] == 1).sum())
    out['all'] = dict(n=len(d), hit1=k, hit1_ci95_upper=clopper_upper(k, len(d)))
    json.dump(out, open(os.path.join(EVD, 'msg_split.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
