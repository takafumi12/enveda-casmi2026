"""PROP-036 A2: p036_denovo.py の生成 list を casmi.metric の key で採点する (自前の InChIKey 比較は書かない)。

並べ方 2 通り:
  b431 : 式の順 (頻度表の上位から) に各式の list (式ごとに予測 FP との Tanimoto 降順) をつなぐ。1 本目 = b431 が 2 位に入れるもの
  sim  : 3 式の生成をまとめて Tanimoto 降順 (式をまたいで並べ直す)
指標: hit@1/@5/@25・MRR@25 (生成 list 単独)、式の当たり (正解の式が上位 3 にあるか)、1 本目の Tanimoto で切ったときの
hit@1 と対象の割合 (差し込み条件の候補)。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p036_score.py --set <set.parquet> --gen <gen dir> --out <evidence dir>
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import dedupe_candidates, metric_key, rank_of_truth, rdkit_version_ok


def ordered(rec, mode):
    if mode == 'b431':
        return [s for e in rec['per_form'] for s in e['smiles']]
    pairs = [(sim, k, j, s) for k, e in enumerate(rec['per_form']) for j, (s, sim) in enumerate(zip(e['smiles'], e['sims']))]
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    return [p[3] for p in pairs]


def top_sim(rec, mode):
    if mode == 'b431':
        for e in rec['per_form']:
            if e['sims']:
                return e['sims'][0]
        return np.nan
    s = [x for e in rec['per_form'] for x in e['sims']]
    return max(s) if s else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--gen', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    assert rdkit_version_ok()
    os.makedirs(a.out, exist_ok=True)
    st = pd.read_parquet(a.set).set_index('molecule_id')
    recs = [json.loads(l) for l in open(os.path.join(a.gen, 'gen.jsonl'))]
    assert recs, 'gen.jsonl が空'
    rows = []
    for rec in recs:
        r = st.loc[rec['molecule_id']]
        tk = {r.truth_key}
        row = dict(molecule_id=rec['molecule_id'], form_rank=int(r.form_rank), form_in3=bool(1 <= r.form_rank <= 3),
                   n_gen=sum(len(e['smiles']) for e in rec['per_form']), secs=rec['secs'],
                   n_err=sum(e['error'] is not None for e in rec['per_form']))
        for mode in ('b431', 'sim'):
            lst = dedupe_candidates(ordered(rec, mode), k=25)   # 提出と同じ: stereo 除去 + metric key で重複除去、25 本
            rk = rank_of_truth(lst, tk)
            row[f'{mode}_rank'] = rk or 0
            row[f'{mode}_top_sim'] = top_sim(rec, mode)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(a.out, 'per_molecule.parquet'))
    n_mol = len(df)
    assert df.n_gen.sum() > 0, '生成 0 件 (配線を疑う)'
    out = dict(set=os.path.basename(a.set), n_mol=n_mol, n_set=len(st),
               formula_in_top3=float(df.form_in3.mean()), mean_s_per_mol=float(df.secs.mean()),
               frac_mol_no_gen=float((df.n_gen == 0).mean()), pair_errors=int(df.n_err.sum()), modes={})
    for mode in ('b431', 'sim'):
        rk = df[f'{mode}_rank'].values
        m = dict(hit1=float((rk == 1).mean()), hit5=float(((rk >= 1) & (rk <= 5)).mean()),
                 hit25=float((rk >= 1).mean()), mrr25=float(np.where(rk > 0, 1.0 / np.maximum(rk, 1), 0).mean()),
                 hit1_given_form_in3=float((rk[df.form_in3.values] == 1).mean()) if df.form_in3.any() else None,
                 hit1_given_form_miss=float((rk[~df.form_in3.values] == 1).mean()) if (~df.form_in3).any() else None)
        ts = df[f'{mode}_top_sim'].values
        m['by_top_sim'] = {}
        for q in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7):
            sel = ts >= q
            m['by_top_sim'][str(q)] = dict(frac=float(sel.mean()), hit1=float((rk[sel] == 1).mean()) if sel.any() else None)
        out['modes'][mode] = m
    json.dump(out, open(os.path.join(a.out, 'score.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
