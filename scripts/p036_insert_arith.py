"""PROP-036 A3: de novo 1 本を k 位に差し込むときの損得の算術 (順位分布から事前に計算できる — memory fixed-slot-insertion-dilution)。

損 L(k) = Σ_{r=k}^{24} P(r)·(1/r − 1/(r+1)) + P(25)·(1/25)   (k 位以下が 1 つ下がる、25 位は押し出される)
得 G(k) = P(正解が 25 位以内に無い) · h · (1/k)              (h = de novo の 1 本目が正解の率、正解が list にあれば
                                                            de novo は重複除去で正解になり得ない)
損益分岐 h*(k) = k · L(k) / P(absent)
順位分布の出所:
  own_<panel>  : 自前 F100+R1 (judge_f100r1/s_all、t0 抽出) の J-alt / J-np / J-c1。lib_top (分子の lib_max の最大) の条件つきも
  atk_e180_<v> : 攻め系統 (b421 実走・v180) の Enveda-180 外部 panel 400 分子 (PROP-033 p033-parts、全分子 pool 外)
--denovo に p036_score の json を渡すと、集合ごとの実測 h で得を入れる。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p036_insert_arith.py --out experiments/evidence/p036-arith/ [--denovo <json>]
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KS = (2, 3, 5, 10)


def loss(ranks, k):
    """ranks: 1..25 は順位、0 は 25 位以内に無い。"""
    r = np.asarray(ranks)
    l = np.where((r >= k) & (r <= 24), 1.0 / np.maximum(r, 1) - 1.0 / (r + 1), 0.0)
    l = l + np.where(r == 25, 1 / 25, 0.0)
    return float(l.mean())


def summarize(name, ranks, h_grid=(0.05, 0.10, 0.20, 0.30)):
    r = np.asarray(ranks)
    out = dict(name=name, n_mol=len(r), mrr25=float(np.where(r > 0, 1.0 / np.maximum(r, 1), 0).mean()),
               p_rank1=float((r == 1).mean()), p_absent=float((r == 0).mean()), by_k={})
    for k in KS:
        L = loss(r, k)
        pa = out['p_absent']
        out['by_k'][k] = dict(loss=L, p_ge_k=float(((r >= k) & (r <= 25)).mean()),
                             h_breakeven=(k * L / pa) if pa > 0 else None,
                             net={str(h): pa * h / k - L for h in h_grid})
    return out


def own_ranks():
    t = pd.read_parquet(os.path.join(ROOT, 'data/processed/p010/truth_pc_v2/truth_pc.parquet'))
    t = t[t.set.isin(['J-alt', 'J-np', 'J-c1'])]
    c = pd.read_parquet(os.path.join(ROOT, 'data/processed/p020/judge_f100r1/s_all/t0/cands_s0.parquet'))
    c = c[c.key.notna()].sort_values(['qid', 'pos'])
    lists = c.groupby('qid').key.apply(list).to_dict()
    feat = pd.read_parquet(os.path.join(ROOT, 'data/processed/p020/f100/features_molecule.parquet'), columns=['qid', 'lib_max'])
    libtop = feat.groupby('qid').lib_max.max().to_dict()
    rows = []
    for r in t.itertuples():
        keys = set(r.truth_keys)
        lst = lists.get(r.qid, [])[:25]   # 候補表は採点と同じ metric key・重複除去済み (pos 順)
        rk = next((i + 1 for i, k in enumerate(lst) if k in keys), 0)
        rows.append(dict(qid=r.qid, panel=r.set, cls=r.cls, rank=rk, lib_top=libtop.get(r.qid, 0.0)))
    df = pd.DataFrame(rows)
    assert (df.groupby('panel').size() > 0).all()
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--denovo', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = dict(formula='L(k)=Σ_{r=k}^{24}P(r)(1/r−1/(r+1))+P(25)/25, G=P(absent)·h/k, h*=k·L/P(absent)', systems=[])
    own = own_ranks()
    own.to_parquet(os.path.join(a.out, 'own_ranks.parquet'))
    for p in ['J-alt', 'J-np', 'J-c1']:
        res['systems'].append(summarize(f'own_{p}', own[own.panel == p]['rank']))
    ja = own[own.panel == 'J-alt']
    for tau in (0.5, 0.7, 0.9):
        sub = ja[ja.lib_top < tau]
        s = summarize(f'own_J-alt_libtop<{tau}', sub['rank'])
        s['frac_of_panel'] = len(sub) / len(ja)
        s['p_nowhere_in_gate'] = float((sub.cls == 'nowhere').mean())
        res['systems'].append(s)
    rk = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p033-parts/ranks_e180_400.parquet'))
    for v in ['b421_real', 'v180']:
        r = rk[v].values
        res['systems'].append(summarize(f'atk_e180_{v}', np.where(r > 25, 0, r)))
    if a.denovo:
        d = json.load(open(a.denovo))
        res['denovo_measured'] = d
    json.dump(res, open(os.path.join(a.out, 'arith.json'), 'w'), indent=1, ensure_ascii=False)
    for s in res['systems']:
        line = ' '.join(f"k{k}: L={v['loss']:.4f} h*={v['h_breakeven'] if v['h_breakeven'] is None else round(v['h_breakeven'], 3)}"
                        for k, v in s['by_k'].items())
        print(f"{s['name']:<26} n={s['n_mol']:4d} mrr={s['mrr25']:.3f} p1={s['p_rank1']:.3f} absent={s['p_absent']:.3f} | {line}")


if __name__ == '__main__':
    main()
