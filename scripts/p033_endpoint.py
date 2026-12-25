"""PROP-033 S2' (追加レビュー §2.4 B1 b・B5): 変種 v180・A を、同じ panel で本物を全セル実走した出力と比べる。

合格 (実行前に固定、ledger p033-parts-prereg): 上位 25 (stereo 除去 + metric key で重複除去した key 列) の完全一致 ≥ 95% の分子
かつ |ΔMRR@25| ≤ 0.003。あわせて engine 2 の同一設定 2 回 (変種の run の eng_lists.json と実走の eng_lists.json) の差を p1 の床として記録。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p033_endpoint.py --panel mb116 --parts <parts の working> \
         --real-v180 <実走 v180 の working> --real-b421 <実走 b421 の working> --out experiments/evidence/p033-parts/
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import dedupe_candidates, metric_key, rdkit_version_ok

MATCH_MIN, DMRR_MAX = 0.95, 0.003
_kc = {}


def keys_of(s):
    out = []
    for g in dedupe_candidates([x for x in str(s).split(';') if x and x != 'CCO'], 25):
        if g not in _kc:
            _kc[g] = metric_key(g)
        out.append(_kc[g])
    return out


def mrr(lists, tk):
    return float(np.mean([1.0 / (lists[m].index(tk[m]) + 1) if tk[m] in lists[m] else 0.0 for m in tk]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True); ap.add_argument('--parts', required=True)
    ap.add_argument('--real-v180', required=True); ap.add_argument('--real-b421', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    assert rdkit_version_ok()
    truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', a.panel, 'truth.parquet'))
    tk = dict(zip(truth.molecule_id, truth.key))
    var = pd.read_parquet(os.path.join(a.parts, 'p033_variants.parquet'))
    res, bad = {}, []
    for vname, real in (('v180', a.real_v180), ('A', a.real_b421)):
        s = pd.read_csv(os.path.join(real, 'submission.csv'))
        R = {str(m): keys_of(x) for m, x in zip(s.molecule_id, s.smiles) if str(m) in tk}
        g = var[var.variant == vname]
        V = {str(m): keys_of(x) for m, x in zip(g.molecule_id, g.smiles) if str(m) in tk}
        assert set(R) == set(V) == set(tk), (vname, len(R), len(V), len(tk))
        match = float(np.mean([R[m] == V[m] for m in tk]))
        d = mrr(V, tk) - mrr(R, tk)
        res[vname] = dict(n_mol=len(tk), top25_exact_match=match, mrr_variant=mrr(V, tk), mrr_real=mrr(R, tk), d_mrr=d)
        if match < MATCH_MIN or abs(d) > DMRR_MAX:
            bad.append(vname)
    # B5: engine 2 (v180 の設定) の同一設定 2 回の差
    e1 = json.load(open(os.path.join(a.parts, 'eng_lists.json'))); e2 = json.load(open(os.path.join(a.real_v180, 'eng_lists.json')))
    com = sorted(set(e1) & set(e2))
    res['engine2_rerun_floor'] = dict(n_mol=len(com), touched_top40=sum(e1[m]['keys'][:40] != e2[m]['keys'][:40] for m in com),
                                      top1_diff=sum(e1[m]['keys'][:1] != e2[m]['keys'][:1] for m in com))
    res['thresholds'] = dict(top25_exact_match_min=MATCH_MIN, abs_d_mrr_max=DMRR_MAX)
    res['pass'] = not bad; res['fail'] = bad
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f'endpoint_{a.panel}.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
