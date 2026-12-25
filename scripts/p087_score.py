"""PROP-087: 生成物 (gen.jsonl) を casmi.metric の key で採点する (hit@1・hit@10・層別・線の判定)。

入力の 1 行 = {"molecule_id": …, "formula_mode": "a"|"b"|"shuffle", "per_form": [{"formula": …, "smiles": [...]}, …],
              "n_valid": …, "error": …}。1 位の決め方 (prereg): 候補を metric key で束ね、出た回数の降順 (同数は最初に出た順。
式 (b) は 3 式ぶんをまとめ、同数のときは式の順位の高い方)。prereg の規則に無い並べ方はしない。
線 (rules.json): 段 1 の閉じる h(a) ≤ 12/249、段 2 の開く h(b) ≥ 13/249 など。この script は件数と線の当否を出すだけで、
判定の文は書かない。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p087_score.py --set data/processed/p087/sets/A.parquet \\
         --gen data/processed/p087/gen/A_a/gen.jsonl --out experiments/evidence/p087-g0/A_a.json [--label A:a]
"""
import argparse, json, os, sys
from collections import Counter
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import metric_key, rdkit_version_ok
from scipy.stats import beta


def ci95(k, n):
    lo = float(beta.ppf(0.025, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    return [round(lo, 4), round(hi, 4)]


def rank_keys(per_form):
    """prereg の並べ方: (出た回数, 式の順位の高さ, 初出の早さ) の順。key → (count, best_form_idx, first_pos)。"""
    cnt, first, bestf = Counter(), {}, {}
    pos = 0
    for fi, pf in enumerate(per_form or []):
        for smi in (pf.get('smiles') or []):
            k = metric_key(smi)
            if not k:
                continue
            cnt[k] += 1
            if k not in first:
                first[k], bestf[k] = pos, fi
            else:
                bestf[k] = min(bestf[k], fi)
            pos += 1
    return [k for k, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], bestf[kv[0]], first[kv[0]]))], cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--gen', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--label', default='')
    ap.add_argument('--per-molecule', default='', help='分子ごとの表を書く parquet (任意)')
    a = ap.parse_args()
    assert rdkit_version_ok()
    s = pd.read_parquet(a.set).set_index('molecule_id')
    gen = [json.loads(l) for l in open(a.gen) if l.strip()]
    assert gen, f'gen が空: {a.gen}'
    seen = set()
    recs = []
    for g in gen:
        mid = g['molecule_id']
        assert mid in s.index, f'集合に無い分子: {mid}'
        assert mid not in seen, f'重複: {mid}'
        seen.add(mid)
        r = s.loc[mid]
        order, cnt = rank_keys(g.get('per_form'))
        rank = (order.index(r.truth_key) + 1) if r.truth_key in order else 0
        recs.append(dict(molecule_id=mid, rank=rank, n_valid=int(sum(cnt.values())), n_unique=len(order),
                         truth_in_forms=bool(r.truth_formula in list(r.forms)) if a.label.endswith(':b') else None,
                         max_tc_msg_train=float(r.max_tc_msg_train) if 'max_tc_msg_train' in s.columns else np.nan,
                         error=g.get('error')))
    d = pd.DataFrame(recs)
    miss = sorted(set(s.index) - seen)
    n = len(s)
    assert len(d) + len(miss) == n
    # 「外れ」(有効 0 本・例外) は分母に残す (prereg)
    hit1 = int((d['rank'] == 1).sum()); hit10 = int(((d['rank'] >= 1) & (d['rank'] <= 10)).sum())
    out = dict(label=a.label, set=os.path.basename(a.set), gen=a.gen, n=n, n_scored=len(d), n_missing=len(miss),
               n_zero_valid=int((d.n_valid == 0).sum()), zero_valid_frac=round(float((d.n_valid == 0).mean()), 4),
               hit1=hit1, hit1_rate=round(hit1 / n, 4), hit1_ci95=ci95(hit1, n),
               hit10=hit10, hit10_rate=round(hit10 / n, 4),
               n_valid_median=float(np.median(d.n_valid)), n_unique_median=float(np.median(d.n_unique)))
    if 'max_tc_msg_train' in s.columns and d.max_tc_msg_train.notna().any():
        far = d[d.max_tc_msg_train < 0.7]
        out['far_tc_lt_0_7'] = dict(n=len(far), hit1=int((far['rank'] == 1).sum()),
                                    hit1_rate=round(float((far['rank'] == 1).mean()), 4) if len(far) else None)
    if miss:
        out['missing_ids'] = miss[:20]
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)
    if a.per_molecule:
        os.makedirs(os.path.dirname(a.per_molecule), exist_ok=True)
        d.to_parquet(a.per_molecule)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
