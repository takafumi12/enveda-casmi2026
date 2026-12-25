"""PROP-087 段 0 の判定: 同一性 (identity.json) + hit の一致 + 並べ替えとの差を、prereg の線と突き合わせる。

線 (experiments/evidence/p087-prereg/rules.json、v2):
  ① 部分式の一致 (Jaccard) の平均 ≥ 0.99 かつ 0.95 未満の分子が 5% 以下
  ② encoder の 4096 次元 FP の cosine ≥ 0.999 の分子が 95% 以上
  ③ |h_repo − h_own| ≤ 0.03 (hit@1) かつ 分子ごとの hit@10 の一致 ≥ 0.90
  並べ替え: h(P0 本物) − h(P0 並べ替え) ≥ 10/200 (5 点)。満たさなければ閉じる
出力: experiments/evidence/p087-s0/stage0.json (各条件の値と当否、段 1 に進むか)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p087_stage0.py \\
         --repo <P0repo の score json> --own <P0own> --shuffle <P0shuf> --identity experiments/evidence/p087-s0/identity.json
"""
import argparse, json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EVD = os.path.join(ROOT, 'experiments/evidence/p087-s0')


def per_mol(path):
    d = pd.read_parquet(path)
    return d.set_index('molecule_id')['rank']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo-pm', required=True, help='repo 経路の分子ごとの表 (p087_score の --per-molecule)')
    ap.add_argument('--own-pm', required=True)
    ap.add_argument('--shuffle-pm', required=True)
    ap.add_argument('--repo-json', required=True)
    ap.add_argument('--own-json', required=True)
    ap.add_argument('--shuffle-json', required=True)
    ap.add_argument('--identity', default=os.path.join(EVD, 'identity.json'))
    ap.add_argument('--out', default=os.path.join(EVD, 'stage0.json'))
    a = ap.parse_args()
    idn = json.load(open(a.identity))
    sub = idn['subformula_all']; enc = idn['per_molecule_all']
    jac = [s['jaccard'] for s in sub if s.get('ok')]
    cos = [e['cos_fp'] for e in enc if e.get('ok')]
    c1 = dict(jaccard_mean=float(np.mean(jac)), n_lt_0_95=int(sum(j < 0.95 for j in jac)), n=len(jac),
              frac_lt_0_95=float(np.mean([j < 0.95 for j in jac])))
    c1['pass'] = bool(c1['jaccard_mean'] >= 0.99 and c1['frac_lt_0_95'] <= 0.05)
    c2 = dict(cos_mean=float(np.mean(cos)), cos_min=float(min(cos)), n_ge_0_999=int(sum(c >= 0.999 for c in cos)),
              frac_ge_0_999=float(np.mean([c >= 0.999 for c in cos])), n=len(cos))
    c2['pass'] = bool(c2['frac_ge_0_999'] >= 0.95)
    R, O, S = [json.load(open(p)) for p in (a.repo_json, a.own_json, a.shuffle_json)]
    rr, oo, ss = per_mol(a.repo_pm), per_mol(a.own_pm), per_mol(a.shuffle_pm)
    both = sorted(set(rr.index) & set(oo.index))
    h10_r = (rr[both] >= 1) & (rr[both] <= 10)
    h10_o = (oo[both] >= 1) & (oo[both] <= 10)
    c3 = dict(n_common=len(both), hit1_repo=int((rr[both] == 1).sum()), hit1_own=int((oo[both] == 1).sum()),
              hit1_rate_repo=float((rr[both] == 1).mean()), hit1_rate_own=float((oo[both] == 1).mean()),
              hit10_agree=float((h10_r == h10_o).mean()))
    c3['abs_diff_hit1'] = abs(c3['hit1_rate_repo'] - c3['hit1_rate_own'])
    c3['pass'] = bool(c3['abs_diff_hit1'] <= 0.03 and c3['hit10_agree'] >= 0.90)
    n_set = O['n']
    sh = dict(n=n_set, hit1_own=O['hit1'], hit1_shuffle=S['hit1'], diff_points=O['hit1'] - S['hit1'],
              line=f'≥ 10/{n_set} (5 点)', hit1_rate_own=O['hit1_rate'], hit1_rate_shuffle=S['hit1_rate'])
    sh['pass'] = bool(sh['diff_points'] >= round(0.05 * n_set))
    out = dict(rules='experiments/evidence/p087-prereg/rules.json (v2)',
               c1_subformula=c1, c2_encoder=c2, c3_hit_agreement=c3, shuffle=sh,
               repo_summary=R, own_summary=O, shuffle_summary=S,
               go_stage1=bool(c1['pass'] and c2['pass'] and c3['pass'] and sh['pass']))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if not k.endswith('_summary')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
