"""PROP-086 計器の precheck で止まった件の調べ (司令の指示 2026-10-20、規則 rules_s1c は変えない)。
1. 枠の 25 本の順の入れ替わりが僅差の組だけで起きているか: 手元の枠 (commit12 の pc_lists.json の点 = z(f.z) + 0.25·pop) で、
   Kaggle の順と逆転した組の点差を、逆転しなかった隣どうしの組の点差の分布と比べる (Kaggle の点は log に無いので手元の点で)
2. 悲観側の感度: 順の違いを最悪のずれとみなし m = 6/12 を rules_s1c の on_drift の式に入れた D′・τ・帯
出力: experiments/evidence/p086-u7/web_order.json (分子の id は出さない)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p086_web_order.py
"""
import json, math, os, re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
W_MH, PI, QW = 0.788, 0.33, 0.23


def main():
    A = json.load(open(os.path.join(ROOT, 'data/processed/p086/e2p84/e2k25/visible/p086_agree.json')))
    L = open(os.path.join(ROOT, 'data/processed/p086/web_v2/kernel_log.txt'), errors='replace').read()
    line = [l for l in L.splitlines() if '[p086] AGREE_DIGEST' in l][-1]
    body = re.split(r'\[p086\] AGREE_DIGEST ', line, maxsplit=1)[1].strip()
    K = json.loads(body[:body.rfind('}') + 1].replace('\\"', '"'))
    pc = json.load(open(os.path.join(ROOT, 'data/processed/p033/local/commit12/kroot/kaggle/working/pc_lists.json')))
    inv_gaps, adj_gaps_ok, n_inv_pairs = [], [], 0
    for m in A:
        a, k = A[m]['inj'], K[m]['inj']
        assert a == pc[m]['pc'][:len(a)], '手元の注入の順 = 手元の枠の順'
        sc = dict(zip(pc[m]['pc'], pc[m]['pc_fz']))
        pk = {s: i for i, s in enumerate(k)}
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                if pk[a[i]] > pk[a[j]]:          # Kaggle で逆転した組
                    n_inv_pairs += 1
                    inv_gaps.append(abs(sc[a[i]] - sc[a[j]]))
        for i in range(len(a) - 1):              # 逆転しなかった隣どうし
            if pk[a[i]] < pk[a[i + 1]]:
                adj_gaps_ok.append(abs(sc[a[i]] - sc[a[i + 1]]))
    inv, ok = np.array(inv_gaps), np.array(adj_gaps_ok)
    pct = [float((ok <= g).mean()) for g in inv]           # 逆転した組の点差が、逆転しなかった隣の組の点差の分布の何 % 点か
    out = dict(n_inverted_pairs=n_inv_pairs, inverted_gap=dict(max=float(inv.max()), median=float(np.median(inv)), values=sorted(map(float, inv))),
               adjacent_ok_gap=dict(n=int(len(ok)), q05=float(np.quantile(ok, .05)), q25=float(np.quantile(ok, .25)), median=float(np.median(ok)), min=float(ok.min())),
               inverted_gap_percentile_in_adjacent_ok=sorted(pct),
               note='点 = 手元の枠の z(f.z) + 0.25·pop (cell 11 の並べた点)。Kaggle の点は log に無い')
    G = json.load(open(os.path.join(ROOT, 'experiments/evidence/p086-u7/g0.json')))
    Lp = G['layers']['P+']
    e_adj = W_MH * Lp['E180_MH']['dmrr'] + (1 - W_MH) * Lp['E180_noMH']['dmrr']
    hw, se = G['h_w']['h_w'], G['forecast']['se_lb']
    m = 6 / 12
    D = {f: f * e_adj + (1 - f) * PI * QW * hw for f in (0.25, 0.40, 0.52)}
    Dp = {f: f * e_adj * (1 - m) + (1 - f) * PI * (QW * (1 - m) + (1 - QW) * m) * hw for f in (0.25, 0.40, 0.52)}
    tau = 0.3 * abs(D[0.40] - Dp[0.40]); s = math.sqrt(se ** 2 + tau ** 2)
    out['pessimistic_m05'] = dict(m=m, D=D, D_prime=Dp, tau=tau, center=0.3 * Dp[0.40], band=[0.1 * Dp[0.25] - 2 * s, 0.6 * Dp[0.52] + 2 * s],
                                  any_negative=any(v < 0 for v in Dp.values()))
    json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p086-u7/web_order.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != 'inverted_gap'}, ensure_ascii=False)[:1500])
    print('inverted gaps', out['inverted_gap'])


if __name__ == '__main__':
    main()
