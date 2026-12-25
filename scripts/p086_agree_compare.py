"""PROP-086 段 1 ③: 環境のずれの計器 (規則 experiments/evidence/p086-prereg/rules_s1c.json、digest を開く前に固定)。
手元の可視 12 分子の合意の表と、Kaggle の commit の log の '[p086] AGREE_DIGEST' を比べ、ずれの判定と D'・τ・予測を出す。
既定は PROP-084 採用後の U7 (手元の側 = p084 の土台の visible、--g0 = experiments/evidence/p086-u7/g0.json)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p086_agree_compare.py --kaggle-log <commit の log> [--g0 <g0.json>]
出力: experiments/evidence/p086-u7/agree_compare.json
"""
import argparse, json, math, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RULES = os.path.join(ROOT, 'experiments/evidence/p086-prereg/rules_s1c.json')
LOCAL = os.path.join(ROOT, 'data/processed/p086/e2p84/e2k25/visible/p086_agree.json')   # U7 (rules_u7 if_pass): 手元の側は p084 の土台の visible
LOCAL_P071 = os.path.join(ROOT, 'data/processed/p086/e2/e2k25/visible/p086_agree.json')
W_MH, PI, QW = 0.788, 0.33, 0.23
FS = (0.25, 0.40, 0.52)


def spearman(a, b):
    import numpy as np
    from scipy.stats import spearmanr
    return float(spearmanr(np.asarray(a), np.asarray(b)).correlation) if len(a) >= 3 else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kaggle-log', required=True)
    ap.add_argument('--g0', default=os.path.join(ROOT, 'experiments/evidence/p086-u7/g0.json'))   # U7: 判定と予測は p084 の再生だけから
    a = ap.parse_args()
    json.load(open(RULES))
    A = json.load(open(LOCAL))
    lines = [l for l in open(a.kaggle_log, errors='replace') if '[p086] AGREE_DIGEST' in l]
    assert lines, 'commit の log に AGREE_DIGEST が無い'
    body = re.split(r'\[p086\] AGREE_DIGEST ', lines[-1], maxsplit=1)[1].strip()
    K = json.loads(body[:body.rfind('}') + 1].replace('\\"', '"'))
    assert sorted(A) == sorted(K), ('分子の集合が違う', sorted(A), sorted(K))
    bad_inj = [m for m in A if A[m]['inj'] != K[m]['inj']]
    out = dict(n_mol=len(A), inj_mismatch=bad_inj)
    if bad_inj:
        out['verdict'] = 'stop: 注入の文字列が違う (PubChem 枠の環境差、判定しない)'
    else:
        def flag(T, m):
            return T[m]['rank'].get(T[m]['inj'][0], 99) <= 2
        m_flag = sum(flag(A, m) != flag(K, m) for m in A)
        pa = {(m, s): r for m in A for s, r in A[m]['rank'].items()}
        pk = {(m, s): r for m in K for s, r in K[m]['rank'].items()}
        both = sorted(set(pa) & set(pk))
        rho = spearman([pa[x] for x in both], [pk[x] for x in both])
        jac = len(set(pa) & set(pk)) / max(1, len(set(pa) | set(pk)))
        drift = bool(m_flag >= 2 or (not math.isnan(rho) and rho < 0.9) or jac < 0.8)
        out.update(m_flag=m_flag, rho=rho, n_pairs=len(both), jaccard=jac, drift=drift)
        G = json.load(open(a.g0))
        L = G['layers']['P+']
        e_adj = W_MH * L['E180_MH']['dmrr'] + (1 - W_MH) * L['E180_noMH']['dmrr']
        hw, se = G['h_w']['h_w'], G['forecast']['se_lb']
        D = {f: f * e_adj + (1 - f) * PI * QW * hw for f in FS}
        if drift:
            m = max(m_flag / 12, 1 - jac)
            Dp = {f: f * e_adj * (1 - m) + (1 - f) * PI * (QW * (1 - m) + (1 - QW) * m) * hw for f in FS}
            tau = 0.3 * abs(D[0.40] - Dp[0.40])
        else:
            m, Dp, tau = 0.0, D, 0.0
        s = math.sqrt(se ** 2 + tau ** 2)
        center = 0.3 * Dp[0.40]
        out.update(m=m, D=D, D_prime=Dp, tau=tau, forecast=dict(center=center, band=[0.1 * Dp[0.25] - 2 * s, 0.6 * Dp[0.52] + 2 * s],
                   line='standard (Δ1 ≥ +0.003)' if center >= 0.003 else 'relaxed (Δ1 > −0.003)'),
                   stop=any(v < 0 for v in Dp.values()))
        out['verdict'] = "stop: D' < 0 (提出しない)" if out['stop'] else ('drift: 予測を登録し直す' if drift else 'no drift: τ = 0 のまま')
    os.makedirs(os.path.join(ROOT, 'experiments/evidence/p086-u7'), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p086-u7/agree_compare.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
