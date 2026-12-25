"""PROP-128 段 0 の検査 (.venv、CPU 数分)。
  --stage k1id --lane e180_400 : identity (H1・B1・R6)。注入の器 (P128_MODE=identity = 元の窓を SMILES の経路で、生成はそのまま) の M と、
        9 lane の capture (p112/e1/dprime/<lane>、pid の経路) の M を行ごとに突き合わせ、列ごとの一致率を出す (ずれる列を表に)
  --stage k5 --lane e180_400   : NB の時間。注入 (A の集合、生成なし) の loop のセルの秒 vs 元の e1 の loop の秒 (同じ機械・同じ lane)、
        T4 の比 k 1.92〜3.15 で hidden の ~400 分子に写す
出力: experiments/evidence/p128-k/<stage>_<lane>.json
"""
import argparse, glob, json, os, pickle

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
PR = os.path.join(MAIN, 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p128-k')
K_T4 = (1.92, 3.15)                 # 手元 3090 → Kaggle T4 の時間の比 (PROP-121・125 の実測の幅)
N_HIDDEN = 400


def cap(path):
    p = glob.glob(os.path.join(path, '**/p111_feats.pkl'), recursive=True)
    assert len(p) == 1, (path, p)
    return pickle.load(open(p[0], 'rb'))


def run_json(path):
    return json.load(open(os.path.join(path, 'run.json')))


def stage_k1id(lane):
    import numpy as np
    A = cap(os.path.join(PR, 'p112/e1/dprime', lane))
    B = cap(os.path.join(PR, 'p128/k1', f'id_{lane}'))
    assert A['cols'] == B['cols'], '列名が違う'
    cols = A['cols']
    pidB = B['p128']['pid']
    n_rows = n_mol = 0; bad_align = []
    eq = np.zeros(len(cols)); tot = 0; maxd = np.zeros(len(cols))
    eq_gen = np.zeros(len(cols)); tot_gen = 0
    for m, a in A['mol'].items():
        b = B['mol'].get(m)
        if b is None:
            bad_align.append((m, 'B に無い')); continue
        pa = np.asarray(a['pid']); npool = int((pa >= 0).sum())
        pb = np.asarray(pidB[m])
        ka, kb = list(a['key']), list(b['key'])
        if not (np.array_equal(pa[:npool], pb) and len(ka) == len(kb)):
            bad_align.append((m, 'pid・本数', npool, len(pb), len(ka), len(kb))); continue
        Ma, Mb = np.asarray(a['M'], np.float64), np.asarray(b['M'], np.float64)
        same = (np.abs(Ma - Mb) <= 1e-5 + 1e-5 * np.abs(Ma)) | (np.isnan(Ma) & np.isnan(Mb))
        eq += same[:npool].sum(0); tot += npool
        eq_gen += same[npool:].sum(0); tot_gen += len(ka) - npool
        maxd = np.maximum(maxd, np.nanmax(np.abs(Ma - Mb), 0))
        n_mol += 1; n_rows += len(ka)
        kmis = sum(x != y for x, y in zip(ka[:npool], kb[:npool]))
        if kmis:
            bad_align.append((m, 'key の違い (score_key の再計算)', kmis))
    rate = eq / max(tot, 1); rate_g = eq_gen / max(tot_gen, 1)
    tab = sorted([dict(col=c, rate_pool=round(float(rate[j]), 4), rate_gen=round(float(rate_g[j]), 4), maxd=float(maxd[j]))
                  for j, c in enumerate(cols)], key=lambda d: d['rate_pool'])
    out = dict(lane=lane, n_mol=n_mol, n_rows=n_rows, pool_rows=int(tot), gen_rows=int(tot_gen), stats=B['p128']['stats'],
               n_bad_align=len(bad_align), bad_align=bad_align[:30],
               n_cols=len(cols), n_cols_rate_lt_0999=int((rate < 0.999).sum()), n_cols_gen_rate_lt_0999=int((rate_g < 0.999).sum()),
               cols_lt_0999=[d for d in tab if d['rate_pool'] < 0.999 or d['rate_gen'] < 0.999], all=tab)
    return out


def stage_k5(lane):
    import numpy as np
    a = run_json(os.path.join(PR, 'p112/e1/dprime', lane)); b = run_json(os.path.join(PR, 'p128/k5', f'set_{lane}'))
    la = [c for c in a['cells'] if c['head'].startswith('# all molecules')]; lb = [c for c in b['cells'] if c['head'].startswith('# all molecules')]
    assert len(la) == 1 and len(lb) == 1 and b['ok'], 'loop のセル'
    B = cap(os.path.join(PR, 'p128/k5', f'set_{lane}'))
    nmol = len(B['mol']); ok = B['p128']['ok']
    n_in = int(sum(len(v) for v in ok.values())); n_fail = int(sum((~np.asarray(v)).sum() for v in ok.values()))
    per = np.array(list(B['p128']['secs'].values()))
    s_loop = lb[0]['secs']
    est = [round(s_loop / nmol * N_HIDDEN * k / 3600, 3) for k in K_T4]
    return dict(lane=lane, n_mol=nmol, loop_s_orig=la[0]['secs'], loop_s_inject=s_loop, setup_s_inject=round(b['secs'] - s_loop, 1),
                per_mol_s=dict(mean=float(per.mean()), p50=float(np.median(per)), p95=float(np.percentile(per, 95)), max=float(per.max())),
                cands_in=n_in, cands_fail=n_fail, stats=B['p128']['stats'],
                t4_hours_400mol=est, reading='δ の特徴のセルは元の e1 に足す 1 つのセル (A と e1 の後)。T4 の時間 = 手元の loop の秒 × k (1.92〜3.15)。'
                '既存の NB ~6.0 h [推] + これ で線 7.5 h と比べる')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['k1id', 'k5'])
    ap.add_argument('--lane', default='e180_400')
    a = ap.parse_args()
    out = stage_k1id(a.lane) if a.stage == 'k1id' else stage_k5(a.lane)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, f'{a.stage}_{a.lane}.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in ('all', 'bad_align')}, ensure_ascii=False, default=str)[:3000])
