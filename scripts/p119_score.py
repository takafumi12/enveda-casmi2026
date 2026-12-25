"""PROP-119 段 1b の集計 (`p119-s1`、.venv、CPU)。p119_alpha の rows (腕 × 分子の正解の順位) を規則 (experiments/evidence/p119-rule/rules.json) どおりに:
  主 = D3 中心 (0.2·G_C1 + 0.3·G_C2a + 0.3·G_C2b) の alpha_d − base、塊の paired bootstrap 2,000 回 (層ごとに独立に引いて足す)
  行 1〜3 (点推定を線と比べ、CI は 0 を含むかの確認)・C1 の守り (MM2-A の点 ≥ −0.006)・jnp_c1 の上端・MB32 の 1 分子抜き
  記述: 27 マス・層ごとの G と recall / in-25 の MRR・1 位の変化率・伝わりの比・分解の腕・H4 (a)(b)・H5・H6
層 = p114 の member (C1 = MM2-A、C2a = MB32、C2b = E180 400 + rest1172、jnp_c1 = 害の符号)。塊 = p114_map.load_mol の cl。
出力: experiments/evidence/p119-s1/s1.json (集計だけ)・data/processed/p119/s1_per_mol.parquet (分子ごと、git 外)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p119_score.py --tag final
"""
import argparse, json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p114_spec as SP  # noqa: E402
import p114_map as MP  # noqa: E402
import p119_lists as PL  # noqa: E402
from srcload import load as _p132_load, guard as _p132_guard  # noqa: E402  (PROP-132 R1)
_J = _p132_load('judge')   # 判定の統計 (src/casmi/judge.py、_v119)

EV = os.path.join(ROOT, 'experiments/evidence/p119-s1')
OUT = os.path.join(SP.PR, 'p119')
NB, SEED = 2000, 20261101
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
CELLS = {'C1': (['mm2a'], 'C1'), 'C2a': (['mb32'], 'C2a'), 'C2b': (['e180_400', 'rest1172'], 'C2b'), 'C3': (['e180_400', 'rest1172'], 'C3'),
         'jnp_c1': (['jnp_c1'], 'C1')}
ARMS = PL.ARMS
LINE, GUARD = 0.004, -0.006
LANES = os.environ['P119_SPECS'].split(',') if os.environ.get('P119_SPECS') else SP.SPECS   # 試験用に絞る (本走は全 lane)


rr = _J.rr


def load(tag):
    out, metas = [], {}
    for s in LANES:
        f = os.path.join(OUT, 'replay', s, tag, 'rows.parquet')
        assert os.path.exists(f), f
        R = pd.read_parquet(f); R['lane'] = s; R['panel'] = SP.LAYER[s]
        out.append(R)
        metas[s] = json.load(open(os.path.join(OUT, 'replay', s, tag, 'meta.json')))
    R = pd.concat(out, ignore_index=True)
    R['rr'] = rr(R.r_post)
    return R, metas


def cell_mask(X, c):
    return _J.cell_mask_v119(X, c, CELLS)


def boot_cell(X, c, col):
    return _J.boot_cell_v119(X, c, col, CELLS, NB, SEED, MP.Boot)


def d3(cells):
    return _J.d3_v119(cells, W)


def contrast(X, a, b='base'):
    """腕 a − 腕 b の層ごとの G と D3 中心 (bootstrap)"""
    return _J.contrast_v119(X, a, b, CELLS, W, NB, SEED, MP.Boot)


def row_of(c):
    D, loo = c['D3'], c['mb32_loo']
    r1 = D['d'] >= LINE and D['lo'] > 0 and c['C1']['d'] >= GUARD and c['jnp_c1']['hi'] >= 0 and loo['min'] >= LINE
    r3 = (D['d'] <= -LINE and D['hi'] < 0 and loo['max'] <= -LINE) or c['C1']['d'] < GUARD
    return 1 if r1 else 3 if r3 else 2, dict(r1=r1, r3=r3)


def split_mrr(X, arm, c):
    return _J.split_mrr_v119(X, arm, c, CELLS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='final')
    a = ap.parse_args()
    os.makedirs(EV, exist_ok=True)
    M = MP.load_mol()
    R, metas = load(a.tag)
    arms_present = [x for x in ['base'] + ARMS if x in set(R.arm)]
    piv = {}
    for col in ('rr', 'r_post', 'r_v4', 'r_c19', 'r_xf', 'top1', 'miss_c19', 'miss_gl2', 'miss_c12', 'n_v4', 'r_in_e1', 'r_in_e2', 'r_in_pc', 'pc_top_changed', 'n_pc'):
        P = R.pivot_table(index=['lane', 'molecule_id'], columns='arm', values=col, aggfunc='first')
        P.columns = [f'{col}_{c}' if col != 'rr' else c for c in P.columns]
        piv[col] = P
    X = pd.concat(piv.values(), axis=1).reset_index().merge(M, on=['lane', 'molecule_id'], how='left')
    assert X.layer.notna().all() and X.cl.notna().all(), 'member に無い分子'
    assert len(X) == 3034 or LANES != SP.SPECS, len(X)
    res = dict(tag=a.tag, n=int(len(X)), arms=arms_present)
    # 主と記述の腕 (− base)
    res['contrast'] = {arm: contrast(X, arm) for arm in ARMS if arm in arms_present}
    res['row_alpha_d'], res['row_alpha_d_cond'] = row_of(res['contrast']['alpha_d'])
    res['row_alpha_f'], res['row_alpha_f_cond'] = row_of(res['contrast']['alpha_f'])
    res['contrast_pairs'] = {'alpha_d-alpha_f': contrast(X, 'alpha_d', 'alpha_f'), 'alpha_keep-alpha_d': contrast(X, 'alpha_keep', 'alpha_d')}
    # recall / in-25 の MRR・1 位の変化率
    res['split'] = {arm: {c: split_mrr(X, arm, c) for c in CELLS} for arm in arms_present}
    res['top1_change'] = {arm: {c: float((X.loc[cell_mask(X, c), f'top1_{arm}'] != X.loc[cell_mask(X, c), 'top1_base']).mean()) for c in CELLS}
                          for arm in ARMS if arm in arms_present}
    # H4 (a): c12 の入力の各 list の中の正解の順位 ≤ base (絞る list だけ。正解が集合の外 = 落ちるのは別に数える)
    tin = {}
    for s in LANES:
        aa = pd.read_parquet(os.path.join(SP.PR, 'p118/a_out', f'{s}.parquet'), columns=['molecule_id', 'A_a_inB', 'y'])
        aa['molecule_id'] = aa.molecule_id.astype(str)
        for m in aa[aa.y & aa.A_a_inB].molecule_id.unique():
            tin[(s, m)] = True
    X['truth_in_set'] = [tin.get((l, m), False) for l, m in zip(X.lane, X.molecule_id)]
    h4a = {}
    for arm, cols in (('alpha_d', ('e1', 'e2')), ('alpha_f', ('e1', 'e2', 'pc')), ('alpha_e1', ('e1',)), ('alpha_e2', ('e2',)), ('alpha_id', ('e1', 'e2', 'pc')),
                      ('alpha_keep', ('e1', 'e2'))):
        if arm not in arms_present:
            continue
        h = {}
        for c in cols:
            b, x = X[f'r_in_{c}_base'], X[f'r_in_{c}_{arm}']
            worse = (b > 0) & ((x == 0) | (x > b))
            h[c] = dict(worse=int(worse.sum()), worse_truth_in_set=int((worse & X.truth_in_set).sum()), worse_truth_out=int((worse & ~X.truth_in_set).sum()))
        h4a[arm] = h
    res['H4a'] = h4a
    res['H4a_ok'] = all(v['worse_truth_in_set'] == 0 for arm, h in h4a.items() if arm != 'alpha_U' for v in h.values())
    # H4 (b): 下流の段で正解の順位が base より下がった分子 (層ごと)
    h4b = {}
    for arm in ARMS:
        if arm not in arms_present:
            continue
        h = {}
        for st in ('v4', 'c19', 'xf', 'post'):
            b, x = X[f'r_{st}_base'], X[f'r_{st}_{arm}']
            worse = (b > 0) & ((x == 0) | (x > b)); better = (x > 0) & ((b == 0) | (x < b))
            h[st] = {c: dict(worse=int((worse & cell_mask(X, c)).sum()), better=int((better & cell_mask(X, c)).sum())) for c in CELLS}
        h4b[arm] = h
    res['H4b'] = h4b
    # H5: 被覆の増え (腕 − base)、lane ごとと全体
    h5 = {}
    for arm in ARMS:
        if arm not in arms_present:
            continue
        d19 = int(X[f'miss_c19_{arm}'].sum() - X['miss_c19_base'].sum()); dg2 = int(X[f'miss_gl2_{arm}'].sum() - X['miss_gl2_base'].sum())
        n12 = int(X[f'miss_c12_{arm}'].sum())
        h5[arm] = dict(d_miss_c19=d19, d_miss_gl2=dg2, miss_c12=n12, frac_c19=round(d19 / len(X), 4), frac_gl2=round(dg2 / len(X), 4),
                       per_lane={s: dict(c19=int(X.loc[X.lane == s, f'miss_c19_{arm}'].sum() - X.loc[X.lane == s, 'miss_c19_base'].sum()),
                                         gl2=int(X.loc[X.lane == s, f'miss_gl2_{arm}'].sum() - X.loc[X.lane == s, 'miss_gl2_base'].sum())) for s in LANES})
    res['H5'] = h5
    res['H5_ok_alpha_d'] = h5['alpha_d']['frac_c19'] <= 0.01 and h5['alpha_d']['frac_gl2'] <= 0.01
    # H6
    res['H6'] = dict(
        v4_lt25={arm: int((X[f'n_v4_{arm}'] < 25).sum()) for arm in arms_present},
        pc_empty={arm: int((X[f'n_pc_{arm}'] == 0).sum()) for arm in arms_present},
        pc_top_changed={arm: {c: int((X[f'pc_top_changed_{arm}'] & cell_mask(X, c)).sum()) for c in CELLS} for arm in ARMS if arm in arms_present},
        merge={s: {x['arm']: x['merge'] for x in metas[s]['metas']} for s in LANES},
        ag86={s: {x['arm']: x['ag86'] for x in metas[s]['metas']} for s in LANES},
        add={s: {k: v for k, v in metas[s]['info'].items() if k.startswith('add')} for s in LANES})
    # identity (H1) の再掲
    res['H1'] = {s: dict(identity=metas[s].get('identity'), check=metas[s].get('check')) for s in LANES}
    # 伝わりの比 = (alpha_d − base の post の MRR、層) ÷ (H′ − U の recall、同じ層: U = e1 20 ∪ PC 50 ∪ e2 40、H′ = 集合)
    rec = []
    for s in LANES:
        D = PL.load_lane(s)
        aa = pd.read_parquet(os.path.join(SP.PR, 'p118/a_out', f'{s}.parquet'), columns=['molecule_id', 'key', 'y'])
        aa['molecule_id'] = aa.molecule_id.astype(str)
        tk = aa[aa.y].groupby('molecule_id').key.agg(set).to_dict()
        for m in D['BASE']:
            t = tk.get(m, set())
            u = set(list(dict.fromkeys(D['BASE'][m][1]))[:20]) | set((D['deep'].get(m) or {}).get('pc50_keys') or []) | set((D['ENG'].get(m) or {}).get('keys') or [])
            rec.append(dict(lane=s, molecule_id=m, rec_H=float(bool(t & D['inB'].get(m, set()))), rec_U=float(bool(t & u))))
    Rc = pd.DataFrame(rec)
    X = X.merge(Rc, on=['lane', 'molecule_id'], how='left')
    tr = {}
    for c in CELLS:
        mk = cell_mask(X, c)
        dr = float((X.loc[mk, 'rec_H'] - X.loc[mk, 'rec_U']).mean())
        dm = res['contrast']['alpha_d'][c].get('d')
        tr[c] = dict(recall_H_minus_U=round(dr, 4), mrr_alpha_d_minus_base=round(dm, 4) if dm is not None else None,
                     ratio=round(dm / dr, 3) if dm is not None and abs(dr) > 1e-9 else None)
    res['transfer'] = tr
    # alpha_e2 の差を r2 が替わった分子 (e2 の 1 位が集合の外) とそれ以外に
    e2top = []
    for s in LANES:
        D = PL.load_lane(s)
        for m in D['BASE']:
            ks = (D['ENG'].get(m) or {}).get('keys') or []
            e2top.append(dict(lane=s, molecule_id=m, e2top_out=bool(ks) and ks[0] not in D['inB'].get(m, set())))
    X = X.merge(pd.DataFrame(e2top), on=['lane', 'molecule_id'], how='left')
    res['alpha_e2_split'] = {c: dict(n_e2top_out=int((cell_mask(X, c) & X.e2top_out).sum()),
                                     d_e2top_out=float((X.loc[cell_mask(X, c) & X.e2top_out, 'alpha_e2'] - X.loc[cell_mask(X, c) & X.e2top_out, 'base']).sum() / max(cell_mask(X, c).sum(), 1)),
                                     d_other=float((X.loc[cell_mask(X, c) & ~X.e2top_out, 'alpha_e2'] - X.loc[cell_mask(X, c) & ~X.e2top_out, 'base']).sum() / max(cell_mask(X, c).sum(), 1)))
                             for c in CELLS}
    keep = ['lane', 'molecule_id', 'panel', 'layer', 'cl', 'truth_in_set', 'rec_H', 'rec_U', 'e2top_out'] + arms_present + \
        [f'r_post_{x}' for x in arms_present] + [f'top1_{x}' for x in arms_present]
    X[keep].to_parquet(os.path.join(OUT, f's1_per_mol_{a.tag}.parquet'), index=False)
    json.dump(res, open(os.path.join(EV, f's1_{a.tag}.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    c = res['contrast']
    print('[p119 s1] 行 alpha_d', res['row_alpha_d'], res['row_alpha_d_cond'], '| alpha_f', res['row_alpha_f'])
    for arm in c:
        print(f'  {arm:10s} D3 {c[arm]["D3"]["d"]:+.4f} [{c[arm]["D3"]["lo"]:+.4f}, {c[arm]["D3"]["hi"]:+.4f}] s {c[arm]["D3"]["s"]:.4f} | ' +
              ' '.join(f'{k} {c[arm][k]["d"]:+.4f}±{c[arm][k]["se"]:.4f}' for k in ('C1', 'C2a', 'C2b', 'jnp_c1')) +
              f' | MB32 loo [{c[arm]["mb32_loo"]["min"]:+.4f}, {c[arm]["mb32_loo"]["max"]:+.4f}]')
    print('  H4a_ok', res['H4a_ok'], '| H5 alpha_d', h5['alpha_d']['frac_c19'], h5['alpha_d']['frac_gl2'], '| top1 change alpha_d', {k: round(v, 3) for k, v in res['top1_change']['alpha_d'].items()})
    print('  transfer', json.dumps(tr))


_p132_guard(__name__, {'rr', 'cell_mask', 'boot_cell', 'd3', 'contrast', 'split_mrr'})   # OUT は外から書かれる (凍結の側) ので元に残す

if __name__ == '__main__':
    main()
