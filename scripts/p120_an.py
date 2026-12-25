"""PROP-120 段階 ③ の切り分け (.venv、CPU): jnp_c1 の β 系 −0.25〜−0.30 と MM2-A の G_C1 −0.016 の原因。
  (1) 正解の library の照合 (lib) の分布を学習の h_c1 と判定の C1 の lane で並べる
  (2) p120-s1 と同じ rules.json・同じ学習の問いで β_allow を 8 seed 学び直し (s1 の点を再現)、判定の lane の特徴を反実仮想で変えて採点:
      lib99 = 分子ごとに lib の最大が 0.99 になるよう lib・lib_gap を拡大し ctx_libmax を 0.99 に (正解の情報は使わない、h_c1 の尺度に寄せる診断)
      e1max3 = 分子ごとに e1_raw の最大を 3.0 にずらす (mm2a の正解の中央値) / nopc = PC の点を全部欠けに / nref5 = nref・nq を h_c1 の中央値で頭打ち
      lib99 は C1 の lane だけに掛けた値 (診断) と全 lane に掛けた値 (D3、方法ではない記述) を出す
  (3) C1 の lane で β_allow の 1 位が正解でない分子の 1 位の型 (e1 / pc / e1+pc / なし) と、正解 − 1 位の寄与 (SHAP) の差 (seed 7)
  (4) 得・損を「動いた分子の数 × 1 分子あたりの ΔRR」で panel × 層ごとに、C2b は被覆 (v5 の 25 本の外 → 中) と 25 本の中の並べ替えに分ける
出力: experiments/evidence/p120-an/an.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_an.py
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p120_fit as FT  # noqa: E402
from p120_feat import LANES9  # noqa: E402

EV = os.path.join(ROOT, 'experiments/evidence/p120-an')
C1L = ('mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1')


def log(*a):
    print('[p120 an]', *a, flush=True)


def cf_lib(F):
    F = F.copy(); g = F.groupby('molecule_id').lib.transform('max'); sc = np.where(g > 0, 0.99 / g, 1.0)
    F['lib'] = F.lib * sc; F['lib_gap'] = F.lib_gap * sc; F['ctx_libmax'] = np.where(F.ctx_libmax > 0, 0.99, F.ctx_libmax)
    return F


def cf_e1(F):
    F = F.copy(); g = F.groupby('molecule_id').e1_raw.transform('max'); F['e1_raw'] = F.e1_raw - g + 3.0
    return F


def cf_nopc(F):
    F = F.copy(); F['pc_z'] = np.nan; F['pc_rank'] = np.nan
    return F


def cf_nref(F):
    F = F.copy(); F['nref'] = F.nref.clip(upper=5); F['nq03'] = F.nq03.clip(upper=2); F['nq07'] = F.nq07.clip(upper=1)
    return F


CF = dict(none=lambda F: F, lib99=cf_lib, e1max3=cf_e1, nopc=cf_nopc, nref5=cf_nref)


def typ(F):
    e = F.e1_raw.notna(); p = F.pc_rank.notna()
    return np.select([e & p, e & ~p, ~e & p], ['e1+pc', 'e1', 'pc'], 'none')


def main():
    import p119_score as PS
    os.makedirs(EV, exist_ok=True)
    out = {}
    # (1) lib の分布
    FL = {l: pd.read_parquet(os.path.join(FT.FEAT, f'{l}.parquet')) for l in LANES9 + ['h', 'h_c1', 'j_c1np']}
    out['lib_truth'] = {}
    for l in ('h_c1',) + C1L + ('j_c1np',):
        t = FL[l][FL[l].y]
        out['lib_truth'][l] = dict(n=int(len(t)), q25_50_75=[float(x) for x in t.lib.quantile([.25, .5, .75])],
                                   ge099=float((t.lib >= 0.99).mean()), ge095=float((t.lib >= 0.95).mean()),
                                   ctx_libmax_med=float(FL[l].groupby('molecule_id').ctx_libmax.first().median()),
                                   e1_raw_truth_med=float(t.e1_raw.median()) if t.e1_raw.notna().any() else None,
                                   nref_truth_med=float(t.nref.median()), pop_truth_med=float(t['pop'].median()))
    log('lib', json.dumps(out['lib_truth'], ensure_ascii=False))
    # (2) β_allow を 8 seed、反実仮想
    R = json.load(open(os.path.join(FT.EVR, 'rules.json'))); cfg = R['arms']['beta_allow']; feats = cfg['feats']
    X, base, cnt = FT.h_table()
    T = X[base & ~X.gen51].reset_index(drop=True); T.attrs['r'] = cfg['r']
    S1 = pd.read_parquet(os.path.join(FT.PR, 'p119/s1_per_mol_final.parquet'))
    key = list(zip(S1.lane, S1.molecule_id))
    rk = {c: [] for c in ('none', 'lib99_c1', 'lib99_all', 'e1max3', 'nopc', 'nref5')}
    contrib = None
    for sd in FT.SEEDS8:
        bst = FT.train(T, feats, sd, cfg['n_trees'])
        d = {c: {} for c in rk}
        for l in LANES9:
            F = FL[l]
            for c, fn in (('none', CF['none']), ('lib99_all', CF['lib99']), ('e1max3', CF['e1max3']), ('nopc', CF['nopc']), ('nref5', CF['nref5'])):
                t = FT.ranks(F, bst.predict(fn(F)[feats]))
                d[c].update({(l, m): int(v) for m, v in t.items()})
            d['lib99_c1'].update({k: v for k, v in (d['lib99_all'] if l in C1L else d['none']).items() if k[0] == l})
        for c in rk:
            rk[c].append(d[c])
        if sd == FT.SEEDS8[0]:
            contrib = {}
            for l in C1L:
                F = FL[l].copy(); C = bst.predict(F[feats], pred_contrib=True)[:, :-1]
                F['s'] = bst.predict(F[feats]); F['cr'] = F.groupby('molecule_id').s.rank(ascending=False, method='first'); F['t'] = typ(F)
                top = F[F.cr == 1].set_index('molecule_id'); tru = F[F.y].drop_duplicates('molecule_id')
                lost = [m for m in tru.molecule_id if not top.loc[m, 'y']]
                Cd = pd.DataFrame(C, columns=feats, index=F.index)
                it = tru.index[tru.molecule_id.isin(lost)]; io = F.index[(F.cr == 1) & F.molecule_id.isin(lost)]
                diff = (Cd.loc[it].set_axis(F.loc[it, 'molecule_id']) - Cd.loc[io].set_axis(F.loc[io, 'molecule_id'])).mean()
                contrib[l] = dict(n_truth=int(len(tru)), lost_top1=len(lost), lost_top1_type=top.loc[lost, 't'].value_counts().to_dict(),
                                  contrib_truth_minus_top1={k: float(v) for k, v in diff.sort_values().items()})
        log('seed', sd, '済み')
    for c in rk:
        S1[c] = np.mean([FT.rr([r.get(k, 0) for k in key]) for r in rk[c]], axis=0)
    # s1 の再現
    P = pd.read_parquet(os.path.join(FT.PRED, 'per_mol.parquet'))
    mg = S1[['lane', 'molecule_id', 'none']].merge(P[['lane', 'molecule_id', 'beta_allow']], on=['lane', 'molecule_id'])
    out['reproduce_s1_max_abs'] = float((mg.none - mg.beta_allow).abs().max())
    assert out['reproduce_s1_max_abs'] < 1e-9, ('s1 の再現に失敗', out['reproduce_s1_max_abs'])
    out['lane_mrr'] = {l: dict(v5=float(S1[S1.lane == l].base.mean()), **{c: float(S1[S1.lane == l][c].mean()) for c in rk}) for l in LANES9}
    out['contrast'] = {}
    for c in rk:
        cc = PS.contrast(S1, c, 'base')
        out['contrast'][c] = {k: (dict(d=v['d'], lo=v.get('lo'), hi=v.get('hi')) if isinstance(v, dict) and 'd' in v else None)
                              for k, v in cc.items() if k in ('C1', 'C2a', 'C2b', 'jnp_c1', 'D3')}
    out['contrib_seed7'] = contrib
    # (4) 量 × 1 分子あたり
    Pm = P.copy(); Pm['d'] = Pm.beta_allow - Pm.base
    rb = dict(zip(zip(S1.lane, S1.molecule_id), S1.r_post_base))
    Pm['v5_in25'] = [rb.get((l, m), 0) > 0 for l, m in zip(Pm.lane, Pm.molecule_id)]
    qe = {}
    for (pn, ly), g in Pm.groupby(['panel', 'layer']):
        up = g[g.d > 1e-9]; dn = g[g.d < -1e-9]
        e = dict(n=int(len(g)), up_n=int(len(up)), up_mean=float(up.d.mean()) if len(up) else 0.0, down_n=int(len(dn)),
                 down_mean=float(dn.d.mean()) if len(dn) else 0.0, net=float(g.d.mean()))
        if ly == 'C2b':
            for nm, s in (('v5_out25', ~g.v5_in25), ('v5_in25', g.v5_in25)):
                gg = g[s]
                e[nm] = dict(n=int(len(gg)), sum_d=float(gg.d.sum()), up_n=int((gg.d > 1e-9).sum()), down_n=int((gg.d < -1e-9).sum()))
        qe[f'{pn}:{ly}'] = e
    out['quantity_effect'] = qe
    json.dump(out, open(os.path.join(EV, 'an.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('an.json を書いた', json.dumps(out['lane_mrr'], ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
