"""PROP-133 段 0 K4 (論点 5 の (w-ctx)): 試す問いの panel hx の層・源ごとの ctx の構成・重み・n_eff・t・[M+H]+ の割合。

ctx (q_hx_plan.ctx_of と同じ): 0 = 問いに [M+H]+ の spectrum あり・1 = 負イオンだけ・2 = その他。panel の test の行から問いごとに数え直し、
  meta.ctx (C2 と enveda-180 の計画の値) と食い違わないことを assert。
目標 = EV1.C1 の np-examples の問いの ctx の周辺 (設計の 0.768 / 0.107 / 0.125 と照らす)。
重み (論点 5 共通の (i)〜(iii)): 源 (HOLDX の天然物型 c1q・c1s・c2a・c2b / enveda-180 の e180c1・e180c2b) の中で、セルの重み = 目標 / 源の周辺、
  被覆の無いセルは目標から外して目標を正規化、平均 1、切り = 源の中の中央値の 10 倍。n_eff = Kish。
  enveda-180 は C1・C2b の層で重みの割合 t = 0.25 (H と天然物型は 1 − t)、C2a は t = 0。
線 (司令へ): 重みを掛けた [M+H]+ < 0.6・天然物型の n_eff < H の同じ層の問いの 3 倍・enveda-180 の n_eff < 300。
  試す問いでの数え (使える問い = 正解が A の集合に入る問いは段 1 の後に段 2 の器で数え直す)。
出力: experiments/evidence/p133-s0/k4.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p133/u_k4.py
"""
import json, os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p133-s0' + ('/resel' if os.environ.get('P133_RESEL') == '1' else ''))   # 選び直し後の panel は resel に (11-09)
H_N = {'C1': 248, 'C2a': 653, 'C2b': 237}          # A′ の H の層ごとの問い (§2.2)
DESIGN_T = [0.768, 0.107, 0.125]
CAP = 10.0
T_E180 = 0.25


def ctx_tab(te):
    g = te.groupby('molecule_id', sort=False)
    mh = g.adduct.agg(lambda s: (s == '[M+H]+').any())
    neg = g.ionization_mode.agg(lambda s: (s != 'positive').all())
    ctx = np.where(mh, 0, np.where(neg, 1, 2))
    fr = g.adduct.agg(lambda s: float((s == '[M+H]+').mean()))
    return pd.DataFrame({'molecule_id': mh.index.astype(str), 'ctx_q': ctx, 'mh_spec_frac': fr.values})


def weights(c, tgt):
    obs = np.bincount(c, minlength=3) / len(c)
    t = np.where(obs > 0, tgt, 0.0); t = t / t.sum()
    cw = np.where(obs > 0, t / np.where(obs > 0, obs, 1), 0.0)
    w = cw[c]
    w = w / w.mean()
    med = np.median(w)
    w = np.minimum(w, CAP * med); w = w / w.mean()
    return w, obs, t


def main():
    P = os.path.join(PR, 'p133/hx/panel')
    te = pd.read_parquet(os.path.join(P, 'test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    M = pd.read_parquet(os.path.join(P, 'meta.parquet'), columns=['molecule_id', 'kind', 'layer', 'ctx', 'source'])
    C = ctx_tab(te)
    M = M.merge(C, on='molecule_id', how='left', validate='1:1')
    assert M.ctx_q.notna().all(), '問いに spectrum が無い'
    k = M.ctx.notna()
    # meta.ctx は計画の library の全行 (adduct・印の窓で絞る前) の ctx。重みは問いの行 (panel の test) の ctx_q で付ける
    bad = M[k & (M.ctx != M.ctx_q)]
    # 目標
    et = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    em = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet'), columns=['molecule_id', 'source'])
    npq = set(em[em.source == 'np_examples'].molecule_id.astype(str))
    ec = ctx_tab(et[et.molecule_id.astype(str).isin(npq)])
    assert len(ec) == 241, len(ec)
    tgt = np.bincount(ec.ctx_q, minlength=3) / len(ec)
    rep = dict(meta_ctx_vs_query=dict(n_diff=len(bad), by_kind=bad.groupby('kind').size().to_dict(),
                                      note='計画の ctx は library の全行 (adduct・印の窓で絞る前)、重みは問いの行の ctx で付ける'),
               target=dict(np_examples_ctx=tgt.round(4).tolist(), n=len(ec), design=DESIGN_T,
                           max_abs_vs_design=float(np.abs(tgt - DESIGN_T).max())), sources={}, lines={}, note=(
        '試す問いでの数え。使える問い (正解が A の集合に入る) は段 2 の器で数え直す。C1 の天然物型は c1q (D・X) と c1s (C) の別の源で、'
        '腕では N ~490 に間引いた後に重みを付け直す'))
    fire = []
    for kind, d in M.groupby('kind'):
        w, obs, t = weights(d.ctx_q.values.astype(int), tgt)
        neff = float(w.sum() ** 2 / (w ** 2).sum())
        lay = d.layer.iloc[0]
        e180 = kind.startswith('e180')
        o = dict(layer=lay, n=len(d), ctx_obs=obs.round(4).tolist(), ctx_target_used=t.round(4).tolist(),
                 cell_w=[float(w[d.ctx_q.values == j][0]) if (d.ctx_q.values == j).any() else None for j in range(3)],
                 w_max_over_med=float(w.max() / np.median(w)), n_eff=round(neff, 1), n_eff_frac=round(neff / len(d), 3),
                 mh_query_raw=float((d.ctx_q == 0).mean()), mh_query_w=float((w * (d.ctx_q.values == 0)).sum() / w.sum()),
                 mh_spec_raw=float(d.mh_spec_frac.mean()), mh_spec_w=float((w * d.mh_spec_frac.values).sum() / w.sum()),
                 layer_share=(T_E180 if e180 and lay in ('C1', 'C2b') else (1 - T_E180) if lay in ('C1', 'C2b') else 1.0),
                 source_tag=sorted(d.source.unique().tolist()))
        rep['sources'][kind] = o
        if o['mh_query_w'] < 0.6:
            fire.append(f'{kind}: 重みを掛けた [M+H]+ {o["mh_query_w"]:.3f} < 0.6')
        if e180 and neff < 300:
            fire.append(f'{kind}: enveda-180 の n_eff {neff:.0f} < 300')
        if not e180:
            o['h_x3'] = 3 * H_N[lay]
            if neff < 3 * H_N[lay]:
                fire.append(f'{kind}: 天然物型の n_eff {neff:.0f} < H の {lay} の 3 倍 {3 * H_N[lay]}')
    rep['lines'] = dict(fired=fire, n_fired=len(fire))
    # C⁻・D⁻ で抜く C2 = C の C1 (c1s) の構造の C2 (panel の行で数える、11-09)
    G = pd.read_parquet(os.path.join(P, 'meta.parquet'), columns=['molecule_id', 'kind', 'group_id'])
    c1s_g = set(G.group_id[G.kind == 'c1s'])
    rep['c2_of_c1s_structs'] = dict(by_kind=G[G.kind.isin(['c2a', 'c2b']) & G.group_id.isin(c1s_g)].kind.value_counts().to_dict(),
                                    structs=int(len(c1s_g & set(G.group_id[G.kind.isin(['c2a', 'c2b'])]))))
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'k4.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(rep['target']), rep['meta_ctx_vs_query'])
    for kd, o in rep['sources'].items():
        print(kd, o['layer'], o['n'], o['ctx_obs'], 'neff', o['n_eff'], 'mh_w', round(o['mh_query_w'], 3), 'mh_spec_w', round(o['mh_spec_w'], 3), 'wmax/med', round(o['w_max_over_med'], 2))
    print('fired', fire)


if __name__ == '__main__':
    main()
