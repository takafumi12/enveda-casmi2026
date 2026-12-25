"""PROP-133 段 0 の K5 (b)(c) (.venv_fwd、CPU): ③ の書き換え (e1 の mass_ppm・mass_ppm_rank、p111_ppm.shift_window の型) の確かめ。

入力 = 試す問い 20 の注入の rec 2 つ (scripts/p133/k6_chain.sh・k5s の試し):
  ずらし 0  : data/processed/p133/k6/hfeat/hx_up1_k6/c0of1.pkl
  ずらし +S : data/processed/p133/k6/hfeat/hx_up1_k5s/c0of1.pkl (hinj の env P133_TSHIFT_PPM=S、問いの前駆体の中性質量 target だけを S ppm ずらす)
(b) identity: shift_window(M, 0) が M と全列で一致するか (mass_ppm_rank の割り直しの式が engine 1 の rank と同じか)
(b2) 再現: 実際に target をずらした rec の mass_ppm − ずらし 0 の mass_ppm (問いの中で一定か) と、その差で shift_window した rank が
     ずらした rec の rank と一致するか (③ の 2 列の書き換えが本物のずらしを写すか)
(c) ずらしで動く列: formula_share・n_formula・formula_is_top (n5) と、それ以外に動いた列の一覧 (③ が消し切らない目印の候補)
→ experiments/evidence/p133-s0/k5/k5bc.json
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
import numpy as np  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
P = os.path.join(PR, 'p133/k6/hfeat')
EV = os.path.join(ROOT, 'experiments/evidence/p133-s0/k5')


def shift_window(M, jp, jr, delta):
    """scripts/p111_ppm.py:55 の写し (import が重いので)。窓の全候補の mass_ppm に delta を足し、mass_ppm_rank を |ppm'| の順で割り直す"""
    M = M.copy()
    M[:, jp] = M[:, jp] + delta
    n = len(M)
    if n > 1:
        a = np.round(np.abs(M[:, jp].astype(np.float64)), 4)
        o = np.lexsort((M[:, jr], a))
        rk = np.empty(n, np.float32); rk[o] = np.arange(n) / (n - 1)
        M[:, jr] = rk
    return M


def neq(x, y):
    return ~((x == y) | (np.isnan(x) & np.isnan(y)))


def main():
    os.makedirs(EV, exist_ok=True)
    a = pickle.load(open(os.path.join(P, 'hx_up1_k6/c0of1.pkl'), 'rb'))
    b = pickle.load(open(os.path.join(P, 'hx_up1_k5s/c0of1.pkl'), 'rb'))
    S = float(b['meta']['tshift_ppm']); assert S != 0 and a['meta'].get('tshift_ppm', 0) == 0
    cols = a['meta']['cols']; assert cols == b['meta']['cols']
    jp, jr = cols.index('mass_ppm'), cols.index('mass_ppm_rank')
    FC = [cols.index(c) for c in ('formula_share', 'n_formula', 'formula_is_top')]
    rows, moved = [], np.zeros(len(cols), int)
    n_rows = 0
    for q, r in a['rec'].items():
        s = b['rec'].get(q)
        assert s is not None and list(r['key']) == list(s['key']), (q, '候補の並びが違う')
        M, Ms = np.asarray(r['M'], np.float64), np.asarray(s['M'], np.float64)
        M0 = shift_window(M.astype(np.float32), jp, jr, 0.0).astype(np.float64)
        d = Ms[:, jp] - M[:, jp]
        dm = float(np.median(d))
        Mr = shift_window(M.astype(np.float32), jp, jr, dm).astype(np.float64)
        nq = neq(M, Ms)
        # 同じ |ppm| (0.02 ppm で丸めた群 = 同じ formula の候補) の中の順は engine の float の揺れで決まる → 群ごとの rank の集合で照らす
        g = np.round(np.abs(Ms[:, jp]) / 0.02)
        gs_eq = all(sorted(np.round(Mr[g == v, jr], 6)) == sorted(np.round(Ms[g == v, jr], 6)) for v in np.unique(g))
        moved += nq.sum(0); n_rows += len(M)
        rows.append(dict(q=q, n=len(M), id_eq_all=bool(not neq(M0, M).any()), id_rank_frac_eq=float((~neq(M0[:, jr], M[:, jr])).mean()),
                         dppm_median=dm, dppm_spread=float(d.max() - d.min()), rank_repro_frac_eq=float((np.abs(Mr[:, jr] - Ms[:, jr]) < 1e-6).mean()),
                         rank_repro_groupset_eq=bool(gs_eq), n_ppm_groups=int(len(np.unique(g))),
                         ppm_repro_max_abs=float(np.abs(Mr[:, jp] - Ms[:, jp]).max()),
                         formula_moved={cols[j]: int(nq[:, j].sum()) for j in FC}))
    other = {cols[j]: int(moved[j]) for j in np.argsort(-moved) if moved[j] and j not in (jp, jr, *FC)}
    rep = dict(prop='PROP-133', stage='段 0 K5 (b)(c)', shift_ppm=S, n_q=len(rows), n_rows=n_rows,
               b_identity_all_q=all(x['id_eq_all'] for x in rows), b_identity_rank_frac_eq_min=min(x['id_rank_frac_eq'] for x in rows),
               b2_dppm_median=[round(x['dppm_median'], 4) for x in rows], b2_dppm_spread_max=max(x['dppm_spread'] for x in rows),
               b2_rank_repro_frac_eq_min=min(x['rank_repro_frac_eq'] for x in rows),
               b2_rank_repro_groupset_eq_all=all(x['rank_repro_groupset_eq'] for x in rows), b2_ppm_repro_max_abs=max(x['ppm_repro_max_abs'] for x in rows),
               c_formula_moved_rows={cols[j]: int(moved[j]) for j in FC}, c_other_moved_cols=other, rows=rows)
    json.dump(rep, open(os.path.join(EV, 'k5bc.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in rep.items() if k != 'rows'}, ensure_ascii=False, default=float)[:3000])
    return 0


if __name__ == '__main__':
    sys.exit(main())
