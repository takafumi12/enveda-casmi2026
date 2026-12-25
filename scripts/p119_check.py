"""PROP-119 健全性 H2・H3 (.venv、CPU、再生の前):
  H3 (a) probe の再実行の上位 25 (pc・pc_keys・pc_fz・S・top_pop・fz_top) = v5 の pc_lists (全分子、|差| < 1e-6、fz_top < 1e-2)
  H3 (b) fz_top = a_out の pool 外 PC の fz の最大 (< 1e-2) で、その候補が集合に居る
  H2 (a) e1 の正解の位置 (a_out の y の key を BASE の先頭 25 の保存の key で探す) = p114 の再生の r_e1 (9 lane)。
         正解が a_out の窓に居ない分子は別に数える (窓の外)
  H2 (b) 窓の外の割合: e1 60・e2 40・v5 PC 25 の key のうち a_out に無い割合 (源 × 層)
  H6 (一部) 深い候補の missing (集合の PC の key が再実行の pass 2 で見つからない)・e1 60 の外の pool の集合の候補の数と正解の数
出力: experiments/evidence/p119-s1/h23.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p119_check.py [lanes...]
"""
import json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p114_spec as SP  # noqa: E402
import p119_lists as PL  # noqa: E402

EV = os.path.join(ROOT, 'experiments/evidence/p119-s1')


def lane(name):
    D = PL.load_lane(name)
    sp = SP.spec(name)
    a = pd.read_parquet(os.path.join(SP.PR, 'p118/a_out', f'{name}.parquet'), columns=['molecule_id', 'key', 'fz', 'A_a_inB', 'from_pc', 'f_pool', 'y'])
    a['molecule_id'] = a.molecule_id.astype(str); a['key'] = a.key.astype(str)
    M = pd.read_parquet(os.path.join(SP.OUT, 'member.parquet'))
    M = M[M.lane == name]; lay = dict(zip(M.molecule_id.astype(str), M.layer))
    r = pd.read_parquet(os.path.join(SP.OUT, 'replay', name, 'map', 'rows.parquet'))
    re1 = r[r.arm == 'base'].set_index('molecule_id').r_e1.to_dict()
    G = dict(tuple(a.groupby('molecule_id')))
    h3a_bad, h3b_bad, h3b_notin, n3 = [], [], [], 0
    for m, p in D['PC'].items():
        v = (D['deep'].get(m) or {}).get('v5')
        if not p or not p.get('pc'):
            continue
        n3 += 1
        ok = v is not None and v['pc'] == p['pc'] and v['pc_keys'] == p['pc_keys'] and len(v['pc_fz']) == len(p['pc_fz']) \
            and np.allclose(v['pc_fz'], p['pc_fz'], atol=1e-6, rtol=0) and abs(v['S'] - p['S']) < 1e-6 and abs(v['top_pop'] - p['top_pop']) < 1e-6 \
            and v['fz_top'] is not None and abs(v['fz_top'] - p['fz_top']) < 1e-2
        if not ok:
            h3a_bad.append(m)
        g = G.get(m)
        if g is not None:
            dp = g[g.from_pc & ~g.f_pool]
            if len(dp):
                if abs(dp.fz.max() - p['fz_top']) >= 1e-2:
                    h3b_bad.append(m)
                if not bool(dp.loc[dp.fz.idxmax(), 'A_a_inB']):
                    h3b_notin.append(m)
    # H2 (a)
    h2_bad, h2_out, n2 = [], [], 0
    tk = a[a.y].groupby('molecule_id').key.first().to_dict()
    for m, b in D['BASE'].items():
        t = tk.get(m)
        k25 = list(b[1][:25])
        if t is None:
            if re1.get(m, 0) > 0:
                h2_out.append(m)
            continue
        n2 += 1
        p0 = next((i + 1 for i, k in enumerate(dict.fromkeys(k25)) if k == t), 0)
        if p0 != int(re1.get(m, -1)):
            h2_bad.append(m)
    # H2 (b) 窓の外の割合 (源 × 層)
    win = a.groupby('molecule_id').key.agg(set).to_dict()
    outw = {}
    for m in D['BASE']:
        w = win.get(m, set()); ly = lay.get(m, '?')
        e = D['ENG'].get(m) or {}; p = D['PC'].get(m) or {}
        for src, ks in (('e1', list(D['BASE'][m][1][:60])), ('e2', list(e.get('keys') or [])[:40]), ('pc', list(p.get('pc_keys') or []))):
            o = outw.setdefault(f'{src}|{ly}', [0, 0])
            o[0] += sum(k not in w for k in ks); o[1] += len(ks)
    outw = {k: dict(out=v[0], n=v[1], frac=round(v[0] / max(v[1], 1), 3)) for k, v in sorted(outw.items())}
    # H6: 深い候補の missing・e1 60 の外の pool の集合の候補
    miss = sum(len((D['deep'].get(m) or {}).get('missing') or []) for m in D['BASE'])
    ntar = sum((D['deep'].get(m) or {}).get('n_target', 0) for m in D['BASE'])
    pool_out = pool_out_t = 0
    for m, g in G.items():
        e60 = set(D['BASE'].get(m, ([], []))[1][:60])
        x = g[g.A_a_inB & g.f_pool & ~g.key.isin(e60)]
        pool_out += len(x); pool_out_t += int(x.y.any())
    return dict(H3a=dict(n=n3, n_bad=len(h3a_bad), bad=h3a_bad[:10]), H3b=dict(n_fz_bad=len(h3b_bad), bad=h3b_bad[:10], n_argmax_not_in_set=len(h3b_notin)),
                H2a=dict(n=n2, n_bad=len(h2_bad), bad=h2_bad[:10], n_truth_outside_window_but_in_e1_25=len(h2_out)), H2b=outw,
                H6=dict(deep_target=ntar, deep_missing=miss, pool_set_outside_e1_60=pool_out, pool_set_outside_e1_60_truth_mol=pool_out_t))


def main():
    os.makedirs(EV, exist_ok=True)
    lanes = sys.argv[1:] or SP.SPECS
    f = os.path.join(EV, 'h23.json')
    out = json.load(open(f)) if os.path.exists(f) else {}
    for ln in lanes:
        out[ln] = lane(ln)
        x = out[ln]
        print(ln, 'H3a bad', x['H3a']['n_bad'], '/', x['H3a']['n'], '| H3b fz bad', x['H3b']['n_fz_bad'], 'not in set', x['H3b']['n_argmax_not_in_set'],
              '| H2a bad', x['H2a']['n_bad'], '/', x['H2a']['n'], 'out', x['H2a']['n_truth_outside_window_but_in_e1_25'], '| H6', x['H6'], flush=True)
    json.dump(out, open(f, 'w'), indent=1)


if __name__ == '__main__':
    main()
