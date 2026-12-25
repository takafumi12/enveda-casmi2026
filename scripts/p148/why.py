"""PROP-148 §7: ROUTER − 守り の差を「動く分子の量 × 1 分子あたりの影響」に分ける (記述、判定に使わない)。

入力: data/processed/p148/b147/ev1_mol.parquet (b147.py の分子ごとの表。値は交差 10 本の平均、sent は送った腕の割合)
分け方 (分子の分割なので足すと層の差に戻る): 層 × 送りの多数 (sent ≥ 0.5 か) × 差の符号 (得 / 損 / 動かない)。
寄与 = W_l × (その群の分子 / 層の分子) × 群の平均の差。土台は A (δ_R の C) と B2 (PROP-147 段 2 の C)。
併記: 上限 (ORC − 守り) と取り返し率、守りなし − 守り (守りの得の向き)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p148/why.py [--three]
出力: experiments/evidence/p148-why/why.json (分子の識別子は書かない)
--three (考察レビュー B3・B1、2026-11-15): 送りを「全腕で送る / 全腕で送らない / 腕で割れる」の 3 群に分け (送らない群の差は
  守りを外した分だけ、送る群は raw の順 − 守り だけ、割れる群は両方が混ざる)、分子ごとの oracle (raw の順と守りなしの良い方) − 守り の
  下限 (10 本の平均の off を使う) を併記 → experiments/evidence/p148-why/why3.json。raw の順は s1 の ONE_raw (腕によらない)
"""
import sys
import json, os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
SRC = os.path.join(ROOT, 'data/processed/p148/b147/ev1_mol.parquet')
OUT = os.path.join(ROOT, 'experiments/evidence/p148-why/why.json')
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
EPS = 1e-9


def split(d, base, arm, ref):
    out = {}
    for l, w in W.items():
        g = d[d.layer == l]
        n = len(g)
        assert n > 0, l
        x = (g[f'{base}_{arm}'] - g[f'{base}_{ref}']).to_numpy()
        sent = (g[f'{base}_sent'] >= 0.5).to_numpy()
        cells = {}
        for sname, sm in (('sent', sent), ('kept', ~sent)):
            for kname, km in (('gain', x > EPS), ('loss', x < -EPS)):
                m = sm & km
                k = int(m.sum())
                mean = float(x[m].mean()) if k else 0.0
                cells[f'{sname}_{kname}'] = {'n': k, 'frac': k / n, 'per_mol': mean, 'contrib': w * k / n * mean}
        tot = w * float(x.mean())
        chk = sum(c['contrib'] for c in cells.values())
        assert abs(tot - chk) < 1e-9, (l, tot, chk)
        out[l] = {'n_rows': n, 'layer_diff': float(x.mean()), 'contrib': tot, 'sent_frac': float(sent.mean()), 'cells': cells}
    out['D'] = sum(out[l]['contrib'] for l in W)
    return out


def split3(d, base, arm, ref):
    out = {}
    for l, w in W.items():
        g = d[d.layer == l]
        n = len(g)
        x = (g[f'{base}_{arm}'] - g[f'{base}_{ref}']).to_numpy()
        s = g[f'{base}_sent'].to_numpy()
        cells = {}
        for sname, sm in (('all_sent', s >= 1 - EPS), ('never_sent', s <= EPS), ('mixed', (s > EPS) & (s < 1 - EPS))):
            for kname, km in (('gain', x > EPS), ('loss', x < -EPS)):
                m = sm & km
                k = int(m.sum())
                mean = float(x[m].mean()) if k else 0.0
                cells[f'{sname}_{kname}'] = {'n': k, 'frac': k / n, 'per_mol': mean, 'contrib': w * k / n * mean}
            cells[f'{sname}_n'] = int(sm.sum())
        tot = w * float(x.mean())
        chk = sum(c['contrib'] for k, c in cells.items() if isinstance(c, dict))
        assert abs(tot - chk) < 1e-9, (l, tot, chk)
        out[l] = {'n_rows': n, 'layer_diff': float(x.mean()), 'contrib': tot, 'cells': cells}
    out['D'] = sum(out[l]['contrib'] for l in W)
    return out


def main3():
    out3 = OUT.replace('why.json', 'why3.json')
    assert not os.path.exists(out3), f'上書きしない: {out3}'
    d = pd.read_parquet(SRC)
    s1 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p148/s1/ev1_mol.parquet'))
    assert (d.molecule_id.to_numpy() == s1.molecule_id.to_numpy()).all()
    assert np.allclose(d.A_on, s1.base) and np.allclose(d.A_RT, s1.RT_H)
    raw = s1.ONE_raw.to_numpy()
    res = {'id': 'p148-why3', 'prop': 'PROP-148', 'src': [os.path.relpath(SRC, ROOT), 'data/processed/p148/s1/ev1_mol.parquet'], 'W': W, 'bases': {}}
    for b in ('A', 'B2'):
        r = {'RT_vs_on': split3(d, b, 'RT', 'on')}
        orc = np.maximum(raw, d[f'{b}_off'].to_numpy()) - d[f'{b}_on'].to_numpy()
        r['mol_oracle_minus_on_lb'] = {l: float(orc[(d.layer == l).to_numpy()].mean()) for l in W}
        r['mol_oracle_minus_on_lb']['D'] = sum(W[l] * r['mol_oracle_minus_on_lb'][l] for l in W)
        r['ORC_minus_on'] = float(sum(W[l] * (d.loc[d.layer == l, f'{b}_ORC'] - d.loc[d.layer == l, f'{b}_on']).mean() for l in W))
        r['off_minus_on'] = float(sum(W[l] * (d.loc[d.layer == l, f'{b}_off'] - d.loc[d.layer == l, f'{b}_on']).mean() for l in W))
        res['bases'][b] = r
    # stack (s1) の守りなし − 守り、RT_X − RT_H の層 (考察レビュー N5・N4)
    res['stack_off_minus_on'] = {l: float((s1.S_OFF - s1.S_base)[s1.layer == l].mean()) for l in W}
    res['stack_off_minus_on']['D'] = sum(W[l] * res['stack_off_minus_on'][l] for l in W)
    res['RTX_minus_RTH'] = {l: float((s1.RT_X - s1.RT_H)[s1.layer == l].mean()) for l in W}
    res['RTX_minus_RTH']['D'] = sum(W[l] * res['RTX_minus_RTH'][l] for l in W)
    json.dump(res, open(out3, 'w'), ensure_ascii=False, indent=1)
    for b in ('A', 'B2'):
        r = res['bases'][b]['RT_vs_on']
        print(f'[{b}] RT − 守り D {r["D"]:+.4f}  分子ごとの oracle − 守り (下限) {res["bases"][b]["mol_oracle_minus_on_lb"]}  ORC − 守り {res["bases"][b]["ORC_minus_on"]:+.4f}  off − on {res["bases"][b]["off_minus_on"]:+.4f}')
        for l in W:
            c = r[l]['cells']
            print(f'  {l}: 寄与 {r[l]["contrib"]:+.4f} |', ' '.join(
                f'{k} {v["frac"]:.1%}×{v["per_mol"]:+.3f}={v["contrib"]:+.4f}' if isinstance(v, dict) else f'[{k} {v}]' for k, v in c.items()))
    print('stack off − on', res['stack_off_minus_on'])
    print('RT_X − RT_H', res['RTX_minus_RTH'])


def main():
    if '--three' in sys.argv:
        return main3()
    assert not os.path.exists(OUT), f'上書きしない: {OUT}'
    d = pd.read_parquet(SRC)
    assert len(d) == 1571 and set(d.layer) == set(W), (len(d), set(d.layer))
    res = {'id': 'p148-why', 'prop': 'PROP-148', 'src': os.path.relpath(SRC, ROOT), 'W': W, 'bases': {}}
    for b in ('A', 'B2'):
        r = {'RT_vs_on': split(d, b, 'RT', 'on'), 'RT_vs_off': split(d, b, 'RT', 'off'),
             'off_vs_on': split(d, b, 'off', 'on'), 'ORC_vs_on': split(d, b, 'ORC', 'on')}
        lv = {a: {l: float(d.loc[d.layer == l, f'{b}_{a}'].mean()) for l in W} for a in ('on', 'off', 'RT', 'ORC')}
        rec = {l: (lv['RT'][l] - lv['on'][l]) / (lv['ORC'][l] - lv['on'][l]) if abs(lv['ORC'][l] - lv['on'][l]) > 1e-6 else None
               for l in W}
        r['levels'] = lv
        r['recovery_RT_over_ORC'] = rec
        res['bases'][b] = r
    # A → B2 で ROUTER − 守り が動いた分を層ごとに (B2 − A の寄与)
    res['shift_A_to_B2'] = {l: res['bases']['B2']['RT_vs_on'][l]['contrib'] - res['bases']['A']['RT_vs_on'][l]['contrib'] for l in W}
    res['shift_A_to_B2']['D'] = sum(res['shift_A_to_B2'][l] for l in W)
    # e1 raw の順の list 単体 (ORC の C2a の値は raw の順そのもの) と C の list の守りなしの C2a の差 = 送り先の余地
    res['c2a_room_raw_minus_off'] = {b: res['bases'][b]['levels']['ORC']['C2a'] - res['bases'][b]['levels']['off']['C2a'] for b in ('A', 'B2')}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), ensure_ascii=False, indent=1)
    for b in ('A', 'B2'):
        r = res['bases'][b]['RT_vs_on']
        print(f'[{b}] RT − 守り D {r["D"]:+.4f}')
        for l in W:
            c = r[l]['cells']
            print(f'  {l}: 寄与 {r[l]["contrib"]:+.4f} 送り {r[l]["sent_frac"]:.0%} |',
                  ' '.join(f'{k} {v["frac"]:.1%}×{v["per_mol"]:+.3f}={v["contrib"]:+.4f}' for k, v in c.items()))
        print('  取り返し率', {l: (None if v is None else round(v, 2)) for l, v in res['bases'][b]['recovery_RT_over_ORC'].items()})
    print('A→B2 の寄与の移り', {k: round(v, 4) for k, v in res['shift_A_to_B2'].items()})
    print('C2a の送り先の余地 (raw − 守りなし)', {k: round(v, 4) for k, v in res['c2a_room_raw_minus_off'].items()})


if __name__ == '__main__':
    main()
