"""PROP-147 段 1 の併記 (判定に使わない、§3.2)。.venv、CPU 軽、学習なし (保存の腕と score.json を読むだけ)。

  (1) 低い帯 (正解の pop ≤ 3.75、境界 3.75・6.03、正解の pop = zpopw の ev1_w.parquet の tpop = feat_r の y=1 の pop の最大) の層ごとの差
      (分子の bootstrap 2,000 回)。対 = B1−A・B1e−B1・B1all−A・B1h−A・B1ns−B1 (守りつき)・B1 守りなし − A 守りつき (p146 の守りの注記)
  (2) C2a 抜き 0.2·C1 + 0.3·C2b と D(f) (score.json の層の点と s から、層の分子は独立として s を合成)
  (3) D_EV1^w (scripts/zpopw.py)・遠い帯 (scripts/farband.py) を主の対と B1e−B1 で
  (4) 守り 3 組 (MM2-A・MB32・E180) と拒否の層 E180 兄弟なし (p048 の tasks_meta × sib、tc_max ≥ 0.7 が兄弟あり、p135 e180_sib.py と同じ印)。
      腕ごとに まとめた C (FX.agg_arm = 8 seed の確率の平均で並べ raw の平均で守り、θ は腕の規則) を 10 本平均。
      「触った」= RR が変わった分子 (正典の下限)。hit = 触った ≥ 10 かつ上端 < 0
出力: experiments/evidence/p147-s1/side.json・zpopw_*.json・farband_*.json
usage: PYTHONHASHSEED=0 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/s1_side.py
"""
import json, os, pickle, subprocess, sys

os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_xr as XR  # noqa: E402

FX = XR.FX
MAIN = XR.MAIN
EV = os.path.join(ROOT, 'experiments/evidence/p147-s1')
PM = os.path.join(MAIN, 'processed/p147/fit_b/ev1_s1.parquet')
ARMS_A = os.path.join(XR.OUTD, 'arms'); ARMS_B = os.path.join(MAIN, 'processed/p147/fit_b/arms')
NB, BSEED = 2000, 20261115
BCUT = (3.75, 6.03)
PAIRS = [('B1_on', 'A_on'), ('B1e_on', 'B1_on'), ('B1all_on', 'A_on'), ('B1h_on', 'A_on'), ('B1ns_on', 'B1_on'),
         ('B1_off', 'A_on'), ('B1_off', 'B1_on')]


def log(*a):
    print('[p147 s1_side]', *a, flush=True)


def boot(d, rng):
    n = len(d)
    if n == 0:
        return dict(n=0)
    b = d[rng.integers(0, n, (NB, n))].mean(1)
    return dict(n=int(n), pt=round(float(d.mean()), 5), lo=round(float(np.percentile(b, 2.5)), 5),
                hi=round(float(np.percentile(b, 97.5)), 5), moved=int((np.abs(d) > 1e-12).sum()), mol_equiv=round(float(d.sum()), 2))


def bands(X, rng):
    W = pd.read_parquet(os.path.join(MAIN, 'processed/zpopw/ev1_w.parquet'))
    W['molecule_id'] = W.molecule_id.astype(str)
    X = X.merge(W[['molecule_id', 'tpop']], on='molecule_id', how='left', validate='one_to_one')
    assert len(X) == 1571 and X.tpop.notna().sum() > 800, X.tpop.notna().sum()
    X['band'] = np.where(X.tpop.isna(), 'na', np.where(X.tpop <= BCUT[0], 'low', np.where(X.tpop <= BCUT[1], 'mid', 'high')))
    out = {}
    for a, b in PAIRS:
        d = (X[a] - X[b]).values
        r = {}
        for c in ('C1', 'C2a', 'C2b'):
            for bd in ('low', 'mid', 'high', 'na'):
                m = ((X.layer == c) & (X.band == bd)).values
                r[f'{c}|{bd}'] = boot(d[m], rng)
        # 低い帯の 3 層を重み (C1 0.2・C2a 0.3・C2b 0.3) で (zbigrank-check と同じ合成)
        lm = {c: ((X.layer == c) & (X.band == 'low')).values for c in ('C1', 'C2a', 'C2b')}
        bs = np.zeros(NB)
        for c, w in (('C1', 0.2), ('C2a', 0.3), ('C2b', 0.3)):
            dd = d[lm[c]]; bs += w * dd[rng.integers(0, len(dd), (NB, len(dd)))].mean(1)
        pt = sum(w * d[lm[c]].mean() for c, w in (('C1', 0.2), ('C2a', 0.3), ('C2b', 0.3)))
        r['D_low_3layer'] = dict(pt=round(float(pt), 5), lo=round(float(np.percentile(bs, 2.5)), 5), hi=round(float(np.percentile(bs, 97.5)), 5))
        out[f'{a}-{b}'] = r
    nb = {f'{c}|{bd}': int(((X.layer == c) & (X.band == bd)).sum()) for c in ('C1', 'C2a', 'C2b') for bd in ('low', 'mid', 'high', 'na')}
    return out, nb


def c2a_out_df(S):
    out = {}
    for k, p in S['pairs'].items():
        if ':' in k:
            continue
        for v in ('on', 'off'):
            q = p[v]
            pt = 0.2 * q['C1']['pt'] + 0.3 * q['C2b']['pt']
            s = float(np.sqrt((0.2 * q['C1']['s']) ** 2 + (0.3 * q['C2b']['s']) ** 2))
            da, db = q['C2a']['pt'], q['C2b']['pt']
            fstar = (db / (db - da)) if da * db < 0 else None      # Δ_C2a·f + Δ_C2b·(1−f) = 0 の f (符号が同じなら無し)
            out[f'{k}|{v}'] = dict(c2a_out=dict(pt=round(pt, 5), s=round(s, 5), lo=round(pt - 1.96 * s, 5), hi=round(pt + 1.96 * s, 5)),
                                   Df_fstar=None if fstar is None else round(float(fstar), 3),
                                   Df_note='C2a・C2b の差が同じ符号 (どの f でも符号が変わらない)' if fstar is None else 'f > f* で D(f) の符号が C2a 側')
    return out


def cli(script, a, b, tag, extra=None, verdict=None):
    fj = os.path.join(EV, f'{script}_{tag}.json')
    cmd = [sys.executable, os.path.join(ROOT, f'scripts/{script}.py'), PM, a, b, '--json', fj]
    if extra:
        cmd += ['--extra-from', extra]
    if verdict:
        cmd += ['--verdict', verdict]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return dict(json=os.path.relpath(fj, ROOT), line=r.stdout.strip()[-1200:])


def guard_vec(d, prefix, TH, which='on'):
    G = FX.F4.guard_frame(); out = {}
    for l in FX.GLANES:
        kl = list(G.molecule_id[G.new_lane == l])
        lv = np.mean([FX.agg_arm(nm, TH[nm]['theta_value'], kl, lane=l, pr=pickle.load(open(os.path.join(d, nm, 'pred.pkl'), 'rb')))[which]
                      for nm in [f'{prefix}_{r}_h{h}' for r in FX.SPL for h in (0, 1)]], 0)
        out[l] = (np.asarray(G.layer[G.new_lane == l].values), np.asarray(G.molecule_id[G.new_lane == l].astype(str).values), np.asarray(lv))
    return out


def guards(rng):
    TH = {}
    for nm in [f'NPX_{r}_h{h}' for r in FX.SPL for h in (0, 1)]:
        TH[nm] = FX.theta_of(os.path.join(ARMS_A, nm, 'oof.pkl'))
    for st in ('B1', 'B1e'):
        for nm in [f'{st}_{r}_h{h}' for r in FX.SPL for h in (0, 1)]:
            TH[nm] = FX.theta_of(os.path.join(ARMS_B, nm, 'oof.pkl'))
    S = json.load(open(os.path.join(EV, 'score.json')))
    for st, d in S['theta'].items():       # θ が score.json と同じ (同じ規則・同じ oof)
        for nm, v in d.items():
            if nm in TH:
                assert abs(TH[nm]['theta_value'] - v['value']) < 1e-4, (nm, TH[nm]['theta_value'], v)
    gv = dict(A=guard_vec(ARMS_A, 'NPX', TH), B1=guard_vec(ARMS_B, 'B1', TH), B1e=guard_vec(ARMS_B, 'B1e', TH),
              B1_off=guard_vec(ARMS_B, 'B1', TH, 'off'))
    PRD = os.path.join(MAIN, 'processed')
    tm = pd.read_parquet(os.path.join(PRD, 'p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(PRD, 'p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k')
    assert len(tm) == 1572 and tm.molecule_id.nunique() == 1572
    is_sib = dict(zip(tm.molecule_id.astype(str), tm.tc_max >= 0.7))
    res = {}
    for x, y in (('B1', 'A'), ('B1e', 'B1'), ('B1_off', 'A'), ('B1_off', 'B1')):
        r = {}
        for p, ls in (('MM2-A', ['mm2a_0', 'mm2a_1', 'mm2a_2']), ('MB32', ['mb32']), ('E180', ['e180_400', 'e180_rest1172'])):
            dx = np.concatenate([gv[x][l][2] for l in ls]); dy = np.concatenate([gv[y][l][2] for l in ls])
            lay = np.concatenate([gv[x][l][0] for l in ls]); mid = np.concatenate([gv[x][l][1] for l in ls])
            assert all((gv[x][l][1] == gv[y][l][1]).all() for l in ls)
            dd = dx - dy
            r[p] = boot(dd, rng)
            r[p]['layers'] = {c: int((lay == c).sum()) for c in np.unique(lay)}
            if p == 'E180':
                assert len(mid) == 1572 and all(m in is_sib for m in mid)
                sm = np.array([bool(is_sib[m]) for m in mid])
                r['E180_nosib'] = boot(dd[~sm], rng); r['E180_sib'] = boot(dd[sm], rng)
                assert r['E180_nosib']['n'] == 1025, r['E180_nosib']['n']
                q = r['E180_nosib']
                r['E180_nosib']['reject_hit'] = bool(q['moved'] >= 10 and q['hi'] < 0)
        res[f'{x}-{y}'] = r
    return res


def main():
    pj = os.path.join(EV, 'side.json'); assert not os.path.exists(pj), pj
    XR.S2.set_partner(XR.E1W_R)      # θ は相手 (R_m の窓) の gap で決まる (fit_b.stage_score と同じ)
    rng = np.random.default_rng(BSEED)
    X = pd.read_parquet(PM); X['molecule_id'] = X.molecule_id.astype(str)
    S = json.load(open(os.path.join(EV, 'score.json')))
    rep = dict(prop='PROP-147', id='p147-s1 (併記)', rule='experiments/evidence/p147-rule/rule.json', per_mol=os.path.relpath(PM, MAIN),
               note='判定に使わない (§3.2)。帯の CI は分子の bootstrap (τ・割りの揺れを含まない、狭い側)')
    rep['bands'], rep['band_n'] = bands(X, rng)
    log('帯', {k: (v['C2a|low'].get('pt'), v['C2a|low'].get('lo'), v['C2a|low'].get('hi')) for k, v in rep['bands'].items()})
    rep['c2a_out_Df'] = c2a_out_df(S)
    ex = os.path.join(EV, 'score.json')
    rep['zpopw'] = {'B1-A': cli('zpopw', 'B1_on', 'A_on', 'B1-A'), 'B1e-B1': cli('zpopw', 'B1e_on', 'B1_on', 'B1e-B1'),
                    'B1off-Aon': cli('zpopw', 'B1_off', 'A_on', 'B1off-Aon')}
    rep['farband'] = {'B1-A': cli('farband', 'B1_on', 'A_on', 'B1-A', verdict='positive'),
                      'B1e-B1': cli('farband', 'B1e_on', 'B1_on', 'B1e-B1', verdict='tie')}
    log('zpopw', rep['zpopw']['B1-A']['line'][:300]); log('farband', rep['farband']['B1-A']['line'][:300])
    rep['guards3'] = guards(rng)
    log('守り', {k: {p: (v[p]['pt'], v[p]['lo'], v[p]['hi'], v[p].get('reject_hit')) for p in v if p != 'E180_sib'} for k, v in rep['guards3'].items()})
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=float)
    log('書いた', pj)


if __name__ == '__main__':
    main()
