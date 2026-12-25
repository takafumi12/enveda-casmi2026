"""PROP-147 段 3 の判定の残り (読みは experiments/evidence/p147-rule/rule.json に値の前に固定)。.venv、CPU、学習なし (保存の腕と score.json を読むだけ)。

  --stage side    : 併記 (§3.2、判定に使わない)。scripts/p147/s2_side.py の器を段 3 の対に写す: 低い帯・C2a 抜き・D(f)・D_EV1^w (zpopw)・
                    遠い帯 (farband)・守り 3 組 (MM2-A・MB32・E180) と拒否の層 E180 兄弟なし (§2.6 の 4 の条件に使う)・守りなしの腕の C2a
                    (p147-rule-guard-note-from-p146、s3fc の guard_note) → experiments/evidence/p147-s3/side.json・zpopw_*.json・farband_*.json
  --stage fixslot : B の固定の LB 枠 (守りなしの B3mc) の手元の値を主と同じ読み (S2.pair_read、s = √(SE² + τ² + SD_split²/5)) で:
                    B3mc 守りなし − A 守りつき・− B2 守りつき・− B3mn 守りつき → experiments/evidence/p147-s3/fixslot.json
usage: PYTHONHASHSEED=0 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/s3_side.py --stage ...
"""
import argparse, json, os, sys, time

os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136')); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_b as FB  # noqa: E402
import s1_side as S1  # noqa: E402
import s2_side as SS2  # noqa: E402

XR, FX, S2 = FB.XR, FB.FX, FB.S2
MAIN = XR.MAIN
EV = os.path.join(ROOT, 'experiments/evidence/p147-s3')
PM = os.path.join(MAIN, 'processed/p147/fit_b/ev1_s3.parquet')
T0 = time.time()
PAIRS3 = [('B3mn_on', 'B2_on'), ('B3me_on', 'B3mn_on'), ('B3mc_on', 'B3me_on'), ('B3mc_on', 'B2_on'), ('B3mn_on', 'A_on'),
          ('B3mc_off', 'A_on'), ('B3mc_off', 'B2_on'), ('B3mn_off', 'B3mn_on')]
GPAIRS3 = (('B3mn', 'B2'), ('B3me', 'B3mn'), ('B3mc', 'B3me'), ('B3mc', 'B2'), ('B3me', 'B2e'), ('B3mn', 'A'),
           ('B3mc_off', 'A'), ('B3mc_off', 'B2'), ('B3mn_off', 'B3mn'))


def log(*a):
    print(f'[p147 s3_side {time.time()-T0:.0f}s]', *a, flush=True)


def guards3(rng):
    SS2.EV = EV                       # thetas() は段 3 の score.json の θ と一致を assert
    sts = ('A', 'B2', 'B2e', 'B3mn', 'B3me', 'B3mc')
    TH = SS2.thetas(sts)
    gv = {st: SS2.guard_vec(st, TH, 'on') for st in sts}
    gv['B3mc_off'] = SS2.guard_vec('B3mc', TH, 'off'); gv['B3mn_off'] = SS2.guard_vec('B3mn', TH, 'off')
    log('守りの組の点', 'done')
    PRD = os.path.join(MAIN, 'processed')
    tm = pd.read_parquet(os.path.join(PRD, 'p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(PRD, 'p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k')
    assert len(tm) == 1572 and tm.molecule_id.nunique() == 1572
    is_sib = dict(zip(tm.molecule_id.astype(str), tm.tc_max >= 0.7))
    res = {}
    for x, y in GPAIRS3:
        r = {}
        for p, ls in (('MM2-A', ['mm2a_0', 'mm2a_1', 'mm2a_2']), ('MB32', ['mb32']), ('E180', ['e180_400', 'e180_rest1172'])):
            dx = np.concatenate([gv[x][l][2] for l in ls]); dy = np.concatenate([gv[y][l][2] for l in ls])
            lay = np.concatenate([gv[x][l][0] for l in ls]); mid = np.concatenate([gv[x][l][1] for l in ls])
            assert all((gv[x][l][1] == gv[y][l][1]).all() for l in ls)
            dd = dx - dy
            r[p] = S1.boot(dd, rng)
            r[p]['layers'] = {c: int((lay == c).sum()) for c in np.unique(lay)}
            r[p]['by_layer'] = {c: S1.boot(dd[lay == c], rng) for c in np.unique(lay)}
            if p == 'E180':
                assert len(mid) == 1572 and all(m in is_sib for m in mid)
                sm = np.array([bool(is_sib[m]) for m in mid])
                r['E180_nosib'] = S1.boot(dd[~sm], rng); r['E180_sib'] = S1.boot(dd[sm], rng)
                assert r['E180_nosib']['n'] == 1025, r['E180_nosib']['n']
                q = r['E180_nosib']
                r['E180_nosib']['reject_hit'] = bool(q['moved'] >= 10 and q['hi'] < 0)
        res[f'{x}-{y}'] = r
    return res


def stage_side():
    pj = os.path.join(EV, 'side.json'); assert not os.path.exists(pj), pj
    S2.set_partner(XR.E1W_R)
    S1.PAIRS, S1.EV, S1.PM = PAIRS3, EV, PM
    rng = np.random.default_rng(S1.BSEED)
    X = pd.read_parquet(PM); X['molecule_id'] = X.molecule_id.astype(str)
    S = json.load(open(os.path.join(EV, 'score.json')))
    rep = dict(prop='PROP-147', id='p147-s3 (併記)', rule='experiments/evidence/p147-rule/rule.json', per_mol=os.path.relpath(PM, MAIN),
               note='判定に使わない (§3.2)。ただし E180 兄弟なしは §2.6 の 4 (B3mn の tie) の条件。帯・守りの組の CI は分子の bootstrap (狭い側)')
    rep['bands'], rep['band_n'] = S1.bands(X, rng)
    log('帯', {k: (v['C2a|low'].get('pt'), v['C2b|low'].get('pt'), v['D_low_3layer']['pt']) for k, v in rep['bands'].items()})
    rep['c2a_out_Df'] = S1.c2a_out_df(S)
    rep['zpopw'] = {'B3mn-B2': S1.cli('zpopw', 'B3mn_on', 'B2_on', 'B3mn-B2'), 'B3me-B3mn': S1.cli('zpopw', 'B3me_on', 'B3mn_on', 'B3me-B3mn'),
                    'B3mc-B3me': S1.cli('zpopw', 'B3mc_on', 'B3me_on', 'B3mc-B3me'),
                    'B3mcoff-Aon': S1.cli('zpopw', 'B3mc_off', 'A_on', 'B3mcoff-Aon'), 'B3mcoff-B2on': S1.cli('zpopw', 'B3mc_off', 'B2_on', 'B3mcoff-B2on')}
    rep['farband'] = {'B3mn-B2': S1.cli('farband', 'B3mn_on', 'B2_on', 'B3mn-B2', verdict='tie'),
                      'B3mc-B3me': S1.cli('farband', 'B3mc_on', 'B3me_on', 'B3mc-B3me', verdict='tie')}
    log('zpopw', rep['zpopw']['B3mn-B2']['line'][:300]); log('farband', rep['farband']['B3mn-B2']['line'][:300])
    lv = S['levels']
    rep['guard_note_c2a'] = {st: dict(off_C2a=lv[st]['off']['C2a'], A_on_C2a=lv['A']['on']['C2a'], B2_on_C2a=lv['B2']['on']['C2a'],
                                      diff_vs_A_on=round(lv[st]['off']['C2a'] - lv['A']['on']['C2a'], 5),
                                      diff_vs_B2_on=round(lv[st]['off']['C2a'] - lv['B2']['on']['C2a'], 5),
                                      own_on_C2a=lv[st]['on']['C2a']) for st in ('B2', 'B3mn', 'B3me', 'B3mc')}
    rep['guards3'] = guards3(rng)
    log('守り', {k: {p: (v[p]['pt'], v[p]['lo'], v[p]['hi'], v[p].get('reject_hit')) for p in v if p != 'E180_sib'} for k, v in rep['guards3'].items()})
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=float)
    log('書いた', pj)


def stage_fixslot():
    pj = os.path.join(EV, 'fixslot.json'); assert not os.path.exists(pj), pj
    S2.set_partner(XR.E1W_R)
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    AB = os.path.join(FB.OUTB, 'arms')
    R_ = {'A': XR.run_arms(E, ke, FB.ARMS_A)}
    for st in ('B2', 'B3mn', 'B3mc'):
        R_[st] = XR.run_arms(E, ke, AB, prefix=st)
    S = json.load(open(os.path.join(EV, 'score.json')))
    for st in R_:          # score.json と同じ点 (同じ規則・同じ oof)
        for v in ('on', 'off'):
            lv = FX.lvx(R_[st][2][v], {c: lay == c for c in FX.LAY})
            assert abs(lv['D_EV1'] - S['levels'][st][v]['D_EV1']) < 1e-9, (st, v, lv['D_EV1'], S['levels'][st][v]['D_EV1'])
    res = dict(prop='PROP-147', id='p147-s3 (B の固定の LB 枠)', rule='experiments/evidence/p147-rule/rule.json (lb.fixed_B_slot)', tau=TAU, pairs={})
    for b in ('A', 'B2', 'B3mn'):
        res['pairs'][f'B3mc_off-{b}_on'] = S2.pair_read(E, R_['B3mc'][2]['off'], R_[b][2]['on'], cells, lay, R_['B3mc'][1]['off'], R_[b][1]['on'], TAU)
    q = res['pairs']['B3mc_off-A_on']['D_EV1x']
    res['lb_stop_main_hi_lt0'] = bool(q['hi'] < 0)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=FB.FA._j)
    log('fixslot', {k: (v['D_EV1x']['pt'], v['D_EV1x']['lo'], v['D_EV1x']['hi']) for k, v in res['pairs'].items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['side', 'fixslot'])
    a = ap.parse_args()
    dict(side=stage_side, fixslot=stage_fixslot)[a.stage]()
