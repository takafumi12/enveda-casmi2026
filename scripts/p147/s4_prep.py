"""PROP-147 考察レビュー 1 巡目の反映 (段 4 の承認メモの材料、判定に使わない)。.venv、CPU 軽、学習なし (保存の分子ごとの表を読むだけ)。
  --stage src   : 源の分け (評価プロトコル §2.3・§4、R2)。EV1 の C2a・C2b を J-alt (source j_alt) と補い (dev_np_c2a・dev_np_c2b) に分け、
                  対ごとに差の点と分子の bootstrap の 95% CI (τ・割りの揺れを含まない狭い側)。「割れ」= 片方の CI が 0 を含まず、
                  もう片方の点が逆の符号で、その CI も 0 を含まない (正典の「片方の 95% CI が 0 を含まず逆向き」を両方で読む厳しい側と、
                  片方だけで読む緩い側の両方を記録)
  --stage zpopw : ZPOPW (casmi.zpopw.contrast) を守りなし − 守りつき (B2・B3mn・B3mc) と LB の 5 欄の − A+守り で。τ は score.json の
                  同じ対の pair_read から借りる (extra_from)。守りなし − 守りつき の D_w の CI を出す (追加の論点)
  --stage band  : LB の帯 (scripts/p137/lb_band.py の band_of = p128_band.band、ρ 0.35・τ0 0.010・n 124・2σ_T4²)。対ごとに
                  中心 3 つ (H_w = ρ·D_w を登録の中心、H_raw = ρ·D、H_out = ρ·(C2a 抜き)) と SE・τ・帯。SE は分子ごとの差の混ぜ
                  (動く分子の割合を含む)。材料は交差 10 本の平均 (提出は final_train の C なので代理、§10)
出力: experiments/evidence/p147-s4prep/{src_split,zpopw,lb_band}.json (分子ごとの表は書かない)
usage: PYTHONHASHSEED=0 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p147/s4_prep.py --stage src|zpopw|band
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'scripts/p137')]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi import zpopw as ZP  # noqa: E402

MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
FB = os.path.join(MAIN, 'processed/p147/fit_b')
EVR = os.path.join(ROOT, 'experiments/evidence')
OUT = os.path.join(EVR, 'p147-s4prep')
NB, BSEED = 2000, 20261116
LB_A = 0.401   # δ_R+守り (casmi26-p136d-src 版 2、submission-p136d-lb)


def table():
    a = pd.read_parquet(os.path.join(FB, 'ev1_s2.parquet'))
    b = pd.read_parquet(os.path.join(FB, 'ev1_s3.parquet'))
    p = pd.read_parquet(os.path.join(FB, 'ev1_s2_pop.parquet'))
    for x in (b, p):
        assert (x.molecule_id.values == a.molecule_id.values).all()
    assert np.abs(a.B2_on - b.B2_on).max() == 0 and np.abs(a.A_on - p.A_on).max() == 0, '表どうしの土台の列が一致しない'
    X = a.copy()
    for c in ('B3mn_on', 'B3mn_off', 'B3me_on', 'B3me_off', 'B3mc_on', 'B3mc_off'):
        X[c] = b[c].values
    X['Ap_on'] = p.Ap_on.values
    X['molecule_id'] = X.molecule_id.astype(str)
    assert len(X) == 1571 and X.molecule_id.is_unique
    return X


def boot(d, rng):
    n = len(d)
    bs = d[rng.integers(0, n, (NB, n))].mean(1)
    return dict(n=int(n), pt=round(float(d.mean()), 5), lo=round(float(np.percentile(bs, 2.5)), 5), hi=round(float(np.percentile(bs, 97.5)), 5),
                moved=int((np.abs(d) > 1e-12).sum()), mol_equiv=round(float(d.sum()), 2))


SRC_PAIRS = [('B1_on', 'A_on'), ('B2_on', 'B1_on'), ('B2_on', 'A_on'), ('B3mn_on', 'B2_on'), ('B2_off', 'B2_on'), ('B3mc_off', 'A_on')]


def stage_src():
    X = table(); rng = np.random.default_rng(BSEED)
    res = dict(prop='PROP-147', id='p147-s4prep (源の分け)', note='分子の bootstrap 2,000 回 (τ・割りの揺れを含まない、狭い側)。J-alt = source j_alt、補い = dev_np_c2a・dev_np_c2b',
               n={c: {s: int(((X.layer == c) & (X.source == s)).sum()) for s in X.source[X.layer == c].unique()} for c in ('C2a', 'C2b')}, pairs={})
    for a, b in SRC_PAIRS:
        d = (X[a] - X[b]).values; r = {}
        for c in ('C2a', 'C2b'):
            mj = ((X.layer == c) & (X.source == 'j_alt')).values
            mh = ((X.layer == c) & (X.source != 'j_alt')).values
            assert mj.sum() > 100 and mh.sum() > 100
            j, h = boot(d[mj], rng), boot(d[mh], rng)
            sig_j, sig_h = (j['lo'] > 0 or j['hi'] < 0), (h['lo'] > 0 or h['hi'] < 0)
            opp = j['pt'] * h['pt'] < 0
            r[c] = dict(j_alt=j, hokan=h, split_loose=bool(opp and (sig_j or sig_h)), split_strict=bool(opp and sig_j and sig_h),
                        share_j_alt=round(float(d[mj].sum() / d[mj | mh].sum()), 3) if abs(d[mj | mh].sum()) > 1e-9 else None)
        res['pairs'][f'{a}-{b}'] = r
    json.dump(res, open(os.path.join(OUT, 'src_split.json'), 'w'), indent=1, ensure_ascii=False)
    for k, v in res['pairs'].items():
        print(k, {c: (v[c]['j_alt']['pt'], v[c]['j_alt']['lo'], v[c]['j_alt']['hi'], '|', v[c]['hokan']['pt'], v[c]['hokan']['lo'], v[c]['hokan']['hi'],
                      'split', v[c]['split_loose'], v[c]['split_strict'], 'share_j', v[c]['share_j_alt']) for c in ('C2a', 'C2b')})


def score_pair(st, key, v=None):
    S = json.load(open(os.path.join(EVR, f'p147-{st}/score.json')))
    p = S['pairs'][key]
    return p[v] if v else p


ZP_PAIRS = {  # 名前: (a, b, τ の借り元 (段・鍵・on/off) か None)
    'B2off-B2on': ('B2_off', 'B2_on', ('s2', 'B2:off-on', None)),
    'B3mnoff-B3mnon': ('B3mn_off', 'B3mn_on', ('s3', 'B3mn:off-on', None)),
    'B3mcoff-B3mcon': ('B3mc_off', 'B3mc_on', ('s3', 'B3mc:off-on', None)),
    'B2on-Aon': ('B2_on', 'A_on', ('s2', 'B2-A', 'on')),
    'B2off-Aon': ('B2_off', 'A_on', None),
    'B3mnon-Aon': ('B3mn_on', 'A_on', ('s3', 'B3mn-A', 'on')),
    'B3mcoff-Aon': ('B3mc_off', 'A_on', None),
    'Apop-Aon': ('Ap_on', 'A_on', None),
    'B3mnon-B2on': ('B3mn_on', 'B2_on', ('s3', 'B3mn-B2', 'on')),
}


def zp_all(X):
    out = {}
    for nm, (a, b, src) in ZP_PAIRS.items():
        ex = score_pair(*src) if src else None
        R = ZP.contrast(X[['molecule_id', 'layer', a, b]], a, b, extra_from=ex)
        out[nm] = dict(D=R['D_EV1'], Dw=R['D_EV1w'], cells={c: dict(raw=R['cells'][c]['raw'], w=R['cells'][c]['w']) for c in ('C1', 'C2a', 'C2b')},
                       tau_src=None if src is None else list(src), tau=R['tau'])
    return out


def stage_zpopw():
    X = table()
    out = zp_all(X)
    json.dump(dict(prop='PROP-147', id='p147-s4prep (ZPOPW)', note='casmi.zpopw.contrast。τ の借り元が無い対は D の τ 0.0011 (§4.0)', pairs=out),
              open(os.path.join(OUT, 'zpopw.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    for k, v in out.items():
        print(k, 'D', round(v['D']['pt'], 4), [round(v['D']['lo_s'], 4), round(v['D']['hi_s'], 4)], 'Dw', round(v['Dw']['pt'], 4),
              [round(v['Dw']['lo_s'], 4), round(v['Dw']['hi_s'], 4)], {c: (round(v['cells'][c]['raw']['pt'], 4), round(v['cells'][c]['w']['pt'], 4)) for c in ('C1', 'C2a', 'C2b')})


BAND_PAIRS = {  # LB の対: 名前 → (a, b)
    'B2on-Aon': ('B2_on', 'A_on'), 'B2off-Aon': ('B2_off', 'A_on'), 'B3mnon-Aon': ('B3mn_on', 'A_on'),
    'B3mcoff-Aon': ('B3mc_off', 'A_on'), 'Apop-Aon': ('Ap_on', 'A_on'),
    'B2off-B2on': ('B2_off', 'B2_on'), 'B3mnon-B2on': ('B3mn_on', 'B2_on'), 'B3mcoff-B2on': ('B3mc_off', 'B2_on'),
}


def stage_band():
    import lb_band as LB7          # scripts/p137/lb_band.py (p128_band.band を包む)
    B = LB7.B
    X = table()
    S = X[['molecule_id', 'layer', 'source']].reset_index(drop=True)
    Z = json.load(open(os.path.join(OUT, 'zpopw.json')))['pairs']
    res = dict(prop='PROP-147', id='p147-s4prep (LB の帯)', fixed=dict(rho=B.RHO, rho_range=[B.RHO_LO, B.RHO_HI], tau0=B.TAU0, sigma_T4=B.SIG, n_lb=B.N, lb_A=LB_A),
               material='EV1 の分子ごとの差 (交差 10 本 × 8 seed の平均、腕ごとの θ、ev1_s2・ev1_s3・ev1_s2_pop)。提出は final_train の C (16 seed、NB 8 本) なので代理',
               centers_def=dict(H_w='ρ × D_EV1^w (ZPOPW、登録の中心)', H_raw='ρ × D_EV1 (重みなし、上側の参考)', H_out='ρ × (0.2·C1 + 0.3·C2b) (C2a の得が移らない下側)'),
               pairs={})
    for nm, (a, b) in BAND_PAIRS.items():
        d = (X[a] - X[b]).values
        assert np.isfinite(d).all() and (np.abs(d) > 1e-12).any(), (nm, '差が全部 0 か NaN')
        bo = LB7.band_of(S, d)
        m = bo['main']; p = bo['parts']
        hw = m['half_width']
        d_out = 0.2 * p['C1'] + 0.3 * p['C2b']
        zk = nm if nm in Z else None
        dw = Z[zk]['Dw']['pt'] if zk else None
        cen = dict(H_raw=B.RHO * bo['D3_tt'], H_out=B.RHO * d_out)
        if dw is not None:
            cen['H_w'] = B.RHO * dw
        reg = cen.get('H_w', cen['H_raw'])
        # 中心の不確かさの τ (p128_band) は D3 を使う。H_w の帯は半幅を同じにして中心だけ替える (p143 の skew の版と同じ扱い)
        r = dict(pair=f'{a} − {b}', parts=p, D3=bo['D3_tt'], D_w=dw, D_c2a_out=d_out, centers=cen, center_registered=reg,
                 se=m['se'], tau=m['tau'], half_width=hw, band=[reg - hw, reg + hw], band_H_out=[cen['H_out'] - hw, cen['H_out'] + hw],
                 moved_frac=float((np.abs(d) > 1e-9).mean()), moved_frac_by_layer=m['moved_frac'],
                 moved_public=round(float((np.abs(d) > 1e-9).mean()) * B.N, 1), detect=LB7.detect_table(dict(m, center=reg, delta=[reg - hw, reg + hw])))
        if b == 'A_on':
            r['lb_abs'] = [LB_A + reg - hw, LB_A + reg + hw]; r['lb_center_abs'] = LB_A + reg
        res['pairs'][nm] = r
    json.dump(res, open(os.path.join(OUT, 'lb_band.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    for k, v in res['pairs'].items():
        print(k, 'D', round(v['D3'], 4), 'Dw', None if v['D_w'] is None else round(v['D_w'], 4), 'out', round(v['D_c2a_out'], 4),
              'ctr', {c: round(x, 4) for c, x in v['centers'].items()}, 'se', round(v['se'], 4), 'tau', round(v['tau'], 4), 'hw', round(v['half_width'], 4),
              'band', [round(x, 4) for x in v['band']], 'moved', round(v['moved_frac'], 3), v['moved_public'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['src', 'zpopw', 'band'])
    os.makedirs(OUT, exist_ok=True)
    {'src': stage_src, 'zpopw': stage_zpopw, 'band': stage_band}[ap.parse_args().stage]()
