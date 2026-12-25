"""PROP-138 段 1: 遠い帯の器の自己検査 T1〜T5・遠い帯の床 (1d)・§3.4 の SE の実測 (p138-s1)。

  floor : δ@up1 の 16 seed (p134/fit/pred/ev1_per_mol.parquet の s7…s157) を 8 / 8 に 200 回 (rng 20261108、p134 fit.py の床と同じ引き方) 分け、
          D_far・A・層ごとの遠い帯の差の RMS。同じ引き方の D_EV1 の床が p134-base の 0.0011 と一致することを先に確かめる
  T1    : 全分子を遠い帯にした band_contrast が、判定の器 (judge_arms.pair) の C2a・C2b・D_EV1 の点・CI・hi_s と一致 (差 < 1e-12)
  T2・T3: 近さの表 (build_tc_table.py の table_meta.json)
  T4    : next-moves §1.3 の 5 帯の表 (NPX+守り = p137/fit/s1/ev1_s1 の X_on) を右閉じの 5 帯で再現 (n 一致・MRR 差 < 0.001)
  T5    : 足す前の judge_arms.judge_core (commit 88a9e4a6) と足した後の judge_core を同じ入力で回し、farband を除く出力が byte 一致
  se    : 実際の腕の対 (p133-s2・p135 の EV1 の腕) で D_far と D_EV1 の SE の比 (§3.4 の前提 ×1.65 の実測)
出力: experiments/evidence/p138-s1/s1.json・cli_example.txt
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p138/s1.py
"""
import importlib.util, io, json, os, subprocess, sys, time
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p134')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p133'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi import farband as FB  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p138-s1')
OLD_COMMIT = '88a9e4a6'
SEEDS16 = [7, 17, 27, 37, 47, 57, 67, 77, 87, 97, 107, 117, 127, 137, 147, 157]
NEXT_MOVES_13 = {   # next-moves-2026-11-11 §1.3 (n・MRR)
    'C1': [(22, 0.871), (59, 0.898), (122, 0.863), (195, 0.872), (93, 0.824)],
    'C2a': [(52, 0.359), (106, 0.486), (147, 0.559), (179, 0.650), (109, 0.760)],
    'C2b': [(16, 0.344), (50, 0.305), (72, 0.404), (72, 0.599), (277, 0.599)],
}
T0 = time.time()


def log(*a):
    print(f'[p138 s1 {time.time() - T0:.0f}s]', *a, flush=True)


def floor():
    P = pd.read_parquet(os.path.join(PR, 'p134/fit/pred/ev1_per_mol.parquet'))
    P['molecule_id'] = P.molecule_id.astype(str)
    tc = FB.load_tc(P.molecule_id).tc_up.values
    far = tc < FB.CUT
    perE = P[[f's{s}' for s in SEEDS16]].values.T
    lay = P.layer.values
    rng = np.random.default_rng(FB.BSEED)
    fl = {k: [] for k in ('D_EV1', 'D_far', 'A', 'C2a_far', 'C2b_far')}
    for _ in range(200):
        ix = rng.permutation(16); a, b = ix[:8], ix[8:]
        ma, mb = perE[a].mean(0), perE[b].mean(0)
        cd = {c: float(ma[lay == c].mean() - mb[lay == c].mean()) for c in FB.W}
        cf = {c: float(ma[(lay == c) & far].mean() - mb[(lay == c) & far].mean()) for c in FB.W_FAR}
        fl['D_EV1'].append(sum(FB.W[c] * cd[c] for c in FB.W))
        fl['A'].append(sum(FB.W_FAR[c] * cd[c] for c in FB.W_FAR))
        fl['D_far'].append(sum(FB.W_FAR[c] * cf[c] for c in FB.W_FAR))
        fl['C2a_far'].append(cf['C2a']); fl['C2b_far'].append(cf['C2b'])
    r = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in fl.items()}
    ref = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-base/fit.json')))['floor']['D_EV1']
    assert abs(r['D_EV1'] - ref) < 1e-12, ('D_EV1 の床が p134-base と違う (引き方の再現)', r['D_EV1'], ref)
    r.update(D_EV1_p134=ref, line_far=2 * r['D_far'], ratio_far_over_ev1=r['D_far'] / r['D_EV1'],
             src='p134/fit/pred/ev1_per_mol.parquet s7…s157 (δ@up1)', note='D_EV1 の床は p134-base と差 0 で再現 (同じ rng 20261108 の引き方)')
    return r


def per_from_p134(E):
    """T1・T5 の入力: δ@up1 の 16 seed から作った 20 腕 (seed の組を回す)。腕の中身は判定に使わない"""
    import judge_arms as JA
    P = pd.read_parquet(os.path.join(PR, 'p134/fit/pred/ev1_per_mol.parquet'))
    P = P.set_index(P.molecule_id.astype(str)).reindex(E.molecule_id)
    assert P.s7.notna().all()
    S = P[[f's{s}' for s in SEEDS16]].values.T
    arms = [a for a in JA.ROLE if a not in ('Ar71', 'Ar50')]
    PER = {}
    for i, a in enumerate(arms):
        ix = [(i + k) % 16 for k in range(8)]
        PER[a] = S[ix].copy()
    PER['X'] = S[8:].copy(); PER['A_prime'] = S[:8].copy()
    return PER


def t1(E, PER):
    import judge_arms as JA
    out = {}
    for a, b in [('X', 'A_prime'), ('D', 'C')]:
        J = JA.pair(E, PER, a, b)
        X = E[['molecule_id', 'layer', 'cl']].assign(_a=PER[a].mean(0), _b=PER[b].mean(0))
        R = FB.band_contrast(X, '_a', '_b', cut=1.01, tc=np.zeros(len(X)) + 0.5, seeds=(PER[a], PER[b]))
        diffs = {}
        for c in ('C1', 'C2a', 'C2b'):
            for k in ('lo', 'hi', 'se'):
                diffs[f'{c}.{k}'] = abs(R['cells'][c]['all'][k] - J[c][k])
            diffs[f'{c}.pt'] = abs(R['cells'][c]['all']['pt'] - J[c]['pt'])
        for k in ('pt', 'lo', 'hi', 'lo_s', 'hi_s', 'se'):
            diffs[f'D_EV1.{k}'] = abs(R['D_EV1'][k] - J['D_EV1'][k])
        A_ = 0.3 * J['C2a']['pt'] + 0.3 * J['C2b']['pt']
        diffs['D_far_all=A'] = abs(R['D_far']['pt'] - A_)
        diffs['A=C2_of_judge'] = abs(R['A']['pt'] - A_)
        diffs['A+0.2C1=D_EV1'] = abs(R['A']['pt'] + 0.2 * J['C1']['pt'] - J['D_EV1']['pt'])
        mx = max(diffs.values())
        assert mx < 1e-12, (a, b, {k: v for k, v in diffs.items() if v >= 1e-12})
        out[f'{a}-{b}'] = dict(max_abs=mx, n_checked=len(diffs))
    return out


def t4():
    S = pd.read_parquet(os.path.join(PR, 'p137/fit/s1/ev1_s1.parquet'))
    S['molecule_id'] = S.molecule_id.astype(str)
    R = FB.band_contrast(S.assign(_z=0.0), 'X_on', '_z', bands_right=True, tau_default=False, d_ev1_verdict='—')
    rows, mx_n, mx_m = {}, 0, 0.0
    for c, exp in NEXT_MOVES_13.items():
        for bl, (n, m) in zip(FB.BLAB, exp):
            got = R['bands5']['table'][f'{c}|{bl}']
            rows[f'{c}|{bl}'] = dict(n=got['n'], n_exp=n, mrr=round(got['lvl_a'], 4), mrr_exp=m)
            mx_n = max(mx_n, abs(got['n'] - n)); mx_m = max(mx_m, abs(got['lvl_a'] - m))
    assert mx_n == 0 and mx_m < 0.001, ('T4 不通過', mx_n, mx_m)
    # 既定 (左閉じ) で遠い帯 n と、右閉じとの違い (近さ = 0.70 ちょうどの分子)
    T = FB.load_tc(S.molecule_id)
    eq = {c: int(((T.tc_up.values == 0.70) & (S.layer.values == c)).sum()) for c in ('C1', 'C2a', 'C2b')}
    return dict(max_abs_n=mx_n, max_abs_mrr=mx_m, rows=rows, n_far_left=R['n'], tc_eq_070=eq,
                note='next-moves §1.3 は pd.cut の右閉じ (近さ 0.70 ちょうどを 0.55-0.70 の帯に)。器の遠い帯は < 0.70 (p138-rule) なので、C2a 3・C2b 1 分子が違う')


def t5(E, PER):
    import judge_arms as JA
    src = subprocess.check_output(['git', '-C', ROOT, 'show', f'{OLD_COMMIT}:scripts/p133/judge_arms.py']).decode()
    assert 'farband' not in src
    p = os.path.join(PR, 'p138', 'judge_arms_old.py')
    open(p, 'w').write(src)
    spec = importlib.util.spec_from_file_location('judge_arms_old', p); OLD = importlib.util.module_from_spec(spec); spec.loader.exec_module(OLD)
    import fit_arms as FA
    outs = {}
    for nm, P_ in (('p134_seeds', PER), ('shifted', {**PER, 'X': np.clip(PER['X'] + 0.05 * (E.layer.values != 'C1'), 0, 1)})):
        with redirect_stdout(io.StringIO()):
            Ro = OLD.judge_core(E, P_)
            Rn = JA.judge_core(E, P_)
        fb = Rn.pop('farband')
        so = json.dumps(Ro, indent=1, ensure_ascii=False, default=FA._j); sn = json.dumps(Rn, indent=1, ensure_ascii=False, default=FA._j)
        assert so == sn, f'T5 不通過 ({nm}): farband を足した judge の既存の鍵が違う'
        assert list(Rn.keys()) == list(Ro.keys())
        JA.FARBAND = False
        with redirect_stdout(io.StringIO()):
            Rf = JA.judge_core(E, P_)
        JA.FARBAND = True
        assert 'farband' not in Rf and json.dumps(Rf, indent=1, ensure_ascii=False, default=FA._j) == so
        outs[nm] = dict(bytes=len(so), equal=True, farband_pairs=list(fb), summary={k: v['summary'] for k, v in fb.items()},
                        reading={k: v['reading']['far'] for k, v in fb.items()})
    os.remove(p)
    return outs


def se_real():
    """実際の腕の対で D_far と D_EV1 の SE (bootstrap、τ なし) の比"""
    out = {}
    J = pd.read_parquet(os.path.join(PR, 'p133/fit/judge/ev1_per_mol.parquet'))
    for a, b in [('X', 'A_prime'), ('D_r3', 'A_prime'), ('C_a', 'A_prime'), ('D', 'C')]:
        R = FB.band_contrast(J, a, b, tau_default=False, d_ev1_verdict='—')
        out[f'p133:{a}-{b}'] = dict(D_EV1=R['D_EV1']['pt'], se_ev1=R['D_EV1']['se'], D_far=R['D_far']['pt'], se_far=R['D_far']['se'],
                                    A=R['A']['pt'], se_A=R['A']['se'], ratio_far_ev1=R['D_far']['se'] / R['D_EV1']['se'])
    K = pd.read_parquet(os.path.join(PR, 'p135/lb/c0/ev1_agg.parquet')).merge(
        pd.read_parquet(os.path.join(PR, 'p137/lb/ev1_mix.parquet'))[['molecule_id', 'NP+g']], on='molecule_id', validate='one_to_one')
    for a in ('C_a+g', 'D_r3+g', 'NP+g'):
        R = FB.band_contrast(K, a, 'A_prime+g', tau_default=False, d_ev1_verdict='—')
        out[f'lb:{a}-A_prime+g'] = dict(D_EV1=R['D_EV1']['pt'], se_ev1=R['D_EV1']['se'], D_far=R['D_far']['pt'], se_far=R['D_far']['se'],
                                        A=R['A']['pt'], se_A=R['A']['se'], ratio_far_ev1=R['D_far']['se'] / R['D_EV1']['se'])
    r = [v['ratio_far_ev1'] for v in out.values()]
    return dict(pairs=out, ratio_median=float(np.median(r)), ratio_range=[float(min(r)), float(max(r))],
                note='§3.4 の前提 (SE の比 ×1.65) の実測。SE は塊の bootstrap だけ (τ なし)')


def main():
    os.makedirs(EV, exist_ok=True)
    import judge_arms as JA
    R = dict(prop='PROP-138', id='p138-s1', cut=FB.CUT)
    tm = json.load(open(os.path.join(EV, 'table_meta.json')))
    import hashlib
    assert hashlib.sha256(open(FB.TC_PATH, 'rb').read()).hexdigest() == tm['sha256'], '近さの表が table_meta と違う'
    R['T2'] = tm['T2']; R['T3'] = tm['T3']; R['table_sha256'] = tm['sha256']
    R['floor'] = floor(); log('床', R['floor'])
    assert abs(R['floor']['D_far'] - FB.FLOOR_FAR) < 5e-6, ('farband.FLOOR_FAR を実測に合わせる', R['floor']['D_far'], FB.FLOOR_FAR)
    R['T4'] = t4(); log('T4 通過', R['T4']['max_abs_n'], R['T4']['max_abs_mrr'])
    with redirect_stdout(io.StringIO()):
        E = JA.ev1_frame_ext()
    PER = per_from_p134(E)
    R['T1'] = t1(E, PER); log('T1 通過', R['T1'])
    R['T5'] = t5(E, PER); log('T5 通過', {k: v['equal'] for k, v in R['T5'].items()})
    R['se'] = se_real(); log('SE の比', R['se']['ratio_median'], R['se']['ratio_range'])
    # CLI の例 (p133-s2 の X − A′)
    import farband as CLI
    buf = io.StringIO()
    with redirect_stdout(buf):
        CLI.main([os.path.join(PR, 'p133/fit/judge/ev1_per_mol.parquet'), 'X', 'A_prime'])
    open(os.path.join(EV, 'cli_example.txt'), 'w').write('$ .venv/bin/python scripts/farband.py data/processed/p133/fit/judge/ev1_per_mol.parquet X A_prime\n' + buf.getvalue())
    R['passed'] = dict(T1=True, T2=True, T3=True, T4=True, T5=True)
    R['sec'] = round(time.time() - T0)
    json.dump(R, open(os.path.join(EV, 's1.json'), 'w'), ensure_ascii=False, indent=1, default=float)
    log('完了', R['sec'])


if __name__ == '__main__':
    main()
