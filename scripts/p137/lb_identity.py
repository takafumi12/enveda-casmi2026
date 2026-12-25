"""PROP-137 の smoke の identity (.venv、CPU)。scripts/p133/lb_identity.py の写し (区画は visible だけ、腕は NP_full+守り、T の線は visible に替えた)。
元の説明: scripts/p130_identity.py (と p128_identity) の部品を大域の束縛し直しで使い、重み・θ を
区画ごとの腕 (visible_a = A′+守り の NB、他 = D_r3+守り の NB) にする。線はこのファイルで smoke の出力を見る前に固定して commit する。

  B2・G0・G3・E1 : p128_identity.b2_run (NB の ctab の 150 列を Dataset の木の text の重み 8 本で predict → s̄・r̄ → c127 の ranked_table・
                   guard(θ_腕)・cut → α_d・bp_allow・fill_short を独立に書いた作りで list を作り直し、NB の lists.json の off・on と全分子の文字列一致)
  H    : NB の p128_health.json の prop・arm・n_trees・theta_on が区画の腕と同じ
  m5   : 最終の submission.csv = list['on'] の stereo 除去 (.venv_fwd = NB の rdkit、--sub。全区画 on)
  S5   : fault の run.json の error に 'casmi26-p133d-c のファイルが MANIFEST と違う'
  W    : 答えの file は δ_J+守り の NB (p130g の smoke、data/processed/p130/smoke) と C の重みの分だけ違う: 同じ区画 (visible・visible_a は
         visible_g) の ctab の重み以外の列が行の順まで一致・p125 の出力・e1_err が一致 (p130_identity.w_run のまま)
  T    : e180_400 の (secs_c128 − 基準) × 5 ≤ 180 s (p130 と同じ線)。run 全体の秒の差は記述
出力: experiments/evidence/p133-smoke/identity.json (分子 id の例を含むので git 外)・identity_summary.json・sub.json
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p133/lb_identity.py [--runs ...]
"""
import argparse, json, os, subprocess, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'src')]
import p130_identity as P30  # noqa: E402  (import の時に p128_identity を p130 に束縛する → 下で 133 に束縛し直す)

I = P30.I
PR = I.PR
SM = os.path.join(PR, 'p137/smoke')
EV = os.path.join(ROOT, 'experiments/evidence/p137-smoke')
I.SM = P30.SM = SM
I.EV = P30.EV = EV
I.WEB_RUNS = {}
I.sub_of = lambda run: 'on'   # 2 本とも守りつきの kernel (g)。p128 の visible_d (守り off) の名前の規則は使わない
RUNS = ['visible']   # 論点 2 (a): hidden の分岐は 133 の smoke (d の 6 lane) で代表
P30.BASE = {r: os.path.join(PR, 'p130/smoke', 'visible_g' if r.startswith('visible') else r) for r in RUNS}
X_OF = lambda run: 'n'  # noqa: E731
FAULT_MSG = 'casmi26-p137-c のファイルが MANIFEST と違う'
LINES133 = dict(
    H=dict(rule="p128_health.json の prop == 'PROP-137'・arm・n_trees・theta_on が区画の腕 (dataset.json) と同じ"),
    W=P30.LINES130['W'],
    T=dict(rule='visible の (secs_c128 − 基準 visible_g の secs_c128) × 1 ≤ 60 s (木 182 < 基準 370 で増えない見込み)。run 全体の secs の差は記述', k=1.0, max_s=60.0, lane='visible'),
    S5=dict(rule=f"fault の run.json の error に '{FAULT_MSG}'"),
)


def boosters(x):
    import lightgbm as lgb
    ds = {d['x']: d for d in json.load(open(os.path.join(EV, 'dataset.json')))}[x]
    FJ = json.load(open(os.path.join(ds['tree'], 'features.json')))
    assert I.sha256(os.path.join(ds['tree'], 'MANIFEST.json')) == ds['manifest_sha'], (x, 'Dataset の木の MANIFEST が dataset.json と違う')
    assert FJ['arm'] == ds['arm'] and FJ['n_trees'] == ds['n_trees'] and FJ['theta'] == ds['theta']
    B = []
    for sd in FJ['seeds']:
        f = os.path.join(ds['tree'], 'models', f"{ds['arm']}_s{sd}.txt")
        assert I.sha256(f) == ds['models'][f"{ds['arm']}_s{sd}.txt"], (x, sd, '重みの sha が dataset.json と違う')
        b = lgb.Booster(model_file=f)
        assert b.current_iteration() == ds['n_trees']
        B.append(b)
    return B, FJ, ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='*', default=RUNS)
    ap.add_argument('--sub', action='store_true')
    a = ap.parse_args()
    if a.sub:
        return I.sub_check(a.runs)
    import lightgbm as lgb
    BX = {x: boosters(x) for x in ('n',)}
    rep = dict(lines={k: I.LINES[k] for k in ('pred', 'scale', 'lists', 'g3', 'e1', 'sub')}, lines133=LINES133, lightgbm=lgb.__version__, runs={})
    for run in a.runs:
        B, FJ, ds = BX[X_OF(run)]
        I.THETA_ON = float(ds['theta'])
        r = I.b2_run(run, B, FJ)
        h = json.load(open(os.path.join(I.wk(run), 'p128_health.json')))
        r['H'] = dict(prop=h.get('prop'), arm=h.get('arm'), n_trees=h.get('n_trees'), theta_on=h.get('theta_on'), kernel=h.get('kernel'),
                      expect=dict(arm=ds['arm'], n_trees=ds['n_trees'], theta_on=ds['theta']))
        r['H_pass'] = bool(h.get('prop') == 'PROP-137' and h.get('arm') == ds['arm'] and h.get('n_trees') == ds['n_trees']
                           and h.get('theta_on') == ds['theta'] and h.get('kernel') == 'g')
        r['W'] = P30.w_run(run, FJ)
        rep['runs'][run] = r
        print('[p137 id]', run, X_OF(run), json.dumps({k: r[k] for k in ('B2_pass', 'G0_pass', 'G3_pass', 'E1_pass', 'H_pass')}), 'W', r['W']['pass_'],
              r['W']['changed'], flush=True)
    subprocess.run([os.path.join(ROOT, '.venv_fwd/bin/python'), os.path.abspath(__file__), '--sub', '--runs', *a.runs], check=True)
    rep['m5'] = json.load(open(os.path.join(EV, 'sub.json')))
    try:
        fe = json.load(open(os.path.join(SM, 'fault', 'run.json'))).get('error') or ''
    except Exception as ex:   # noqa: BLE001
        fe = f'run.json が読めない {ex!r}'
    rep['S5'] = dict(error=fe[:300], fired=FAULT_MSG in fe)
    LT = LINES133['T']
    tl = rep['runs'].get(LT['lane'], {}).get('W', {}).get('T', {})
    dc = (tl.get('secs_c128') - tl.get('secs_c128_base')) if tl.get('secs_c128') is not None and tl.get('secs_c128_base') is not None else None
    rep['T'] = dict(lane=LT['lane'], d_secs_c128=dc, d_secs_c128_x_k=None if dc is None else dc * LT['k'],
                    d_secs_run={r: (v['W']['T']['secs'] or 0) - (v['W']['T']['secs_base'] or 0) for r, v in rep['runs'].items()},
                    pass_=bool(dc is not None and dc * LT['k'] <= LT['max_s']))
    R = rep['runs']
    rep['pass_'] = dict(B2=all(v['B2_pass'] for v in R.values()), G0=all(v['G0_pass'] for v in R.values()), G3=all(v['G3_pass'] for v in R.values()),
                        E1=all(v['E1_pass'] for v in R.values()), H=all(v['H_pass'] for v in R.values()), W=all(v['W']['pass_'] for v in R.values()),
                        m5=all(v.get('pass_') for v in rep['m5'].values()), S5=rep['S5']['fired'], T=rep['T']['pass_'])
    json.dump(rep, open(os.path.join(EV, 'identity.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    summ = dict(note='identity.json (分子 id の例を含むので git 外) の要約。線は scripts/p137/lb_identity.py の LINES133 と p128_identity の LINES',
                pass_=rep['pass_'], T=rep['T'], S5=rep['S5']['fired'],
                runs={k: dict(arm=X_OF(k), B2=v['B2_pass'], G0=v['G0_pass'], G3=v['G3_pass'], E1=v['E1_pass'], H=v['H_pass'], W=v['W']['pass_'],
                              W_changed=v['W']['changed'], W_changed_top1=v['W']['changed_top1'], W_col_ne=v['W']['col_ne'], n_used=v['n_used'],
                              n_fire=v['n_fire'], n_err=v['n_err'], T=v['W']['T']) for k, v in R.items()})
    json.dump(summ, open(os.path.join(EV, 'identity_summary.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p137 id] pass', json.dumps(rep['pass_']), 'T', json.dumps(rep['T']), flush=True)
    sys.exit(0 if all(rep['pass_'].values()) else 1)


if __name__ == '__main__':
    main()
