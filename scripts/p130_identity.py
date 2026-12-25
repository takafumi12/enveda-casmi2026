"""PROP-130 LB の段の smoke の identity (.venv、CPU)。scripts/p128_identity.py の B2・G0・G3・E1・m5・S5 をそのまま使い (module の大域を p130 に束縛し直す)、
重みだけ δ_J の 8 本 (casmi26-p130-c の木、p130-c0 の sha と照合) にする。線 (LINES・LINES130) は smoke の出力を見る前にこのファイルで固定して commit する。

  B2・G0・G3・E1 : p128_identity.b2_run (NB の ctab の 150 列を手元の text の重みで predict → s̄・r̄ → c127 の ranked_table・guard(θ q50 1.8899…)・cut
                   → α_d・bp_allow・fill_short を独立に書いた作りで list を作り直し、NB の lists.json の off・on と全分子の文字列一致)
  m5   : 最終の submission.csv = list['on'] の stereo 除去 (.venv_fwd = NB の rdkit、--sub)
  S5   : fault の run.json の error に 'casmi26-p130-c のファイルが MANIFEST と違う'
  W    : 「答えの file は δ+守りの NB (p131g、無ければ p128g の smoke) と C の重みの分だけ違う」。同じ lane の基準の run と、
         ctab の重み以外の列 (molecule_id・key・mkey・smiles・e1_rank・A_a_rank・e1_ok と 150 特徴) が行の順まで一致 (NaN は NaN で一致)、
         p125 の出力 (α_d の submission・capped・bp_allow の list)・e1_err が一致。B2 が両方の run で通る (基準の run は自分の smoke で通過済み)
         ので、list の差は重みの差だけになる。list が変わった分子の数は記述
  T    : 重みに依る秒は C128 のセル (secs_c128) と load のセルの booster の読み込みだけ。lane ごとに secs_c128 の差 (p130 − 基準) と run 全体の secs の差を記録。
         線 = e180_400 (400 分子 ≈ hidden test の分子数) の secs_c128 の差 × 5 (Kaggle と手元の比の上側、p131 の k_e1 3.2) ≤ 180 s (= +0.05 h)。
         run 全体の secs の差は GPU の相乗りで揺れるので記述だけ。超えたら司令へ (値で止めない)
  REF  : (記述、手元と本番のずれの入口) 6 lane で NB の ctab の s̄・r̄ と手元の参照 (p130/c0/ref = 手元の表に δ_J を当てた s̄・r̄) を同じ並べ方
         (ranked_table → guard → cut) にかけ、mkey の多重集合が同じ分子で 1 位の k の一致率・25 位までの k の列の一致率。参照の側の作り直しは ref の pos_g と一致を確かめる
         (自分の作りの検査)。ずれの量 (MRR の差と帯の登録し直し) は次の段 (p128_shift.py の型) で
出力: experiments/evidence/p130-smoke/identity.json (分子 id の例を含むので git 外)・identity_summary.json・sub.json
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p130_identity.py [--runs ...]
"""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
import p128_identity as I  # noqa: E402

PR = I.PR
I.SM = os.path.join(PR, 'p130/smoke')
I.EV = EV = os.path.join(ROOT, 'experiments/evidence/p130-smoke')
I.THETA_ON = THETA_ON = 1.8899601718792158
I.RUNS = RUNS = ['visible_g', 'e180_400', 'mb32', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']
I.WEB_RUNS = {}
SM = I.SM
BASE = {r: os.path.join(PR, 'p131/smoke', r) for r in ('visible_g', 'e180_400', 'mb32', 'jnp_c1')}
BASE.update({r: os.path.join(PR, 'p128/smoke', r) for r in ('rest_0', 'rest_1', 'rest_2')})   # p131 の smoke は rest を回していない (p131-i1 で p128 = p131)
REF = os.path.join(PR, 'p130/c0/ref')
REF_LANES = ['e180_400', 'rest_0', 'rest_1', 'rest_2', 'jnp_c1', 'mb32']
LINES130 = dict(
    W=dict(rule='同じ lane の基準 (δ+守り) の run と ctab の重み以外の列が行の順まで一致 (float は完全一致、NaN 同士は一致)・p125 の α_d / capped / bp_allow・e1_err が一致'),
    T=dict(rule='e180_400 の (secs_c128_p130 − secs_c128_基準) × 5 ≤ 180 s (+0.05 h)。run 全体の secs の差は記述', k=5.0, max_s=180.0, lane='e180_400'),
    REF=dict(rule='記述 (線なし): 1 位の k の一致率・25 位までの k の列の一致率。参照の側の作り直しが ref の pos_g と全行一致 (自分の作りの検査) は必須'),
    S5=dict(rule="fault の run.json の error に 'casmi26-p130-c のファイルが MANIFEST と違う'"),
)
ID_COLS = ['molecule_id', 'key', 'mkey', 'smiles', 'e1_rank', 'A_a_rank', 'e1_ok']


def boosters():
    import lightgbm as lgb
    ds = json.load(open(os.path.join(EV, 'dataset.json')))
    FJ = json.load(open(os.path.join(ds['tree'], 'features.json')))
    assert FJ['arm'] == 'delta_J' and FJ['n_trees'] == 370 and FJ['theta'] == THETA_ON
    B = []
    for sd in FJ['seeds']:
        f = os.path.join(ds['tree'], 'models', f'delta_J_s{sd}.txt')
        assert I.sha256(f) == ds['models'][f'delta_J_s{sd}.txt'], (sd, '重みの sha が dataset.json と違う')
        assert I.sha256(f) == I.sha256(os.path.join(PR, 'p130/c0/models', f'delta_J_s{sd}.txt')), (sd, 'Dataset の木と p130-c0 の text が違う')
        b = lgb.Booster(model_file=f)
        assert b.current_iteration() == 370
        B.append(b)
    return B, FJ, lgb.__version__


I.boosters = boosters


def eq_frame(A, B, cols):
    import numpy as np
    out = {}
    for c in cols:
        a, b = A[c].values, B[c].values
        if a.dtype.kind in 'fc' or b.dtype.kind in 'fc':
            a = a.astype(float); b = b.astype(float)
            ne = ~((a == b) | (np.isnan(a) & np.isnan(b)))
        else:
            ne = np.array([not (x == y or (x is None and y is None) or (isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y)))
                           for x, y in zip(a, b)])
        if ne.any():
            out[c] = int(ne.sum())
    return out


def w_run(run, FJ):
    import pandas as pd
    W = I.wk(run); Wb = os.path.join(BASE[run], 'kroot/kaggle/working')
    T = pd.read_parquet(os.path.join(W, 'p128/ctab.parquet')); Tb = pd.read_parquet(os.path.join(Wb, 'p128/ctab.parquet'))
    cols = ID_COLS + [c for c in FJ['feats'] if c not in ID_COLS]
    r = dict(base=BASE[run], rows=int(len(T)), rows_base=int(len(Tb)))
    r['col_ne'] = eq_frame(T, Tb, cols) if len(T) == len(Tb) else {'(行数)': abs(len(T) - len(Tb))}
    same = {}
    for f in ('p125/submission_alpha_d.csv', 'p125/capped.json', 'p128/e1_err.json'):
        same[f] = open(os.path.join(W, f), 'rb').read() == open(os.path.join(Wb, f), 'rb').read()
    L, Lb = json.load(open(os.path.join(W, 'p125/lists.json'))), json.load(open(os.path.join(Wb, 'p125/lists.json')))
    same['p125/lists.json[bp_allow]'] = L['bp_allow'] == Lb['bp_allow']
    r['same'] = same
    N, Nb = json.load(open(os.path.join(W, 'p128/lists.json'))), json.load(open(os.path.join(Wb, 'p128/lists.json')))
    r['n_mol'] = len(N['on']); r['mols_eq'] = set(N['on']) == set(Nb['on'])
    r['changed'] = {nm: sum(1 for m in N[nm] if N[nm][m] != Nb[nm].get(m)) for nm in ('on', 'off')}
    r['changed_top1'] = {nm: sum(1 for m in N[nm] if N[nm][m][:1] != (Nb[nm].get(m) or [])[:1]) for nm in ('on', 'off')}
    hb = json.load(open(os.path.join(Wb, 'p128_health.json')))
    r['base_B2'] = 'see base smoke identity'   # 基準の run の B2 は p128-smoke・p131-smoke の identity で通過済み
    r['pass_'] = bool(not r['col_ne'] and all(same.values()) and r['mols_eq'])
    rj = json.load(open(os.path.join(SM, run, 'run.json'))); rjb = json.load(open(os.path.join(BASE[run], 'run.json')))
    h = json.load(open(os.path.join(W, 'p128_health.json')))
    r['T'] = dict(secs=rj.get('secs'), secs_base=rjb.get('secs'), secs_c128=h.get('secs_c128'), secs_c128_base=hb.get('secs_c128'),
                  secs_e1=h.get('secs_e1'), secs_e1_base=hb.get('secs_e1'))
    return r


def ref_run(run, FJ):
    import numpy as np
    import pandas as pd
    import c127
    T = pd.read_parquet(os.path.join(I.wk(run), 'p128/ctab.parquet')); Rf = pd.read_parquet(os.path.join(REF, f'{run}.parquet'))

    def lists(X):
        D = pd.DataFrame(dict(m=X.molecule_id.astype(str).values, s=X.s.values, r=X.r.values, a=X.A_a_rank.values,
                              k=X.mkey.fillna('#' + X.key.astype(str)).values, e1top=(X.e1_rank == 1).values, smiles=X.smiles.values, _row=np.arange(len(X))))
        G, _ = c127.guard(c127.ranked_table(D), THETA_ON)
        return G, {m: list(g.k.values) for m, g in c127.cut(G).groupby('m', sort=False)}
    Gr, Lr = lists(Rf)
    # 自分の作りの検査: 参照の側の作り直しの位置 = ref の pos_g
    pg = Gr.set_index(['m', 'k']).pos
    kr = Rf.mkey.fillna('#' + Rf.key.astype(str)).values
    mine = np.array([pg.get((str(m), k), 0) if isinstance(s, str) and s != '' else 0 for m, k, s in zip(Rf.molecule_id, kr, Rf.smiles)])
    self_ok = bool((mine == Rf.pos_g.values).all())
    _, Ln = lists(T)
    for X in (T, Rf):
        X['_mk'] = X.mkey.fillna('#' + X.key.astype(str)); X['_m'] = X.molecule_id.astype(str)
    ms_t = T.groupby('_m')._mk.agg(lambda x: tuple(sorted(x))); ms_r = Rf.groupby('_m')._mk.agg(lambda x: tuple(sorted(x)))
    same = [m for m in ms_t.index if m in ms_r.index and ms_t[m] == ms_r[m]]
    top1 = [Ln.get(m, [None])[:1] == Lr.get(m, [None])[:1] for m in same]
    full = [Ln.get(m) == Lr.get(m) for m in same]
    allm = sorted(set(Ln) & set(Lr))
    return dict(self_check_pos_g=self_ok, mols_nb=int(len(ms_t)), mols_ref=int(len(ms_r)), mols_same=len(same),
                top1_agree_same=float(np.mean(top1)) if same else None, list25_agree_same=float(np.mean(full)) if same else None,
                top1_agree_all=float(np.mean([Ln[m][:1] == Lr[m][:1] for m in allm])) if allm else None, n_all=len(allm))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='*', default=RUNS)
    ap.add_argument('--sub', action='store_true')
    a = ap.parse_args()
    if a.sub:
        return I.sub_check(a.runs)
    B, FJ, lgbv = boosters()
    rep = dict(lines={k: I.LINES[k] for k in ('pred', 'scale', 'lists', 'g3', 'e1', 'sub')}, lines130=LINES130, lightgbm=lgbv, runs={})
    for run in a.runs:
        r = I.b2_run(run, B, FJ)
        r['W'] = w_run(run, FJ)
        if run in REF_LANES:
            r['REF'] = ref_run(run, FJ)
        rep['runs'][run] = r
        print('[p130 id]', run, json.dumps({k: r[k] for k in ('B2_pass', 'G0_pass', 'G3_pass', 'E1_pass')}), 'W', r['W']['pass_'], r['W']['changed'],
              'REF', json.dumps({k: v for k, v in (r.get('REF') or {}).items() if k in ('self_check_pos_g', 'top1_agree_same', 'list25_agree_same', 'mols_same')}),
              flush=True)
    subprocess.run([os.path.join(ROOT, '.venv_fwd/bin/python'), os.path.abspath(__file__), '--sub', '--runs', *a.runs], check=True)
    rep['m5'] = json.load(open(os.path.join(EV, 'sub.json')))
    try:
        fe = json.load(open(os.path.join(SM, 'fault', 'run.json'))).get('error') or ''
    except Exception as ex:   # noqa: BLE001
        fe = f'run.json が読めない {ex!r}'
    rep['S5'] = dict(error=fe[:300], fired='casmi26-p130-c のファイルが MANIFEST と違う' in fe)
    LT = LINES130['T']
    tl = rep['runs'].get(LT['lane'], {}).get('W', {}).get('T', {})
    dc = (tl.get('secs_c128') - tl.get('secs_c128_base')) if tl.get('secs_c128') is not None and tl.get('secs_c128_base') is not None else None
    rep['T'] = dict(lane=LT['lane'], d_secs_c128=dc, d_secs_c128_x_k=None if dc is None else dc * LT['k'],
                    d_secs_run={r: (v['W']['T']['secs'] or 0) - (v['W']['T']['secs_base'] or 0) for r, v in rep['runs'].items()},
                    pass_=bool(dc is not None and dc * LT['k'] <= LT['max_s']))
    R = rep['runs']
    rep['pass_'] = dict(B2=all(v['B2_pass'] for v in R.values()), G0=all(v['G0_pass'] for v in R.values()), G3=all(v['G3_pass'] for v in R.values()),
                        E1=all(v['E1_pass'] for v in R.values()), W=all(v['W']['pass_'] for v in R.values()),
                        REF_self=all(v['REF']['self_check_pos_g'] for v in R.values() if 'REF' in v),
                        m5=all(v.get('pass_') for v in rep['m5'].values()), S5=rep['S5']['fired'], T=rep['T']['pass_'])
    json.dump(rep, open(os.path.join(EV, 'identity.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    summ = dict(note='identity.json (分子 id の例を含むので git 外) の要約。線は p130_identity.py の LINES130 と p128_identity の LINES', pass_=rep['pass_'], T=rep['T'],
                S5=rep['S5']['fired'],
                runs={k: dict(B2=v['B2_pass'], G0=v['G0_pass'], G3=v['G3_pass'], E1=v['E1_pass'], W=v['W']['pass_'], W_changed=v['W']['changed'],
                              W_changed_top1=v['W']['changed_top1'], W_col_ne=v['W']['col_ne'], n_used=v['n_used'], n_fire=v['n_fire'], n_err=v['n_err'],
                              T=v['W']['T'], REF={kk: vv for kk, vv in (v.get('REF') or {}).items()}) for k, v in R.items()})
    json.dump(summ, open(os.path.join(EV, 'identity_summary.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p130 id] pass', json.dumps(rep['pass_']), 'T', json.dumps(rep['T']), flush=True)
    sys.exit(0 if all(rep['pass_'].values()) else 1)


if __name__ == '__main__':
    main()
