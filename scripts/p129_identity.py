"""PROP-129 段 3 の smoke の identity (.venv、CPU)。線は submission-p129-rule の smoke_lines (I1〜I6・S5・T、smoke の前に凍結) をこのファイルで数にする。
NB の出力 (data/processed/p129/smoke/<run>/kroot/kaggle/working) を手元で独立に作り直して照合する (scripts/p128_identity.py の B2・G0・G3・m5 の型)。

  I1 : NB の p129/ctab.parquet の入力 (A_a・in__ 5 列) から c129.relx を計算し直した主 10 列 (float32) が ctab の rx__ と全行一致 (NaN の位置も)
  I2 : ctab の 160 列に upload の木の 8 本 (sha を dataset.json と照合) を掛け直した raw が NB の raw_<seed> と 8 ULP 以内、agg の s も 8 ULP 以内、
       その点から c127 の ranked_table → guard (θ=0・θ_on) → cut → 戻し (上限・e1 の失敗・C に居ない・fill_short) の off/on が p129/lists.json と全分子一致
  I3 : G0 = guard(θ=0) → cut = c125.order(ctab, s)、G3 = 変わった分子 = 発火した分子・1 位 = e1 の 1 位・集合と本数が同じ (手元と NB の健全性の両方)
  I4 : submission.csv = destereo(on) (.venv_fwd = NB の rdkit、--sub)
  I5 : 同じ run の p128/lists.json の off/on が p128_identity.b2_run (δ の 8 本・θ 1.954) の作り直しと全分子一致 (P129 のセルが δ+守りを壊さない)
  I6 : 手元の再生 (p129/pred の deltaLR 8 本の P[lane] + p129/feat の表 → agg → guard θ_on → cut) と NB の on の正解の RR の差・動いた分子・1 位の一致 (記述、止めない)
  S5 : fault の error に 'casmi26-p129-c のファイルが MANIFEST と違う'。T : 各 run の secs_c129 ≤ 60 s
出力: experiments/evidence/p129-smoke/identity.json (m5 は sub.json)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p129_identity.py [--runs ...]
"""
import argparse, hashlib, json, os, pickle, subprocess, sys
sys.dont_write_bytecode = True   # c129 は upload する木から import する = __pycache__ を作らない (smoke の検査が 0 を要る)

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
SM = os.environ.get('P129_ID_SM') or os.path.join(PR, 'p129/smoke')     # p129-web-check: Web の kroot を run 名 web で読む
EV = os.path.join(ROOT, 'experiments/evidence/p129-smoke')
OUT = os.environ.get('P129_ID_OUT') or EV                                  # identity.json・sub.json の書き先 (dataset.json は EV のまま)
RULE = os.path.join(ROOT, 'experiments/evidence/submission-p129-rule/rule.json')
RUNS = ['visible', 'jnp_c1', 'e180_400', 'rest_0', 'rest_1', 'rest_2', 'mb32']
LANES = RUNS[1:]
THETA_ON = 1.8128227180148817
ULP_MULT = 8.0
T_MAX = 60.0


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def wk(run):
    return os.path.join(SM, run, 'kroot/kaggle/working')


def boosters():
    import lightgbm as lgb
    ds = json.load(open(os.path.join(EV, 'dataset.json')))
    tree = ds['tree']
    FJ = json.load(open(os.path.join(tree, 'features.json')))
    man = json.load(open(os.path.join(tree, 'MANIFEST.json')))
    assert sha256(os.path.join(tree, 'MANIFEST.json')) == ds['manifest_sha'], 'Dataset の木の MANIFEST が dataset.json と違う'
    B = []
    for sd in FJ['seeds']:
        f = os.path.join(tree, 'models', f'deltaLR_s{sd}.txt')
        assert sha256(f) == man['files'][f'models/deltaLR_s{sd}.txt'], (sd, '重みの sha が MANIFEST と違う')
        B.append(lgb.Booster(model_file=f))
    assert len(B) == 8 and len(FJ['feats']) == 160
    return B, FJ, tree


def b2(run, B, FJ, c129):
    import numpy as np
    import pandas as pd
    import c127
    from c125 import feat as CF
    from c129 import agg
    from p128_identity import ulp_line
    W = wk(run)
    T = pd.read_parquet(os.path.join(W, 'p129/ctab.parquet'))
    assert len(T) > 0 and T.columns.is_unique
    m = T.molecule_id.astype(str).values
    # ---- I1
    IN = pd.DataFrame({'_m129': m, 'A_a': T.A_a.values, **{c: T['in__' + c].values for c in ('e1__fz', 'e1__fr_int', 'e1__fragnet__fn_score', 'gl', 'ice')}})
    RX = c129.relx(IN, grp='_m129', parts=('main',))
    i1 = {}
    for c in c129.R_MAIN:
        a = RX[c].astype('float32').values; b = T[c].values.astype('float32')
        i1[c] = int(((np.isnan(a) != np.isnan(b)) | (~np.isnan(a) & (a != b))).sum())
    # ---- I2
    X = T[FJ['feats']]
    rw = np.vstack([b.predict(X, raw_score=True) for b in B])
    s, r = agg.agg_scores('lambdarank', m, rw)
    pred = dict(s=ulp_line(T.s.values, s, ULP_MULT), seeds={sd: ulp_line(T[f'raw_{sd}'].values, rw[i], ULP_MULT) for i, sd in enumerate(FJ['seeds'])})
    pred['pass'] = bool(pred['s']['n_over'] == 0 and all(v['n_over'] == 0 for v in pred['seeds'].values()))
    hdA = 'hd__A_a_rank' if 'hd__A_a_rank' in T.columns else 'A_a_rank'
    D = pd.DataFrame(dict(m=m, s=s, r=r, a=T[hdA].values, k=T.mkey.fillna('#' + T.key.astype(str)).values,
                          e1top=(T.e1_rank == 1).values, smiles=T.smiles.values, _row=np.arange(len(T))))
    R = c127.ranked_table(D)
    Gon, info = c127.guard(R, THETA_ON); Goff, _ = c127.guard(R, 0.0)
    lst = lambda G: {str(k): list(g.smiles.values) for k, g in c127.cut(G).groupby('m', sort=False)}  # noqa: E731
    Lon, Loff = lst(Gon), lst(Goff)
    T2 = T.copy(); T2['molecule_id'] = m
    if hdA != 'A_a_rank':
        T2['A_a_rank'] = T[hdA].values
    Lord = {str(k): v for k, v in CF.order(T2, s).items()}
    fsa = pd.read_csv(os.path.join(W, 'p125/submission_alpha_d.csv'))
    alp = {str(k): [x for x in str(v).split(';') if x] for k, v in zip(fsa.molecule_id, fsa.smiles.fillna(''))}
    FB = {str(x) for v in json.load(open(os.path.join(W, 'p125/capped.json'))).values() for x in v}
    L125 = json.load(open(os.path.join(W, 'p125/lists.json')))['bp_allow']
    ERR = json.load(open(os.path.join(W, 'p128/e1_err.json')))
    MN = json.load(open(os.path.join(W, 'p125/mk_nb.json')))
    full = {}
    for nm, L in (('off', Loff), ('on', Lon)):
        out = {}
        for k in alp:
            if k in FB:
                out[k] = list(alp[k])
            elif k in ERR:
                out[k] = list(L125[k])
            elif not L.get(k):
                out[k] = list(alp[k])
            else:
                out[k] = CF.fill_short(L[k], alp[k], MN.get)[0]
        full[nm] = out
    used = {k for k in alp if k not in FB and k not in ERR and Lon.get(k)}
    info.index = info.index.astype(str)
    chg = {k for k in alp if full['on'][k] != full['off'][k]}
    fire = set(info.index[info.fire.values]) & used
    tops = {str(k): v for k, v in Gon[Gon.pos == 1].set_index('m').smiles.items()}
    NBL = json.load(open(os.path.join(W, 'p129/lists.json')))
    h = json.load(open(os.path.join(W, 'p129_health.json')))
    res = dict(rows=int(len(T)), I1=dict(mismatch=i1, pass_=sum(i1.values()) == 0), pred=pred, n_used=len(used), n_fire=len(fire),
               n_err=len(ERR), n_capped=len(FB & set(alp)))
    for nm in ('off', 'on'):
        a, b = NBL[nm], full[nm]
        res[f'list_{nm}'] = dict(n_mol=len(a), mols_eq=set(a) == set(b), mismatch=sum(1 for k in set(a) | set(b) if a.get(k) != b.get(k)),
                                 ex=[k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)][:5])
    res['I2_pass'] = bool(pred['pass'] and all(res[f'list_{nm}']['mismatch'] == 0 and res[f'list_{nm}']['mols_eq'] for nm in ('off', 'on')))
    res['g0'] = dict(guard0_eq_order=Loff == Lord, n_diff=sum(1 for k in set(Lord) | set(Loff) if Lord.get(k) != Loff.get(k)), nb=h['g0'])
    res['g3'] = dict(changed_eq_fired=chg == fire, top_is_e=all(full['on'][k][0] == tops[k] for k in fire),
                     set_eq=sorted(zip(Gon.m.astype(str), Gon.k)) == sorted(zip(R.m.astype(str), R.k)) and len(Gon) == len(R), nb=h['g3'])
    res['I3_pass'] = bool(res['g0']['guard0_eq_order'] and h['g0']['order_eq'] and all(v for k, v in res['g3'].items() if k != 'nb') and all(h['g3'].values()))
    res['health'] = {k: h.get(k) for k in ('arm', 'sub', 'used', 'why', 'fire', 'rx', 'vs_p128_on', 'secs_c129', 'bad')}
    rj = json.load(open(os.path.join(SM, run, 'run.json')))
    res['run'] = dict(ok=rj.get('ok'), error=(rj.get('error') or '')[:300], secs=rj.get('secs'), soft_fail=[x.get('i') for x in rj.get('soft_fail', [])])
    res['T'] = dict(secs_c129=h.get('secs_c129'), pass_=bool(h.get('secs_c129') is not None and h['secs_c129'] <= T_MAX))
    return res, NBL, MN


def i5(run):
    """同じ run の p128/lists.json を p128_identity.b2_run (δ の 8 本・θ 1.954、PROP-128 の identity の作り直し) で"""
    import p128_identity as P8
    P8.SM = SM                       # wk(run) と run.json を p129 の smoke に向ける (EV = p128-smoke の dataset.json は δ の木のまま)
    B8, FJ8, _ = P8.boosters()
    r = P8.b2_run(run, B8, FJ8)
    return dict(list_off=r['list_off'], list_on=r['list_on'], pred_pass=r['pred']['pass'], B2_pass=r['B2_pass'], G0_pass=r['G0_pass'], G3_pass=r['G3_pass'],
                pass_=bool(r['B2_pass'] and r['list_on']['mismatch'] == 0 and r['list_off']['mismatch'] == 0))


def i6(lane, NBL, MN, c129):
    """手元の再生 (記述): p129/pred の deltaLR の P[lane] × p129/feat の表 → まとめた C → guard θ_on → cut。正解は feat の y の行の mkey"""
    import numpy as np
    import pandas as pd
    import c127
    from c129 import agg
    F = pd.read_parquet(os.path.join(PR, 'p129/feat', f'{lane}.parquet'), columns=['molecule_id', 'key', 'mkey', 'smiles', 'y', 'A_a_rank', 'e1_rank'])
    F['molecule_id'] = F.molecule_id.astype(str)
    seeds = json.load(open(os.path.join(json.load(open(os.path.join(EV, 'dataset.json')))['tree'], 'features.json')))['seeds']
    P = np.array([pickle.load(open(os.path.join(PR, 'p129/pred', f'deltaLR_s{sd}.pkl'), 'rb'))['P'][lane] for sd in seeds])
    assert P.shape[1] == len(F)
    s, r = agg.agg_scores('lambdarank', F.molecule_id.values, P)
    D = pd.DataFrame(dict(m=F.molecule_id.values, s=s, r=r, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key.astype(str)).values,
                          e1top=(F.e1_rank == 1).values, y=F.y.values.astype(bool), smiles=F.smiles.values, _row=np.arange(len(F))))
    Rt = c127.ranked_table(D, drop_nosmiles=True)
    G, _ = c127.guard(Rt, THETA_ON)
    G = c127.cut(G)
    tk = F[F.y.astype(bool)].groupby('molecule_id').mkey.first().to_dict()
    loc = {k: list(g.smiles.values) for k, g in G.groupby('m', sort=False)}
    rows = []
    for k, L in loc.items():
        if k not in NBL['on'] or k not in tk:
            continue
        t = tk[k]

        def rr(lst, mk):
            for i, x in enumerate(lst[:25]):
                if mk(x) == t:
                    return 1.0 / (i + 1)
            return 0.0
        smk = dict(zip(F.smiles, F.mkey))
        a = rr(NBL['on'][k], MN.get); b = rr(L, smk.get)
        rows.append((k, a, b, MN.get(NBL['on'][k][0]) == smk.get(L[0])))
    X = pd.DataFrame(rows, columns=['m', 'nb', 'loc', 'top1_same'])
    assert len(X) > 0, (lane, '照合できる分子 0')
    d = X.nb - X['loc']
    return dict(n=int(len(X)), n_no_truth_in_A=int(sum(1 for k in loc if k not in tk)), mean_rr_nb=float(X.nb.mean()), mean_rr_loc=float(X['loc'].mean()),
                d_mean=float(d.mean()), moved_frac=float((d.abs() > 1e-12).mean()), top1_same_frac=float(X.top1_same.mean()))


def sub_check(runs):
    import re
    import pandas as pd
    from rdkit import Chem
    st = re.compile(r'[@/\\]')

    def destereo(s):
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None if st.search(s) else s
        Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(m)
    out = {}
    for run in runs:
        W = wk(run)
        if not os.path.exists(os.path.join(W, 'submission.csv')):
            out[run] = dict(missing=True, pass_=False); continue
        L = json.load(open(os.path.join(W, 'p129/lists.json')))['on']; h = json.load(open(os.path.join(W, 'p129_health.json')))
        fs = pd.read_csv(os.path.join(W, 'submission.csv'))
        bad = []
        for mid, s in zip(fs.molecule_id, fs.smiles.fillna('')):
            seen, lst = set(), []
            for x in L[str(mid)]:
                y = destereo(x)
                if y is None or y in seen:
                    continue
                seen.add(y); lst.append(y)
            if ';'.join(lst[:25]) != s:
                bad.append(str(mid))
        out[run] = dict(health_sub=h.get('sub'), n_mol=int(len(fs)), mols_eq=sorted(map(str, fs.molecule_id)) == sorted(L), mismatch=len(bad), ex=bad[:5],
                        rdkit=Chem.rdBase.rdkitVersion)
        out[run]['pass_'] = bool(out[run]['mismatch'] == 0 and out[run]['mols_eq'] and h.get('sub') == 'on')
    json.dump(out, open(os.path.join(OUT, 'sub.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p129 id sub]', json.dumps({r: v.get('pass_') for r, v in out.items()}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='*', default=RUNS)
    ap.add_argument('--sub', action='store_true')
    a = ap.parse_args()
    if a.sub:
        return sub_check(a.runs)
    rule = json.load(open(RULE))
    assert abs(float(rule['arm']['guard']['theta']) - THETA_ON) < 1e-15
    sys.path.insert(0, json.load(open(os.path.join(EV, 'dataset.json')))['tree'])
    import c129
    import lightgbm as lgb
    B, FJ, tree = boosters()
    assert os.path.realpath(c129.__file__).startswith(os.path.realpath(tree)), ('c129 は upload の木から', c129.__file__)
    rep = dict(lines=rule['smoke_lines'], theta_on=THETA_ON, ulp_mult=ULP_MULT, t_max=T_MAX, lightgbm=lgb.__version__, c129=c129.VERSION, runs={})
    for run in a.runs:
        r, NBL, MN = b2(run, B, FJ, c129)
        r['I5'] = i5(run)
        if run in LANES:
            r['I6'] = i6(run, NBL, MN, c129)
        rep['runs'][run] = r
        print('[p129 id]', run, json.dumps(dict(I1=r['I1']['pass_'], I2=r['I2_pass'], I3=r['I3_pass'], I5=r['I5']['pass_'], T=r['T']['pass_'],
                                               I6={k: r['I6'][k] for k in ('n', 'd_mean', 'moved_frac', 'top1_same_frac')} if 'I6' in r else None)), flush=True)
    subprocess.run([os.path.join(ROOT, '.venv_fwd/bin/python'), os.path.abspath(__file__), '--sub', '--runs', *a.runs], check=True)
    rep['I4'] = json.load(open(os.path.join(OUT, 'sub.json')))
    try:
        fe = json.load(open(os.path.join(SM, 'fault', 'run.json'))).get('error') or ''
    except Exception as ex:   # noqa: BLE001
        fe = f'run.json が読めない {ex!r}'
    rep['S5'] = dict(error=fe[:300], fired='casmi26-p129-c のファイルが MANIFEST と違う' in fe)
    R = rep['runs']
    rep['pass_'] = dict(I1=all(v['I1']['pass_'] for v in R.values()), I2=all(v['I2_pass'] for v in R.values()), I3=all(v['I3_pass'] for v in R.values()),
                        I4=all(v.get('pass_') for v in rep['I4'].values()), I5=all(v['I5']['pass_'] for v in R.values()), S5=rep['S5']['fired'],
                        T=all(v['T']['pass_'] for v in R.values()), runs=sorted(R) == sorted(RUNS))
    json.dump(rep, open(os.path.join(OUT, 'identity.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    _pc = [d for d, _, _ in os.walk(tree) if os.path.basename(d) == '__pycache__']
    assert not _pc, ('upload する木に __pycache__', _pc)
    print('[p129 id] pass', json.dumps(rep['pass_']), flush=True)


if __name__ == '__main__':
    main()
