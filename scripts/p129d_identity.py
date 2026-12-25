"""PROP-129 段 4 の LB (D+守り) の smoke の identity (.venv、CPU)。線は experiments/evidence/submission-p129d-rule/rule.json の smoke_lines
(smoke の前に凍結)。scripts/p129_identity.py の b2・sub_check をそのまま使い、木・θ・手元の再生だけ D に替える:

  I1 : NB の p129/ctab.parquet の入力から c129.relx を計算し直した主 10 列が ctab と全行一致 (NaN の位置も)
  I2 : ctab の 160 列に upload の木 (casmi26-p129d-c) の 8 本を掛け直した raw・agg の s が NB と 8 ULP 以内、guard (θ=0・θ_on 0.85066) → cut → 戻しの
       off/on が p129/lists.json と全分子一致
  I3 : G0・G3 (手元と NB の健全性の両方)
  I4 : submission.csv = destereo(on) (.venv_fwd = NB の rdkit)
  I6 : 手元の再生 (p129/s2/pred の deltaLR_J 8 本 × p129/feat → agg → guard θ_on → cut) と NB の on の正解の RR の差 (記述、止めない)
  S5 : fault の error に 'casmi26-p129d-c のファイルが MANIFEST と違う'。T : 各 run の secs_c129 ≤ 60 s
  (p129 の I5 = 「P129 のセルが δ+守りの list を壊さない」は、上流と p128/* の答えの file を 130 の smoke と比べる W (smoke_answer_match) に替えた)
出力: experiments/evidence/p129d-smoke/identity.json・sub.json
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p129d_identity.py [--runs ...]
"""
import argparse, json, os, pickle, subprocess, sys
sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
SM = os.environ.get('P129D_ID_SM') or os.path.join(PR, 'p129/smoke_d')        # p129d-web-check: Web の kroot を run 名 web で読む
EV = os.path.join(ROOT, 'experiments/evidence/p129d-smoke')                     # dataset.json (upload の木) はここのまま
OUT = os.environ.get('P129D_ID_OUT') or EV                                       # identity.json・sub.json の書き先
os.environ['P129_ID_SM'] = SM
os.environ['P129_ID_OUT'] = OUT
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
import p129_identity as P  # noqa: E402

RULE = os.path.join(ROOT, 'experiments/evidence/submission-p129d-rule/rule.json')
THETA_ON = 0.8506554176272814
P.THETA_ON = THETA_ON
RUNS, LANES = P.RUNS, P.LANES
FAULT_MSG = 'casmi26-p129d-c のファイルが MANIFEST と違う'


def boosters():
    import lightgbm as lgb
    ds = json.load(open(os.path.join(EV, 'dataset.json')))
    tree = ds['tree']
    FJ = json.load(open(os.path.join(tree, 'features.json')))
    man = json.load(open(os.path.join(tree, 'MANIFEST.json')))
    assert P.sha256(os.path.join(tree, 'MANIFEST.json')) == ds['manifest_sha'], 'Dataset の木の MANIFEST が dataset.json と違う'
    assert FJ['arm'] == 'deltaLR_J' and FJ['theta'] == THETA_ON and FJ['n_trees'] == 201
    B = []
    for sd in FJ['seeds']:
        f = os.path.join(tree, 'models', f'deltaLR_J_s{sd}.txt')
        assert P.sha256(f) == man['files'][f'models/deltaLR_J_s{sd}.txt'], (sd, '重みの sha が MANIFEST と違う')
        B.append(lgb.Booster(model_file=f))
    assert len(B) == 8 and len(FJ['feats']) == 160
    return B, FJ, tree


def i6(lane, NBL, MN):
    """手元の再生 (記述): p129/s2/pred の deltaLR_J の P[lane] × p129/feat の表 → まとめた C → guard θ_on → cut"""
    import numpy as np
    import pandas as pd
    import c127
    from c129 import agg
    F = pd.read_parquet(os.path.join(PR, 'p129/feat', f'{lane}.parquet'), columns=['molecule_id', 'key', 'mkey', 'smiles', 'y', 'A_a_rank', 'e1_rank'])
    F['molecule_id'] = F.molecule_id.astype(str)
    seeds = json.load(open(os.path.join(json.load(open(os.path.join(EV, 'dataset.json')))['tree'], 'features.json')))['seeds']
    Pm = np.array([pickle.load(open(os.path.join(PR, 'p129/s2/pred', f'deltaLR_J_s{sd}.pkl'), 'rb'))['P'][lane] for sd in seeds])
    assert Pm.shape[1] == len(F)
    s, r = agg.agg_scores('lambdarank', F.molecule_id.values, Pm)
    D = pd.DataFrame(dict(m=F.molecule_id.values, s=s, r=r, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key.astype(str)).values,
                          e1top=(F.e1_rank == 1).values, y=F.y.values.astype(bool), smiles=F.smiles.values, _row=np.arange(len(F))))
    G, _ = c127.guard(c127.ranked_table(D, drop_nosmiles=True), THETA_ON)
    G = c127.cut(G)
    tk = F[F.y.astype(bool)].groupby('molecule_id').mkey.first().to_dict()
    smk = dict(zip(F.smiles, F.mkey))
    rows = []
    for k, g in G.groupby('m', sort=False):
        L = list(g.smiles.values)
        if k not in NBL['on'] or k not in tk:
            continue
        t = tk[k]

        def rr(lst, mk):
            for i, x in enumerate(lst[:25]):
                if mk(x) == t:
                    return 1.0 / (i + 1)
            return 0.0
        rows.append((k, rr(NBL['on'][k], MN.get), rr(L, smk.get), MN.get(NBL['on'][k][0]) == smk.get(L[0])))
    X = pd.DataFrame(rows, columns=['m', 'nb', 'loc', 'top1_same'])
    assert len(X) > 0, (lane, '照合できる分子 0')
    d = X.nb - X['loc']
    return dict(n=int(len(X)), mean_rr_nb=float(X.nb.mean()), mean_rr_loc=float(X['loc'].mean()), d_mean=float(d.mean()),
                moved_frac=float((d.abs() > 1e-12).mean()), top1_same_frac=float(X.top1_same.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='*', default=RUNS)
    a = ap.parse_args()
    rule = json.load(open(RULE))
    assert float(rule['arm']['guard']['theta']) == THETA_ON
    tree = json.load(open(os.path.join(EV, 'dataset.json')))['tree']
    sys.path.insert(0, tree)
    import c129
    import lightgbm as lgb
    B, FJ, tree = boosters()
    assert os.path.realpath(c129.__file__).startswith(os.path.realpath(tree)), ('c129 は upload の木から', c129.__file__)
    rep = dict(lines=rule['smoke_lines'], theta_on=THETA_ON, ulp_mult=P.ULP_MULT, t_max=P.T_MAX, lightgbm=lgb.__version__, c129=c129.VERSION, runs={})
    for run in a.runs:
        r, NBL, MN = P.b2(run, B, FJ, c129)
        h = json.load(open(os.path.join(P.wk(run), 'p129_health.json')))
        r['health_d'] = dict(prop=h.get('prop'), d_arm=h.get('d_arm'), theta_on=h.get('theta_on'), man_sha=h.get('man_sha'))
        r['d_arm_ok'] = bool(h.get('d_arm') == 'deltaLR_J' and h.get('theta_on') == THETA_ON)
        h8 = json.load(open(os.path.join(P.wk(run), 'p128_health.json')))
        r['base_c'] = dict(prop=h8.get('prop'), arm=h8.get('arm'), n_trees=h8.get('n_trees'), theta_on=h8.get('theta_on'))
        r['base_c_ok'] = bool(h8.get('arm') == 'delta_J' and h8.get('n_trees') == 370 and h8.get('theta_on') == 1.8899601718792158)
        if run in LANES:
            r['I6'] = i6(run, NBL, MN)
        rep['runs'][run] = r
        print('[p129d id]', run, json.dumps(dict(I1=r['I1']['pass_'], I2=r['I2_pass'], I3=r['I3_pass'], T=r['T']['pass_'], arm=r['d_arm_ok'], base=r['base_c_ok'],
                                                fire=r['health'].get('fire'),
                                                I6={k: r['I6'][k] for k in ('n', 'd_mean', 'moved_frac', 'top1_same_frac')} if 'I6' in r else None)), flush=True)
    subprocess.run([os.path.join(ROOT, '.venv_fwd/bin/python'), os.path.join(HERE, 'p129_identity.py'), '--sub', '--runs', *a.runs], check=True,
                   env=dict(os.environ, P129_ID_SM=SM, P129_ID_OUT=OUT))
    rep['I4'] = json.load(open(os.path.join(OUT, 'sub.json')))
    try:
        fe = json.load(open(os.path.join(SM, 'fault', 'run.json'))).get('error') or ''
    except Exception as ex:   # noqa: BLE001
        fe = f'run.json が読めない {ex!r}'
    rep['S5'] = dict(error=fe[:300], fired=FAULT_MSG in fe)
    R = rep['runs']
    rep['pass_'] = dict(I1=all(v['I1']['pass_'] for v in R.values()), I2=all(v['I2_pass'] for v in R.values()), I3=all(v['I3_pass'] for v in R.values()),
                        I4=all(v.get('pass_') for v in rep['I4'].values()), S5=rep['S5']['fired'], T=all(v['T']['pass_'] for v in R.values()),
                        arm=all(v['d_arm_ok'] and v['base_c_ok'] for v in R.values()), runs=sorted(R) == sorted(RUNS))
    json.dump(rep, open(os.path.join(OUT, 'identity.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    _pc = [d for d, _, _ in os.walk(tree) if os.path.basename(d) == '__pycache__']
    assert not _pc, ('upload する木に __pycache__', _pc)
    print('[p129d id] pass', json.dumps(rep['pass_']), flush=True)
    return 0 if all(rep['pass_'].values()) else 1


if __name__ == '__main__':
    sys.exit(main())
