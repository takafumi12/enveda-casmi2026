"""PROP-112 段 0・1 (p112-rule の H1・H3 と記述)。.venv (rdkit 2026.3.3、CPU)。
--stage wrap : 9c0840a8 (ppm を揃えた ranker、features・boosters・note だけ) の boosters を fad5cbb0 (PROP-111 段 4 の新) の dict に包み直して
               9c′ を作る (features の一致を assert、params・rounds 500・rows・removed は fad5cbb0 のまま = 同じ学習設定、note は落とし p111 に揃えの印)。
               9c′ と 9c0840a8 の点が A の capture の行列で一致 (差 0) を確かめる。私的な写しの own (data/processed/p112/own_9c、ranker 以外 hardlink、
               MANIFEST 作り直し) と、v4 NB (3974382a) の cell 9 の定数 2 つだけ置換した NB を作る → evidence p112-rule/wrap.json
--stage harm : 害の層 (MB32・E180 400・rest1172・jnp_c1 提出版) を base (PROP-111 runs/base、jnp_c1 は PROP-104 T0) と 9c (runs/9c) の
               submission.csv から採点 (p085_score.Ranker = casmi.metric の key で重複除去、MRR@25) → H1・H3。記述: 9c − fad5cbb0 (PROP-111 runs/new) の paired
               → evidence p112-s1-harm/harm.json、分子ごとの表は data/processed/p112/harm_per_molecule.parquet (git 外)
--stage e1h  : 記述 (R3): 害の層の engine 1 の capture (ranker の入力の行列、data/processed/p112/e1/dprime/<lane>) に aa48ddfb・fad5cbb0・9c′ を当てて e1 (RR@60) を paired で。
               測る版の jnp_c1 の e1 も → evidence p112-s1-harm/e1h.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p112_harm.py --stage wrap|harm|e1h
"""
import argparse, difflib, json, os, pickle, shutil, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p111_score as SC  # noqa: E402
import p111_judge as J  # noqa: E402

MAIN = SC.MAIN
P112 = os.path.join(MAIN, 'processed/p112')
SRC9C = os.path.join(SC.P111, 'judge/ppm_aligned_ranker.pkl'); SRC9C_SHA = '9c0840a8'
FAD = os.path.join(J.OWN1, J.RKN); FAD_SHA = 'fad5cbb0'
OWN9 = os.path.join(P112, 'own_9c')
NB9 = os.path.join(P112, 'nb/casmi26-p103s_p112_9c.ipynb')
RUNS9 = os.path.join(P112, 'runs/9c')
CAP = os.path.join(P112, 'e1/dprime')
EVR = os.path.join(ROOT, 'experiments/evidence/p112-rule'); EVH = os.path.join(ROOT, 'experiments/evidence/p112-s1-harm')
OLD = "P102P_OWN_SHA, P102P_MAN_SHA = 'aa48ddfbbe3407db6ff680d788860337195e8544994efeb2152afbce1c4b71b7', 'fc2e7975d75b70feafdb90f8d775ae2a51cef930cb519242388af73e64fea393'"
LAYERS = dict(MB32=['mb32'], E180_400=['e180_400'], rest1172=['rest_0', 'rest_1', 'rest_2'], jnp_c1=['jnp_c1'])
EXP_N = dict(MB32=32, E180_400=400, rest1172=1172, jnp_c1=250)
REST_MIN = -0.005


def _ev(d, name, obj):
    os.makedirs(d, exist_ok=True)
    json.dump(obj, open(os.path.join(d, name), 'w'), indent=1, ensure_ascii=False, default=float)


def stage_wrap():
    assert J.fsha(SRC9C).startswith(SRC9C_SHA) and J.fsha(FAD).startswith(FAD_SHA)
    s9 = pickle.load(open(SRC9C, 'rb')); fd = pickle.load(open(FAD, 'rb'))
    assert set(s9) == {'features', 'boosters', 'note'}, sorted(s9)
    assert list(s9['features']) == list(fd['features']) and len(s9['boosters']) == len(fd['boosters']) == 4
    w = dict(fd, boosters=list(s9['boosters']),
             p111=dict(fd['p111'], config='w0.15_k1_c1no + B 行の mass_ppm を今の行の分布へ分位点で写す (p111-ppm (i-b))',
                       ppm_aligned=True, src=f'processed/p111/judge/ppm_aligned_ranker.pkl ({J.fsha(SRC9C)[:8]})',
                       code='scripts/p112_train9c.py (学習だけの経路、PROP-112 段 0 で booster の一致を確認)'))
    assert 'note' not in w and int(w['rounds']) == 500 and len(w['features']) == 141
    # 私的な写しの own
    if os.path.isdir(OWN9):
        shutil.rmtree(OWN9)
    man = json.load(open(os.path.join(J.OWN0, 'MANIFEST.json')))
    for rel in list(man['sha256']) + ['dataset-metadata.json']:
        if rel == J.RKN:
            continue
        dst = os.path.join(OWN9, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.link(os.path.realpath(os.path.join(J.OWN0, rel)), dst)
    p9 = os.path.join(OWN9, J.RKN)
    pickle.dump(w, open(p9, 'wb'), protocol=4)
    sha_rk = J.fsha(p9)
    man['sha256'][J.RKN] = sha_rk
    man['source'][J.RKN] = 'processed/p112/own_9c/' + J.RKN + ' (PROP-112 段 0、9c′ = 9c0840a8 の boosters を fad5cbb0 の dict に包み直し、私的な写し)'
    man['prop'] = man.get('prop', '') + ' | PROP-112 段 1 の私的な写し: ranker だけ 9c′ に差し替え'
    json.dump(man, open(os.path.join(OWN9, 'MANIFEST.json'), 'w'), indent=1)
    sha_man = J.fsha(os.path.join(OWN9, 'MANIFEST.json'))
    for rel, s in man['sha256'].items():
        assert J.fsha(os.path.join(OWN9, rel)) == s, rel
    # NB: v4 (3974382a) の cell 9 の定数 2 つだけ
    assert J.fsha(J.NB0).startswith(J.NB0_SHA)
    nb = json.load(open(J.NB0)); hit = 0
    newl = f"P102P_OWN_SHA, P102P_MAN_SHA = '{sha_rk}', '{sha_man}'"
    for cc in nb['cells']:
        src = ''.join(cc['source']) if isinstance(cc['source'], list) else cc['source']
        if OLD in src:
            hit += src.count(OLD); cc['source'] = src.replace(OLD, newl).splitlines(True)
    assert hit == 1, hit
    os.makedirs(os.path.dirname(NB9), exist_ok=True)
    json.dump(nb, open(NB9, 'w'), indent=1, ensure_ascii=False)
    a = [''.join(c['source']) for c in json.load(open(J.NB0))['cells']]
    b = [''.join(c['source']) for c in json.load(open(NB9))['cells']]
    assert len(a) == len(b) and sum(x != z for x, z in zip(a, b)) == 1
    diff = [l for i, (x, z) in enumerate(zip(a, b)) if x != z for l in difflib.unified_diff(x.splitlines(), z.splitlines(), f'v4 cell{i}', f'9c cell{i}', lineterm='', n=0)]
    os.makedirs(EVR, exist_ok=True)
    open(os.path.join(EVR, 'nb_diff_9c.txt'), 'w').write('\n'.join(diff) + '\n')
    # 点の一致: 9c′ と 9c0840a8 (A の capture の全分子)、fad5cbb0 とは違うこと
    d = SC.feats111('mm2a')
    r9, rw, rf = SC.ranker(SRC9C), SC.ranker(p9), SC.ranker(FAD)
    mx, mv = 0.0, []
    for r in d['mol'].values():
        a9, aw = SC.predict(r['M'], d['cols'], r9), SC.predict(r['M'], d['cols'], rw)
        mx = max(mx, float(np.max(np.abs(a9 - aw))))
        mv.append(float(np.mean(np.abs(aw - SC.predict(r['M'], d['cols'], rf)) > 1e-9)))
    assert mx == 0.0, mx
    assert np.mean(mv) > 0.5, np.mean(mv)
    res = dict(sha_9c=sha_rk, sha_manifest=sha_man, src_9c0840a8=J.fsha(SRC9C), fad5cbb0=J.fsha(FAD), keys=sorted(w), rounds=int(w['rounds']),
               params=w['params'], A_n_mol=len(d['mol']), A_max_abs_diff_9c_vs_9cprime=mx, frac_cand_moved_vs_fad=round(float(np.mean(mv)), 3),
               own=OWN9, nb=NB9, nb_sha=J.fsha(NB9), nb_diff='experiments/evidence/p112-rule/nb_diff_9c.txt')
    _ev(EVR, 'wrap.json', res)
    print('[p112 wrap]', json.dumps(res, ensure_ascii=False, default=str), flush=True)


def run_dir(arm, lane):
    if arm == '9c':
        return os.path.join(RUNS9, lane)
    return J.run_dir(arm, lane)   # base (jnp_c1 は PROP-104 T0)・new (fad5cbb0)


def stage_harm():
    import p085_score as S85
    T = J.truth_all()
    wr = json.load(open(os.path.join(EVR, 'wrap.json')))
    sha9 = wr['sha_9c']
    subs, meta, h3 = {}, {}, {}
    for lay, lanes in LAYERS.items():
        for arm in ('base', 'new', '9c'):
            for ln in lanes:
                w = run_dir(arm, ln); ok, info = J.usable(w)
                meta[f'{arm}/{ln}'] = info
                if ok:
                    subs.setdefault((lay, arm), {}).update(J.read_sub(w))
                if arm == '9c':
                    lg = os.path.join(P112, f'logs/s1_9c_{ln}.log')
                    txt = open(lg, errors='replace').read() if os.path.exists(lg) else ''
                    h3[ln] = dict(usable=bool(ok), sha9c_in_log=txt.count(sha9[:16]) > 0 or txt.count(sha9) > 0,
                                  own=(info.get('own', {}) if isinstance(info, dict) else None))
    keep32 = set(J.mb32_ids())
    allL = [(m, S85.toks(s)) for d in subs.values() for m, s in d.items() if m in T]
    R = S85.Ranker(allL, T)
    rr = lambda m, s: S85.rr(R.rank(m, S85.toks(s))[0])
    res = dict(runs=meta, layers={}, vs_fad={}, sha_9c=sha9)
    rows = []
    for lay in LAYERS:
        b, n, f = subs.get((lay, 'base')), subs.get((lay, '9c')), subs.get((lay, 'new'))
        if not b or not n:
            res['layers'][lay] = dict(missing=True); continue
        ids = sorted(set(b) & set(n))
        if lay == 'MB32':
            ids = [m for m in ids if m in keep32]
        assert len(ids) == EXP_N[lay], (lay, len(ids), len(b), len(n))
        rb = np.array([rr(m, b[m]) for m in ids]); rn = np.array([rr(m, n[m]) for m in ids]); d = rn - rb
        top25 = sum(S85.toks(b[m])[:25] != S85.toks(n[m])[:25] for m in ids)
        res['layers'][lay] = dict(base=round(float(rb.mean()), 4), new9c=round(float(rn.mean()), 4), touched_top25=int(top25), **J._dsum(d, None))
        rf = np.array([rr(m, f[m]) if f and m in f else np.nan for m in ids])
        if f and np.isfinite(rf).all():
            res['vs_fad'][lay] = dict(fad=round(float(rf.mean()), 4), d_fad_vs_base=round(float((rf - rb).mean()), 4), **J._dsum(rn - rf, None))
        rows += [dict(layer=lay, molecule_id=m, rr_base=x, rr_9c=y, rr_fad=z) for m, x, y, z in zip(ids, rb, rn, rf)]
    Ls = res['layers']
    have = {k: not Ls[k].get('missing') for k in Ls}
    fired = [k for k in LAYERS if have[k] and Ls[k]['n_moved'] >= 10 and Ls[k]['ci_mol'][1] < 0]
    H1 = dict(fired=fired, rest_mean=Ls['rest1172'].get('mean'), complete=all(have.values()))
    H1['pass'] = bool(H1['complete'] and not fired and H1['rest_mean'] >= REST_MIN)
    H3 = dict(lanes=h3, nonzero_moved=sum(Ls[k].get('n_moved', 0) for k in Ls if have[k]))
    H3['pass'] = bool(all(v['usable'] and v['sha9c_in_log'] for v in h3.values()) and len(h3) == 6 and H3['nonzero_moved'] > 0)
    # 記述: MB32 と E (L4 型、R1 で判定から外した)
    E = J.WE['MB32'] * Ls['MB32'].get('mean', np.nan) + J.WE['rest1172'] * Ls['rest1172'].get('mean', np.nan)
    se = float(np.sqrt(sum((J.WE[k2] * Ls[k1]['sd'] / np.sqrt(Ls[k1]['n'])) ** 2 for k1, k2 in (('MB32', 'MB32'), ('rest1172', 'rest1172'))))) if all(have.values()) else None
    res.update(H1=H1, H3=H3, E_desc=dict(E_c1_zero=round(float(E), 5), SE_E_registered=J.LINES['SE_E'], SE_E_measured_wo_c1=round(se, 5) if se else None))
    pd.DataFrame(rows).to_parquet(os.path.join(P112, 'harm_per_molecule.parquet'), index=False)
    _ev(EVH, 'harm.json', res)
    print('[p112 harm]', json.dumps(dict(layers={k: {kk: v.get(kk) for kk in ('n', 'base', 'new9c', 'mean', 'ci_mol', 'n_moved')} for k, v in Ls.items()},
                                         vs_fad={k: {kk: v.get(kk) for kk in ('mean', 'ci_mol', 'n_moved')} for k, v in res['vs_fad'].items()},
                                         H1=H1, H3=dict(pass_=H3['pass'], nonzero=H3['nonzero_moved'])), ensure_ascii=False), flush=True)


def stage_e1h():
    import p085_score as S85  # noqa: F401
    mk = SC.mk_factory(); pop = SC.pop_v1()
    rks = dict(aa48=SC.ranker(), fad=SC.ranker(FAD), c9=SC.ranker(os.path.join(OWN9, J.RKN)))
    T = J.truth_all()
    res = dict(note='記述 (R3)。engine 1 の capture (60 本、知名度 μ 0.15 の後) の RR@60。ranker の入力の行列は ranker に依らない')
    for lay, lanes in dict(MB32=['mb32'], E180_400=['e180_400'], rest1172=['rest_0', 'rest_1', 'rest_2']).items():
        L = {k: {} for k in rks}
        for ln in lanes:
            p = os.path.join(CAP, ln, 'kroot/kaggle/working/p111_feats.pkl')
            if not os.path.exists(p):
                res[lay] = dict(missing=ln); break
            d = pickle.load(open(p, 'rb'))
            assert d['n_rank_calls'] == len(d['mol']) > 0
            for m, r in d['mol'].items():
                for k, rk in rks.items():
                    idx, _, _ = SC.order_list(SC.predict(r['M'], d['cols'], rk), r, pop)
                    L[k][m] = dict(smis=[r['smiles'][i] for i in idx])
        if lay in res:
            continue
        ids = sorted(L['aa48'])
        if lay == 'MB32':
            ids = [m for m in ids if m in set(J.mb32_ids())]
        tr = pd.DataFrame(dict(molecule_id=ids, key=[T[m][0] for m in ids], smiles=[T[m][1] for m in ids]))
        df = SC.score_lists({k: {m: v[m] for m in ids} for k, v in L.items()}, tr, mk)
        res[lay] = dict(n=len(df), **{k: round(float(df[f'rr60_{k}'].mean()), 4) for k in rks},
                        d_9c_vs_aa48=J._dsum(df.rr60_c9 - df.rr60_aa48, None), d_fad_vs_aa48=J._dsum(df.rr60_fad - df.rr60_aa48, None),
                        d_9c_vs_fad=J._dsum(df.rr60_c9 - df.rr60_fad, None))
    res['jnp_c1_measured_9c'] = J.jnp_measured(rks['c9'], pop, mk)
    _ev(EVH, 'e1h.json', res)
    print('[p112 e1h]', json.dumps(res, ensure_ascii=False, default=float)[:3000], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True)
    a = ap.parse_args()
    dict(wrap=stage_wrap, harm=stage_harm, e1h=stage_e1h)[a.stage]()
