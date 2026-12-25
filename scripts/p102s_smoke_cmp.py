"""PROP-102 段 4 (submission-p102-s4-rule) の smoke の照合 (scripts/p102p_smoke_cmp.py の写し: 照合先を own3d_nodv、list の一致と jnp_c1 の d は記述、出力 p102-s4/smoke.json)。
元の docstring: PROP-102 LB probe の smoke の照合 (scripts/p102p_smoke_chain.sh の後、.venv、rdkit 2026.3.3)。

(1) visible: run が通り、健全性の行 ([p102p] E1_OK・LOADED_OK・[p096] HEALTH_OK・[casmi] HEALTH_OK ほか) が log にある。LOADED の一覧 (sha の先頭)
(2) fault: cell 15 で ranker_v4b を読ませた写しが LOADED の検査で止まった
(3) e180_400・mb116: cell 17 の BASE (提出物の engine 1) = PROP-100 の own_d の list (data/processed/p100/lists/own_d/<panel>.json) を分子ごとに
    (smis・keys の 60 本の並び、1 位)。全一致を期待 (PROP-100 の I1 は両 panel で全一致)
(4) jnp_c1: BASE と own_d の list (PROP-100 の注: jnp_c1 は engine 1 の実行ごとに 60 本の並びが 35/250 ずれた、1 位は全一致) と、
    最終の submission.csv を `p102-s0` の own_d_q (data/processed/p102/c1/own_d_q) と MRR@25 (metric key) で比べる
(5) 時間: jnp_c1 の全体と cell 17 の秒を p102-s0 own_d_q (cell 17 は inject) と本線 none (data/processed/p096/c1/none) と並べ、hidden 400 分子に換算
出力: experiments/evidence/p102-probe-smoke/smoke.json
v2 (10-24): ranker own_d_fix。SM = $P102P_SM (既定 psmoke_v2)、list の照合先 p102/lists/own_d_fix、jnp_c1 の比較先 p102/c1/own_d_q_fix (p102-s0fix)、
  出力 smoke_v2.json。合格の線 (§10 に v1 で固定したもの、照合先だけ fix の版に) を gate に書く。fault は bad がちょうど注入した 1 件
"""
import json, os, pickle, re, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
SM = os.environ.get('P102S_SM') or os.path.join(MAIN, 'processed/p102/psmoke_s4')
EV = os.path.join(ROOT, os.environ.get('P102S_EV') or 'experiments/evidence/p102-s4')   # [s4r] 戻した版の smoke は p102-s4r
LISTS = os.path.join(MAIN, 'processed/p102/lists/own3d_nodv')
S0DIR = os.path.join(MAIN, 'processed/p102/c1/own3d_nodv_q')
H17 = '# all molecules -> base lists'
OKS = ['[p102p] E1_OK', '[p102p] LOADED_OK', '[p096] HEALTH_OK', '[casmi] HEALTH_OK', '[p084] PCL_OK', '[p097] HEALTH_OK', '[p071] HEALTH_OK']


def rj(name):
    p = os.path.join(SM, name, 'run.json')
    return json.load(open(p)) if os.path.exists(p) else None


def log(name):
    p = os.path.join(SM, name, 'run.log')
    return open(p, errors='replace').read() if os.path.exists(p) else ''


def cap_base(name):
    R = rj(name)
    if not R:
        return None
    c = [c for c in R['cells'] if c.get('capture')]
    if not c:
        return None
    # capture の pkl は本線 NB の名前 (Ahmed の casmi.engine、numba 要) を含む → .venv_fwd の子プロセスで BASE だけ json に (10-24 追記)
    import subprocess
    v4 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
    code = ("import sys, pickle, json; sys.path[:0] = [sys.argv[2], sys.argv[2] + '/fe_v4']; "
            "B = pickle.load(open(sys.argv[1], 'rb'))['names']['BASE']; "
            "json.dump({str(m): [list(v[0]), list(v[1]), float(v[2]), [float(x) for x in v[3]], list(v[4])] for m, v in B.items()}, sys.stdout)")
    out = subprocess.run([os.path.join(ROOT, '.venv_fwd/bin/python'), '-c', code, c[0]['capture'], v4],
                         capture_output=True, text=True, check=True).stdout
    return {m: tuple(v) for m, v in json.loads(out).items()}


def cmp_lists(B, panel):
    L = json.load(open(os.path.join(LISTS, f'{panel}.json')))
    mids = sorted(set(map(str, B)) | set(L))
    Bs = {str(m): v for m, v in B.items()}
    miss = [m for m in mids if m not in Bs or m not in L]
    d60 = [m for m in mids if m in Bs and m in L and (list(Bs[m][0]) != L[m]['smis'] or list(Bs[m][1]) != L[m]['keys'])]
    d1 = [m for m in mids if m in Bs and m in L and list(Bs[m][1][:1]) != L[m]['keys'][:1]]
    d25 = [m for m in mids if m in Bs and m in L and list(Bs[m][1][:25]) != L[m]['keys'][:25]]
    sdiff = max((float(np.max(np.abs(np.asarray(Bs[m][3]) - np.asarray(L[m]['scs'])))) for m in mids
                 if m in Bs and m in L and len(Bs[m][3]) == len(L[m]['scs']) and len(L[m]['scs'])), default=None)
    return dict(n=len(mids), missing=len(miss), diff60=len(d60), diff25=len(d25), diff_top1=len(d1), ex=d60[:5],
                score_maxdiff=None if sdiff is None else round(sdiff, 6))


def secs(R, head):
    return next((c['secs'] for c in R['cells'] if c['head'].startswith(head[:60])), None) if R else None


def main():
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    out = {}
    R = rj('visible'); lg = log('visible')
    out['visible'] = dict(ok=bool(R and R['ok']), secs=R and R['secs'], error=R and (R.get('error') or '')[:300],
                          health={k: (k in lg) for k in OKS},
                          loaded=sorted(set(re.findall(r'\[p102p\] LOADED (\w+) (\S+) (\w+)', lg))))
    R = rj('fault'); e = (R or {}).get('error') or ''
    fl = os.path.join(SM, 'fault/kroot/kaggle/working/p102p_loaded.json')
    bad = json.load(open(fl))['bad'] if os.path.exists(fl) else None
    out['fault'] = dict(run_ok=bool(R and R['ok']), bad=bad, error=e[:300],
                        fired=bool(R) and R['ok'] is False and bad is not None and len(bad) == 1
                        and bad[0].startswith('main が Ahmed の重みを読んだ') and bad[0].endswith('ranker_v4b.pkl'))
    for p in ('e180_400', 'mb116'):
        B = cap_base(p); R = rj(p); lg = log(p)
        out[p] = dict(ok=bool(R and R['ok']), e1_ok='[p102p] E1_OK' in lg, secs=R and R['secs'], secs_cell17=secs(R, H17),
                      lists=cmp_lists(B, p) if B is not None else None)
    # jnp_c1
    R = rj('jnp_c1'); lg = log('jnp_c1')
    j = dict(ok=bool(R and R['ok']), secs=R and R['secs'], soft_fail=R and R.get('soft_fail'), error=R and (R.get('error') or '')[:300],
             health={k: (k in lg) for k in OKS})
    T = pd.read_parquet(os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp/truth.parquet'))
    tk = {str(m): metric_key(s) for m, s in zip(T.molecule_id, T.smiles)}
    kc = {}

    def keys(s):
        o = []
        for x in str(s).split(';'):
            if x not in kc:
                kc[x] = metric_key(x)
            if kc[x] and kc[x] not in o:
                o.append(kc[x])
        return o[:25]

    def sub(d):
        p = os.path.join(d, 'kroot/kaggle/working/submission.csv')
        if not os.path.exists(p):
            return None
        s = pd.read_csv(p)
        return {str(m): keys(x) for m, x in zip(s.molecule_id, s.smiles)}
    rr = lambda L, m: next((1.0 / (i + 1) for i, k in enumerate(L) if k == tk[m]), 0.0)
    S1, S0 = sub(os.path.join(SM, 'jnp_c1')), sub(S0DIR)
    if S1 and S0:
        mids = sorted(S0)
        d = np.array([rr(S1.get(m, []), m) - rr(S0[m], m) for m in mids])
        b = d[np.random.default_rng(100).integers(0, len(d), (20000, len(d)))].mean(1)
        j.update(n=len(mids), mrr_probe=round(float(np.mean([rr(S1.get(m, []), m) for m in mids])), 5),
                 mrr_s0_own_d_q_fix=round(float(np.mean([rr(S0[m], m) for m in mids])), 5), d=round(float(d.mean()), 5),
                 ci=[round(float(np.quantile(b, .025)), 5), round(float(np.quantile(b, .975)), 5)],
                 touched=int(sum(S1.get(m) != S0[m] for m in mids)), up=int((d > 1e-12).sum()), down=int((d < -1e-12).sum()))
    # BASE (jnp_c1 は capture しないので submission の前の BASE は見られない → E1 の json と時間だけ)
    e1p = os.path.join(SM, 'jnp_c1/kroot/kaggle/working/p102p_e1.json')
    j['e1'] = json.load(open(e1p)) if os.path.exists(e1p) else None
    R0, RN = rj_abs(S0DIR), rj_abs(os.path.join(MAIN, 'processed/p096/c1/none'))
    j['time'] = dict(probe_total=R and R['secs'], probe_cell17=secs(R, H17), s0_total=R0 and R0['secs'], s0_cell17_inject=secs(R0, H17),
                     none_total=RN and RN['secs'], none_cell17=secs(RN, H17))
    t = j['time']
    if t['probe_cell17'] and t['none_cell17']:
        t['cell17_delta_per_mol'] = round((t['probe_cell17'] - t['none_cell17']) / 250, 2)
        t['hidden_delta_400_min'] = round((t['probe_cell17'] - t['none_cell17']) / 250 * 400 / 60, 1)
    out['jnp_c1'] = j
    # 合格の線 (v1 で §10 に固定、照合先だけ fix の版に)
    v = out['visible']; g = {}
    g['visible'] = bool(v['ok'] and all(v['health'].values()))
    g['fault'] = bool(out['fault']['fired'])
    for p in ('e180_400', 'mb116'):
        g[p] = bool(out[p]['ok'] and out[p]['e1_ok'] and out[p]['lists'] and out[p]['lists']['missing'] == 0)   # [s4] 提出版は Q・D・表が測る版と違うので list の一致は記述
    g['jnp_c1'] = bool(j['ok'] and j.get('d') is not None and all(j['health'][k] for k in OKS if k != '[casmi] HEALTH_OK'))   # [s4] d (対 own3d_nodv_q) は記述、線は I6 の Pc (p102_s4_score)
    g['time'] = bool(t.get('hidden_delta_400_min') is not None and t['hidden_delta_400_min'] <= 60)
    out['gate'] = dict(g, passed=all(g.values()),
                       note='jnp_c1 の [casmi] HEALTH_OK は p102-s0fix own_d_q_fix と同じ soft fail (ICE の採点済み分子が足りない) を許す')
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'smoke.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, ensure_ascii=False, default=str)[:4000])


def rj_abs(d):
    p = os.path.join(d, 'run.json')
    return json.load(open(p)) if os.path.exists(p) else None


if __name__ == '__main__':
    main()
