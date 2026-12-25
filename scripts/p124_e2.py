"""PROP-124 (C) v5_J−′: engine 2 の GBM 2 本を J-np の metric key の 5 割りの交差で学び直し、v5_J− の e2 (list と合意の表) を差し替える。

段 (rules: experiments/evidence/p124-rule/rules.json の C_v5jprime):
  k     (.venv、CPU): O5 (p103/o5/rows/seed0/rank_train.npz) と O6 (p103/o6/rows/seed0/sim_rank_rows_nofp.npz) の行ごとの group の正解の
                      metric key を builder の label 段と同じ規則で復元 (行数・Y を npz と全行で照合)。J-np の 250 key を crc32 % 5 で割り、
                      fold ごとに抜く行・group の数を集合ごとに、J-c1x・MM2-A の key が O5・O6 の group の正解に居る数 (K) を数える
                      → data/processed/p124/e2/rowkeys.npz・experiments/evidence/p124-c/k.json
  dump  (.venv_fwd、GPU): lane ごとに v5 の run の engine 2 の runner (kw/eng/eng_runner.py) を写して X を残す hook を足し、同じ引数・同じ注入
                      (kw/p086_inj.json) で走らせる → data/processed/p124/e2/dump/<lane>/{eng_lists.json, p086_agree.json, e2_dump.pkl}
                      床 = run の kw の eng_lists.json・p086_agree.json との差 (dump_check.json)
  fit   (.venv_fwd、CPU): 腕 base (全行) / f0〜f4 (fold の group を抜く) の ours (W_A (0.35, 0.55) × SEEDS (0, 1)、RANK.GBM) と
                      pv (priors (0.30, 0.60) × seeds 0〜3、CFG.GBM) を学ぶ → data/processed/p124/e2/models/<arm>.pkl
  apply (.venv_fwd、CPU): dump の X に腕の model を当てて blend (0.88) → lists_from (80 → 40、canon_key) で eng_lists・合意の表を作る。
                      腕 base は dump の s と一致・list と合意の表が dump と全分子一致 (identity)。J-c1np は分子ごとに自分の fold の腕 (xf)
                      → data/processed/p124/e2/arms/<arm>/<lane>/{eng_lists.json, p086_agree.json}・experiments/evidence/p124-c/apply.json
usage:
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p124_e2.py --stage k
  CUDA_VISIBLE_DEVICES=<g> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p124_e2.py --stage dump --lane j_c1np
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p124_e2.py --stage fit --arm f0
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p124_e2.py --stage apply
"""
from __future__ import annotations

import argparse, json, os, pickle, shutil, subprocess, sys, time, zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATA = os.path.realpath(os.path.join(ROOT, 'data')); PR = os.path.join(DATA, 'processed')
OUT = os.path.join(PR, 'p124/e2')
EV = os.path.join(ROOT, 'experiments/evidence/p124-c')
O5 = os.path.join(PR, 'p103/o5/rows/seed0'); O6 = os.path.join(PR, 'p103/o6/rows/seed0')
LANES = {'j_c1np': os.path.join(PR, 'p123/v5j/runs/j_c1np'), 'j_c1x': os.path.join(PR, 'p123/v5j/runs/j_c1x'),
         'mm2a_0': os.path.join(PR, 'p111/judge/runs/base/mm2a_0'), 'mm2a_1': os.path.join(PR, 'p111/judge/runs/base/mm2a_1'),
         'mm2a_2': os.path.join(PR, 'p111/judge/runs/base/mm2a_2')}
ARMS = ['base', 'f0', 'f1', 'f2', 'f3', 'f4']
W_PV = 0.88
for _p in ('p123/', 'p122/', 'p111/', 'p103/'):   # 読むだけ
    assert not OUT.startswith(os.path.join(PR, _p))


def log(*a):
    print(f'[p124 e2 {time.strftime("%H:%M:%S")}]', *a, flush=True)


def kw(ln):
    return os.path.join(LANES[ln], 'kroot/kaggle/working')


def comp(ln):
    return json.load(open(os.path.join(LANES[ln], 'run.json')))['comp']


def truth_keys(ln):
    import pandas as pd
    return [str(k) for k in pd.read_parquet(os.path.join(comp(ln), 'truth.parquet')).key]


def fold_of(key):
    return zlib.crc32(str(key).encode()) % 5


# ------------------------------------------------------------------ k
def _mk(s):
    from casmi.metric import metric_key
    try:
        return metric_key(s)
    except Exception:
        return None


def _rowkeys(src, sets, per_mol_groups):
    """builder の label 段の写し: 行ごとの group の正解 key・集合名。per_mol_groups = O5 は 1 (M=0・1 で同じ G)、O6 は 2"""
    from multiprocessing import Pool
    keys, setn, Ys = [], [], []
    for sname, n_want in sets:
        d = pickle.load(open(os.path.join(src, f'feat_{sname}.pkl'), 'rb'))
        F = d['feats']
        allsmi = sorted({s for v in F.values() for s in v['smiles']})
        with Pool(int(os.environ.get('CASMI_MAX_WORKERS', '8'))) as p:
            mk = dict(zip(allsmi, p.map(_mk, allsmi, chunksize=256)))
        n_ok = 0
        for mid in d['order']:
            if n_ok == n_want:
                break
            v = F.get(mid)
            if v is None:
                continue
            truth = mid.split('|', 1)[1]
            kk = [mk[s] for s in v['smiles']]
            hit = [i for i, k in enumerate(kk) if k == truth]
            if not hit:
                continue
            keep = np.array([i not in hit[1:] for i in range(len(kk))])
            y = np.zeros(len(kk)); y[hit[0]] = 1; y = y[keep]
            for _ in (0, 1):
                keys += [truth] * len(y); setn += [sname] * len(y); Ys.append(y)
            n_ok += 1
        log('rowkeys', os.path.basename(src), sname, n_ok)
    return np.asarray(keys, dtype=object), np.asarray(setn, dtype=object), np.concatenate(Ys)


def stage_k():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    sys.path.insert(0, HERE)
    import p103_s1_o5rows as R5
    import p103_s1_o6rows as R6
    z5 = np.load(os.path.join(O5, 'rank_train.npz')); z6 = np.load(os.path.join(O6, 'sim_rank_rows_nofp.npz'), allow_pickle=True)
    k5, s5, y5 = _rowkeys(O5, list(R5.SETS), 1)
    k6, s6, y6 = _rowkeys(O6, [(s, n) for s, _, n in R6.SETS], 2)
    assert len(k5) == len(z5['Y']) and np.array_equal(y5, z5['Y'].astype(float)), ('O5 の復元', len(k5), len(z5['Y']))
    assert len(k6) == len(z6['Y']) and np.array_equal(y6, z6['Y'].astype(float)), ('O6 の復元', len(k6), len(z6['Y']))
    # group の中で key が一定 (復元の照合)
    for G, K in ((z5['G'], k5), (z6['G'], k6)):
        first = {}
        for g, k in zip(G.tolist(), K.tolist()):
            assert first.setdefault(g, k) == k, ('group の key が一定でない', g)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, 'rowkeys.npz'), k5=k5.astype(str), s5=s5.astype(str), k6=k6.astype(str), s6=s6.astype(str))
    jnp = truth_keys('j_c1np'); assert len(set(jnp)) == 250, len(set(jnp))
    fold = {k: fold_of(k) for k in jnp}
    rep = dict(fold_sizes=[sum(v == f for v in fold.values()) for f in range(5)], folds={})
    for f in range(5):
        fk = {k for k, v in fold.items() if v == f}
        r = {}
        for nm, K, S, G in (('O5', k5, s5, z5['G']), ('O6', k6, s6, z6['G'])):
            m = np.isin(K, list(fk))
            r[nm] = {s: dict(rows=int((m & (S == s)).sum()), groups=int(len(np.unique(G[m & (S == s)]))), rows_total=int((S == s).sum()))
                     for s in sorted(set(S.tolist()))}
        rep['folds'][f] = r
    rep['jnp_in_rows'] = {nm: dict(keys=int(len(set(K.tolist()) & set(jnp))), by_set={s: int(len(set(K[S == s].tolist()) & set(jnp))) for s in sorted(set(S.tolist()))})
                          for nm, K, S in (('O5', k5, s5), ('O6', k6, s6))}
    K_ = {}
    for ln in ('j_c1x', 'mm2a_0', 'mm2a_1', 'mm2a_2'):
        tk = set(truth_keys(ln))
        K_[ln] = dict(n=len(tk), in_jnp=int(len(tk & set(jnp))),
                      **{nm: {s: int(len(tk & set(K[S == s].tolist()))) for s in sorted(set(S.tolist()))} for nm, K, S in (('O5', k5, s5), ('O6', k6, s6))})
    rep['K'] = K_
    rep['R8'] = ('e2 の推論は v5 の run の engine 2 の runner を同じ引数で走らせ X を残す (dump、GPU で NB と同じ FP の z。1 lane 20〜40 分)。'
                 'GBM の学び直しと list の作り直しは CPU (fit・apply)。NB 全体の再走は要らない')
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'k.json'), 'w'), indent=1, ensure_ascii=False)
    log('k', json.dumps(dict(fold_sizes=rep['fold_sizes'], jnp_in_rows=rep['jnp_in_rows'], K=K_), ensure_ascii=False))


# ------------------------------------------------------------------ dump
_OLD = """    def _score2(recs, rankers, blocks, use_fp):
        SC['orig'].append(_score0([_slice(r) for r in recs], rankers, blocks, use_fp))
        return _score0(recs, rankers, blocks, use_fp)
"""
_NEW = """    XD = {}

    def _xmat(recs_, blocks, use_fp):
        o = {}
        for r in recs_:
            if not len(r['cand']):
                continue
            rr = r if use_fp else dict(r, zlog=None)
            cfp = E.pool_fps(r['cand'])
            o[r['mid']] = np.hstack([E.BLOCKS[b](rr, cfp) for b in blocks]).astype(np.float32)
        return o

    def _score2(recs, rankers, blocks, use_fp):   # [p124] X を残す (E.score_molecules と同じ式)
        nm = 'pv' if list(blocks) == ['base'] else 'ours'
        assert nm not in XD, ('採点が 2 回', nm)
        ro = [_slice(r) for r in recs]
        so, sm = _score0(ro, rankers, blocks, use_fp), _score0(recs, rankers, blocks, use_fp)
        XD[nm] = dict(blocks=list(blocks), use_fp=bool(use_fp), Xo=_xmat(ro, blocks, use_fp), Xm=_xmat(recs, blocks, use_fp), so=so, sm=sm)
        SC['orig'].append(so)
        return sm
"""
_OLD_END = "    assert agree, '合意の表が空 (注入の配線)'\n"
_NEW_END = _OLD_END + """    _D = {}
    for r in recs:
        mid = r['mid']
        if not len(r['cand']):
            continue
        d = X['inj'].get(str(mid))
        n = d['n_orig'] if d and d['idx'] else len(r['cand'])
        _D[str(mid)] = dict(smiles=[str(s) for s in P['smiles'][r['cand']]], n_orig=int(n),
                            inj=[P['smiles'][i] for i in d['idx']] if d and d['idx'] else [],
                            **{f'{a}_{b}': XD[a][f'{b}'][mid] for a in ('pv', 'ours') for b in ('Xo', 'Xm', 'so', 'sm')})
    pickle.dump(dict(mol=_D, blocks={a: XD[a]['blocks'] for a in XD}, use_fp={a: XD[a]['use_fp'] for a in XD},
                     W_A=list(E.RANK.W_A), SEEDS=list(E.RANK.SEEDS), GBM=dict(E.RANK.GBM), CFG_GBM=dict(E.CFG.GBM), w_pv=0.88),
                open(os.path.join(os.path.dirname(out), 'e2_dump.pkl'), 'wb'), protocol=4)
    print('[p124] dump', len(_D), flush=True)
"""


def stage_dump(ln):
    od = os.path.join(OUT, 'dump', ln); W = kw(ln)
    if os.path.exists(os.path.join(od, 'dump_check.json')):
        log(ln, '済み'); return
    shutil.rmtree(od, ignore_errors=True)
    os.makedirs(os.path.join(od, 'eng'))
    for f in os.listdir(os.path.join(W, 'eng')):
        if f.endswith('.py'):
            shutil.copy(os.path.join(W, 'eng', f), os.path.join(od, 'eng', f))
    rp = os.path.join(od, 'eng', 'eng_runner.py')
    s = open(rp).read()
    for a, b in ((_OLD, _NEW), (_OLD_END, _NEW_END)):
        assert s.count(a) == 1, (ln, 'runner の置き換え箇所', a[:60])
        s = s.replace(a, b)
    compile(s, rp, 'exec')
    open(rp, 'w').write(s)
    C = comp(ln)
    env = dict(os.environ, P085_INJ=os.path.join(W, 'p086_inj.json'), NUMBA_CACHE_DIR=os.path.join(od, 'numba_cache'))
    t0 = time.time()
    with open(os.path.join(od, 'eng_runner.log'), 'w') as fo:
        r = subprocess.run([sys.executable, rp, os.path.join(C, 'test.parquet'), os.path.join(C, 'train.parquet'),
                            os.path.join(C, 'sample_submission.csv'), os.path.join(od, 'eng_lists.json')],
                           stdout=fo, stderr=subprocess.STDOUT, cwd=os.path.join(od, 'eng'), env=env)
    assert r.returncode == 0, (ln, 'runner が落ちた', os.path.join(od, 'eng_runner.log'))
    lg = open(os.path.join(od, 'eng_runner.log')).read()
    assert '[p124] dump' in lg and 'on cuda' in lg, (ln, 'dump の hook が走っていない / GPU でない (NB の run は cuda)')
    res = json.load(open(os.path.join(od, 'eng_lists.json'))); ag = json.load(open(os.path.join(od, 'p086_agree.json')))
    ref = json.load(open(os.path.join(W, 'eng_lists.json'))); agr = json.load(open(os.path.join(W, 'p086_agree.json')))
    chk = dict(lane=ln, secs=round(time.time() - t0), n=len(res), n_ref=len(ref),
               floor_list_mismatch=sum(res.get(m) != ref.get(m) for m in set(res) | set(ref)),
               floor_agree_mismatch=sum(ag.get(m) != agr.get(m) for m in set(ag) | set(agr)),
               floor_top1_changed=sum(res.get(m, {}).get('keys', [])[:1] != ref.get(m, {}).get('keys', [])[:1] for m in set(res) | set(ref)))
    json.dump(chk, open(os.path.join(od, 'dump_check.json'), 'w'), indent=1)
    log('dump', json.dumps(chk))


# ------------------------------------------------------------------ fit / apply
def engine():
    sys.path.insert(0, os.path.join(kw('j_c1np'), 'eng'))
    import casmi_engine as E
    E.RANK.W_A = (0.35, 0.55); E.RANK.SEEDS = (0, 1); E.CFG.N_ANALOG = 200   # runner と同じ
    return E


def stage_fit(arm):
    E = engine()
    fo = os.path.join(OUT, 'models', f'{arm}.pkl')
    if os.path.exists(fo):
        log(arm, '済み'); return
    rk = np.load(os.path.join(OUT, 'rowkeys.npz'))
    z5 = np.load(os.path.join(O5, 'rank_train.npz')); z6 = np.load(os.path.join(O6, 'sim_rank_rows_nofp.npz'), allow_pickle=True)
    if arm == 'base':
        m5 = np.ones(len(z5['Y']), bool); m6 = np.ones(len(z6['Y']), bool)
    else:
        f = int(arm[1:])
        fk = [k for k in truth_keys('j_c1np') if fold_of(k) == f]
        m5 = ~np.isin(rk['k5'], fk); m6 = ~np.isin(rk['k6'], fk)
        assert (~m5).sum() > 0 and (~m6).sum() > 0, (arm, '抜く行が 0 (配線)')
    t0 = time.time()
    X, Y, S = z6['X'][m6], z6['Y'][m6], z6['S'][m6]
    ours = [E._hgb(X, Y, np.where(S == 0, wA, 1.0 - wA), sd, E.RANK.GBM) for wA in E.RANK.W_A for sd in E.RANK.SEEDS]
    X, Y, M = z5['X'][m5], z5['Y'][m5], z5['M'][m5]
    pv = [E._hgb(X, Y, np.where(M == 0, w1, 1.0 - w1), sd, E.CFG.GBM) for w1 in (0.30, 0.60) for sd in (0, 1, 2, 3)]
    os.makedirs(os.path.dirname(fo), exist_ok=True)
    pickle.dump(dict(ours=ours, pv=pv, blocks=[str(b) for b in z6['blocks']], rows5=int(m5.sum()), rows6=int(m6.sum()),
                     drop5=int((~m5).sum()), drop6=int((~m6).sum())), open(fo + '.tmp', 'wb'), protocol=4)
    os.replace(fo + '.tmp', fo)
    log('fit', arm, f'{time.time()-t0:.0f}s', 'O5', int(m5.sum()), 'O6', int(m6.sum()))


def _lists(E, smiles, bl, ck, n=40):
    order = np.argsort(-bl, kind='mergesort')[:80]
    smis, keys, seen = [], [], set()
    for c in order:
        s = smiles[c]
        if s not in ck:
            ck[s] = E.canon_key(s)
        k = ck[s]
        if k is None or k in seen:
            continue
        seen.add(k); smis.append(s); keys.append(k)
        if len(smis) >= n:
            break
    return dict(smiles=smis, keys=keys)


def stage_apply(lanes):
    E = engine()
    models = {a: pickle.load(open(os.path.join(OUT, 'models', f'{a}.pkl'), 'rb')) for a in ARMS}
    rep = dict(arms={a: {k: models[a][k] for k in ('rows5', 'rows6', 'drop5', 'drop6')} for a in ARMS}, lanes={})
    jfold = None
    for ln in lanes:
        D = pickle.load(open(os.path.join(OUT, 'dump', ln, 'e2_dump.pkl'), 'rb'))
        assert D['blocks']['ours'] == models['base']['blocks'] and D['blocks']['pv'] == ['base'], (ln, D['blocks'])
        dl = json.load(open(os.path.join(OUT, 'dump', ln, 'eng_lists.json'))); da = json.load(open(os.path.join(OUT, 'dump', ln, 'p086_agree.json')))
        ck, out, rl = {}, {}, {}
        for a in ARMS:
            res, agree, dev = {}, {}, 0.0
            for mid, d in D['mol'].items():
                s = {}
                for nm in ('pv', 'ours'):
                    for b in ('o', 'm'):
                        s[nm + b] = np.mean([m.predict_proba(d[f'{nm}_X{b}'])[:, 1] for m in models[a][nm]], axis=0)
                        if a == 'base':
                            dev = max(dev, float(np.abs(s[nm + b] - d[f'{nm}_s{b}']).max()))
                blo = E.blend_scores({0: s['pvo']}, {0: s['ourso']}, W_PV)[0]
                res[mid] = _lists(E, d['smiles'][:d['n_orig']], blo, ck)
                if d['inj']:
                    blm = E.blend_scores({0: s['pvm']}, {0: s['oursm']}, W_PV)[0]
                    mix = _lists(E, d['smiles'], blm, ck)
                    si = set(d['inj'])
                    agree[mid] = dict(inj=d['inj'], rank={x: i + 1 for i, x in enumerate(mix['smiles']) if x in si})
            for m in set(dl) - set(res):   # 候補 0 の分子 (runner も list を書かない)
                res[m] = dl[m]
            out[a] = (res, agree)
            op = dict(list_mismatch_vs_dump=sum(res.get(m) != dl.get(m) for m in set(res) | set(dl)),
                      agree_mismatch_vs_dump=sum(agree.get(m) != da.get(m) for m in set(agree) | set(da)),
                      top1_changed_vs_dump=sum(res[m]['keys'][:1] != dl.get(m, {}).get('keys', [])[:1] for m in res))
            if a == 'base':
                op['max_abs_dev_s'] = dev
                assert dev < 1e-6 and op['list_mismatch_vs_dump'] == 0 and op['agree_mismatch_vs_dump'] == 0, (ln, 'identity: 腕 base', op)
            rl[a] = op
            log('apply', ln, a, json.dumps(op))
        if ln == 'j_c1np':   # 分子ごとに自分の fold の腕
            import pandas as pd
            t = pd.read_parquet(os.path.join(comp(ln), 'truth.parquet'))
            jfold = {str(m): fold_of(k) for m, k in zip(t.molecule_id, t.key)}
            res = {m: out[f'f{jfold[m]}'][0][m] for m in out['base'][0]}
            agree = {m: v for m, v in ((m, out[f'f{jfold[m]}'][1].get(m)) for m in set().union(*[out[a][1] for a in ARMS])) if v is not None}
            out['xf'] = (res, agree)
            rl['xf'] = dict(list_mismatch_vs_dump=sum(res.get(m) != dl.get(m) for m in set(res) | set(dl)),
                            top1_changed_vs_dump=sum(res[m]['keys'][:1] != dl.get(m, {}).get('keys', [])[:1] for m in res),
                            agree_mismatch_vs_dump=sum(agree.get(m) != da.get(m) for m in set(agree) | set(da)))
            log('apply', ln, 'xf', json.dumps(rl['xf']))
        for a, (res, agree) in out.items():
            o = os.path.join(OUT, 'arms', a, ln); os.makedirs(o, exist_ok=True)
            json.dump(res, open(os.path.join(o, 'eng_lists.json'), 'w')); json.dump(agree, open(os.path.join(o, 'p086_agree.json'), 'w'))
        rep['lanes'][ln] = dict(arms=rl, dump_check=json.load(open(os.path.join(OUT, 'dump', ln, 'dump_check.json'))))
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'apply.json'), 'w'), indent=1, ensure_ascii=False)
    log('apply DONE')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['k', 'dump', 'fit', 'apply', 'check'], required=True)
    ap.add_argument('--lane', action='append')
    ap.add_argument('--arm')
    a = ap.parse_args()
    if a.stage == 'k':
        stage_k()
    elif a.stage == 'dump':
        for ln in a.lane:
            stage_dump(ln)
    elif a.stage == 'fit':
        stage_fit(a.arm)
    elif a.stage == 'apply':
        stage_apply(a.lane or list(LANES))
    else:   # 置き換え箇所が全 lane の runner にあるか
        for ln in LANES:
            s = open(os.path.join(kw(ln), 'eng', 'eng_runner.py')).read()
            print(ln, s.count(_OLD), s.count(_OLD_END), os.path.exists(os.path.join(kw(ln), 'p086_inj.json')), os.path.exists(comp(ln)))
