"""PROP-136 段 3 S3-1 (後半): R_m の engine 1 自身の窓 (scripts/p136/hinj_m.py) に ranker の点を当て、上位 60 を δ の表の行に付ける
(scripts/p134/e1_up1.py --stage wlanes|wh の R_m 版、.venv、CPU)。

  --stage ident : 器の identity control (司令の判断 11-11 (2))。hinj_m --ident s の窓 (R_s の α_d の一式・隠しなし) に R_s の ranker を当て、
                  smoke_a の e180_400 の base_keys.pkl (NB の cell 17 の engine 1 の list) と 1 位・list 全体を比べる
  --stage wlanes: ev1・mm2a_0〜2・mb32・e180_400・e180_rest1172 = ranker_m (4 本の平均) → p136/e1_up1_m/<lane>_w.parquet
  --stage wh    : h・h_c1 = 塊の OOF ranker_m_f{k} (割り k = crc32(cid) % 5、p117_score.h_queries の兄弟の塊。ranker_oof_m.py と同じ)
  --stage ctl   : p136-repro (2) の a_ctl = (bank A_m・booster seed {0,1}) と (bank B_m・booster seed {2,3}) の 1 位の一致。
                  ranker_m の 4 本は train_v4_ranker の fit_one が seed s で 1 本ずつ独立に学んだもの (shuffle_seed 0 は共通) なので、
                  4 本の半分は seed {0,1}・{2,3} で学び分けた ranker と同じ (規則の文どおり)
並べ = p100_score.order_list (key で重複除去・上位 60・z + 0.15·知名度、pid < 0 は知名度なし) = NB の cell 17 と同じ。
出力の形は p134/e1_up1/<lane>_w.parquet と同じ (molecule_id・key・e1_raw・e1_rank・e1_gap、δ の表 p134/feat/<lane> の行の順)。
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p136/e1_up1_m.py --stage ident|wlanes|wh|ctl
"""
import argparse, glob, json, os, pickle, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
P136 = os.path.join(PR, 'p136')
HF = os.path.join(P136, 'hfeat_m')
OUT = os.path.join(P136, 'e1_up1_m')
EV = os.path.join(ROOT, 'experiments/evidence/p136-s3')
RK_M = os.path.join(P136, 'ranker/ranker_m.pkl')
RK_S = os.path.join(P136, 'ranker/ranker_s.pkl')
OOF = os.path.join(P136, 'ranker/oof_m/ranker_m_f{}.pkl')
GLANES = ['ev1', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172']
T0 = time.time()


def log(*a):
    print(f'[p136 e1m {time.time()-T0:.0f}s]', *a, flush=True)


def ranker(path, idx=None):
    import lightgbm as lgb
    r = pickle.load(open(path, 'rb'))
    assert len(r['boosters']) == 4 and len(r['features']) == 160 and int(r['rounds']) == 500, path
    bs = [lgb.Booster(model_str=s) for s in r['boosters']]
    return list(r['features']), [bs[i] for i in (idx or range(4))]


def predict(M, cols, rk):
    f, bs = rk
    pos = {c: i for i, c in enumerate(cols)}
    miss = [c for c in f if c not in pos]
    assert not miss, ('ranker の列が窓に無い (0 埋めしない)', miss[:5])
    X = np.ascontiguousarray(M[:, [pos[c] for c in f]], dtype=np.float32)
    return np.mean([b.predict(X, num_threads=4) for b in bs], 0)


def recs(d, lane=None):
    """hinj_m の出力 → {問い: (ok=None, key, pid, M, smiles)}, cols。h の問いは 'h:<mid>'・'h_c1:<mid>'"""
    fs = sorted(glob.glob(os.path.join(HF, d, 'c*of*.pkl')))
    assert fs, (d, '窓の出力が無い')
    out, cols, metas = {}, None, []
    for f in fs:
        z = pickle.load(open(f, 'rb'))
        cols = cols or z['meta']['cols']
        assert z['meta']['cols'] == cols and z['meta']['cnt']['analog_leak'] == 0
        metas.append(z['meta'])
        for q, r in z['rec'].items():
            if lane is not None:
                ln, q = q.split(':', 1)
                if ln != lane:
                    continue
            pid = np.asarray(r['pid'])
            assert len(pid) == r['M'].shape[0] == len(r['key']) == len(r['smiles']), q
            out[q] = (None, list(r['key']), pid, r['M'], list(r['smiles']))
    ns = sorted({int(m['chunk'].split('/')[1]) for m in metas})
    assert len(ns) == 1 and len(fs) == ns[0], (d, 'chunk が揃っていない', [m['chunk'] for m in metas])
    return out, cols, metas


def lists(R, cols, score_fn, pop):
    """問い → (上位 60 の key・smiles・点) (NB の cell 17 と同じ並べ)"""
    from p100_score import order_list
    L = {}
    for q, (_, ks, pid, M, smi) in R.items():
        s = score_fn(q, M)
        if s is None or not len(ks):
            continue
        s = np.asarray(s, np.float64)
        idx, scs, _ = order_list(s, dict(key=ks, formula=[''] * len(ks), pid=pid), pop)
        L[q] = ([ks[j] for j in idx], [smi[j] for j in idx], [float(s[j]) for j in idx])
    return L


def stage_ident():
    import p111_score as SC
    pop = SC.pop_v1()
    R, cols, metas = recs('e180_400_ident_s')
    assert all(m.get('ident') for m in metas)
    rk = ranker(RK_S)
    L = lists(R, cols, lambda q, M: predict(M, cols, rk), pop)
    bk = pickle.load(open(os.path.join(P136, 'smoke_a/e180_400/kroot/kaggle/working/p121/base_keys.pkl'), 'rb'))
    ms = sorted(set(bk) | set(L))
    top1 = full = 0; first_diff, only = [], dict(nb=0, ours=0)
    for m in ms:
        a, b = bk.get(m) or [], (L.get(m) or ([],))[0]
        if not a or not b:
            only['nb' if a else 'ours'] += int(bool(a or b)); continue
        top1 += int(a[0] == b[0]); full += int(a == b)
        if a != b:
            first_diff.append(next((i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)) + 1))
    n = sum(1 for m in ms if bk.get(m) and m in L)
    res = dict(n_nb=len([m for m in bk if bk[m]]), n_ours=len(L), n_both=n, top1_match=top1, full_list_match=full, only=only,
               first_diff_rank=dict(n=len(first_diff), q=[float(x) for x in np.quantile(first_diff, [0, .25, .5, .75, 1])] if first_diff else None),
               rule='1 位が全部一致 (n_both = n_nb、top1_match = n_both) で通過。list の 2 位以下は記述 (T4/3090 と同じ数値の揺れの型ならここでも出うる)')
    res['pass'] = bool(n == res['n_nb'] and top1 == n and not only['nb'])
    log('ident', json.dumps(res, ensure_ascii=False))
    return res


def stage_wlanes(lanes):
    import p111_score as SC
    import e1_up1 as E
    pop = SC.pop_v1(); rk = ranker(RK_M)
    res = dict(ranker='p136/ranker/ranker_m.pkl', window='hfeat_m/<lane>_up1_e1w (R_m の V1FE、hinj_m.py)', sets={}, win={})
    for l in lanes:
        T = E.feat(l, False)
        R, cols, _ = recs(f'{l}_up1_e1w')
        O, ws = E.window_w(T, R, cols, lambda m, M: predict(M, cols, rk), pop)
        assert O.e1_raw.notna().any(), (l, 'e1 の点が全欠け')
        res['win'][l] = ws
        res['sets'][l] = E.summary(l, T, O)
        save(l + '_w', O)
    return res


def h_fold():
    import p117_score as S
    Q, _ = S.h_queries()
    Q['molecule_id'] = Q.molecule_id.astype(str)
    Q['f'] = Q.cid.map(lambda c: zlib.crc32(str(c).encode()) % 5)
    assert Q.groupby('molecule_id').f.nunique().max() == 1
    return Q.groupby('molecule_id').f.first().to_dict()


def stage_wh():
    import p111_score as SC
    import e1_up1 as E
    pop = SC.pop_v1()
    fold = h_fold()
    rks = {k: ranker(OOF.format(k)) for k in range(5)}
    res = dict(ranker='p136/ranker/oof_m/ranker_m_f{k} (割り k = crc32(cid) % 5)', sets={}, win={}, n_by_fold={})
    for l in ('h', 'h_c1'):
        T = E.feat(l, False)
        R, cols, _ = recs('h_up1_e1w', lane=l)
        miss = [m for m in R if m not in fold]
        assert not miss, (l, '割りの無い問い', len(miss), miss[:5])
        res['n_by_fold'][l] = {int(k): int(v) for k, v in pd.Series([fold[m] for m in R]).value_counts().sort_index().items()}
        O, ws = E.window_w(T, R, cols, lambda m, M: predict(M, cols, rks[fold[m]]), pop)
        assert O.e1_raw.notna().any(), (l, 'e1 の点が全欠け')
        res['win'][l] = ws
        res['sets'][l] = E.summary(l, T, O)
        save(l + '_w', O)
    return res


def save(name, O):
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f'{name}.parquet')
    assert not os.path.exists(out), f'{out} が既にある'
    O.to_parquet(out, index=False)


def stage_ctl(sets):
    """a_ctl・seed だけ・bank だけの 1 位の一致 (engine の key と metric key)"""
    import p111_score as SC
    import p114_spec as SP
    from casmi import metric, roles
    pop = SC.pop_v1()
    rk01, rk23, rk4 = ranker(RK_M, [0, 1]), ranker(RK_M, [2, 3]), ranker(RK_M)
    st = roles._all_structs(); cl_of = dict(zip(st.key, st.cluster))
    res = dict(rule='a_ctl = 1 位の一致 (bank A_m・seed {0,1}) 対 (bank B_m・seed {2,3})。seed_only = bank A_m の {0,1} 対 {2,3}、'
                    'bank_only = 4 本の平均で bank A_m 対 B_m。key = engine の score_key (a_PR の pre と同じ)、mkey = casmi.metric の key',
               sets={})
    per = {}
    for s in sets:
        dA, dB = f'{s}_up1_e1w', f'{s}_up1_e1w_bkb'
        if not glob.glob(os.path.join(HF, dB, 'c*.pkl')):
            res['sets'][s] = dict(skipped='bank B_m の窓が無い'); continue
        RA, cA, _ = recs(dA); RB, cB, _ = recs(dB)
        LA01 = lists(RA, cA, lambda q, M: predict(M, cA, rk01), pop)
        LA23 = lists(RA, cA, lambda q, M: predict(M, cA, rk23), pop)
        LA4 = lists(RA, cA, lambda q, M: predict(M, cA, rk4), pop)
        LB23 = lists(RB, cB, lambda q, M: predict(M, cB, rk23), pop)
        LB4 = lists(RB, cB, lambda q, M: predict(M, cB, rk4), pop)
        qs = sorted(set(LA01) & set(LB23))
        mk = lambda L, q: metric.metric_key(L[q][1][0]) or L[q][0][0]
        o = dict(n=len(qs), n_A=len(LA01), n_B=len(LB23),
                 a_ctl=float(np.mean([LA01[q][0][0] == LB23[q][0][0] for q in qs])),
                 a_ctl_mkey=float(np.mean([mk(LA01, q) == mk(LB23, q) for q in qs])),
                 seed_only=float(np.mean([LA01[q][0][0] == LA23[q][0][0] for q in qs])),
                 bank_only=float(np.mean([LA4[q][0][0] == LB4[q][0][0] for q in qs if q in LB4])))
        try:
            T = SP.truth(s)
            tq = [q for q in qs if q in T]
            o['top1_truth'] = dict(A01=float(np.mean([mk(LA01, q) == T[q][0] for q in tq])), B23=float(np.mean([mk(LB23, q) == T[q][0] for q in tq])),
                                   A4=float(np.mean([mk(LA4, q) == T[q][0] for q in tq])), n=len(tq))
        except Exception as e:  # noqa: BLE001
            T = {}; o['truth_err'] = repr(e)
        res['sets'][s] = o
        per[s] = ({q: LA01[q][0][0] == LB23[q][0][0] for q in qs}, T)
        log('ctl', s, json.dumps(o, ensure_ascii=False))
    # m = max(0.05, 2 × SE_boot(a_PR − a_ctl))。a_PR は repro_top1 の pre (smoke の base_keys)、読む層 (e180_400・mb32・mm2a) の問いを塊で bootstrap
    import repro_top1 as RT
    rows = []
    for s in ('e180_400', 'mb32', 'mm2a_0', 'mm2a_1', 'mm2a_2'):
        if s not in per:
            continue
        P_, R_ = RT.load('P', s), RT.load('Rs', s)
        if P_ is None or R_ is None:
            continue
        ctl, T = per[s]
        for m in sorted(set(P_['pre']) & set(R_['pre']) | set(ctl)):
            k = T.get(m, (m,))[0] if T else m
            blk = cl_of.get(k) if isinstance(cl_of.get(k), str) else k
            rows.append((s, m, blk, (P_['pre'].get(m) == R_['pre'].get(m)) if (m in P_['pre'] and m in R_['pre']) else None, ctl.get(m)))
    D = pd.DataFrame(rows, columns=['lane', 'mol', 'blk', 'pr', 'ctl'])
    a_pr = float(D.pr.dropna().astype(float).mean()); a_c = float(D.ctl.dropna().astype(float).mean())
    rng = np.random.default_rng(20261112)
    B = list(D.groupby('blk').indices.values()); diffs = []
    pr = D.pr.values; ct = D.ctl.values
    for _ in range(2000):
        ii = np.concatenate([B[i] for i in rng.integers(0, len(B), len(B))])
        p = [float(x) for x in pr[ii] if x is not None]; c = [float(x) for x in ct[ii] if x is not None]
        diffs.append(np.mean(p) - np.mean(c))
    se = float(np.std(diffs, ddof=1))
    res['read'] = dict(lanes=sorted(set(D.lane)), n_pr=int(D.pr.notna().sum()), n_ctl=int(D.ctl.notna().sum()), n_blocks=len(B),
                       a_PR=a_pr, a_ctl=a_c, diff=a_pr - a_c, se_boot=se, m=max(0.05, 2 * se),
                       a_PR_ge_a_ctl_minus_m=bool(a_pr >= a_c - max(0.05, 2 * se)))
    log('read', json.dumps(res['read'], ensure_ascii=False))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['ident', 'wlanes', 'wh', 'ctl'])
    ap.add_argument('--lanes', default=','.join(GLANES))
    ap.add_argument('--sets', default='e180_400,mb32,mm2a_0,mm2a_1,mm2a_2,ev1')
    a = ap.parse_args()
    if a.stage == 'ident':
        r = stage_ident()
    elif a.stage == 'wlanes':
        ls = a.lanes.split(','); assert set(ls) <= set(GLANES), ls
        r = stage_wlanes(ls)
    elif a.stage == 'wh':
        r = stage_wh()
    else:
        r = stage_ctl(a.sets.split(','))
    os.makedirs(EV, exist_ok=True)
    json.dump(dict(prop='PROP-136', stage=f'段 3 S3-1 e1_up1_m --stage {a.stage}', **r),
              open(os.path.join(EV, f'e1_up1_m_{a.stage}.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('DONE', a.stage)
