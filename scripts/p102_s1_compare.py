"""PROP-102 段 1: 自前の表 (full・jh) と Ahmed の表の照合 (記述) + 推論コードの通し (.venv_fwd、CPU 数分)。

照合の定義 (自前の sets の表を見る前に固定、2026-10-24):
  共通の key の割合 = Ahmed の表の行 (key) のうち自前の表にもある割合。重み無し (key の数) と count 重み (Ahmed の数 = fragnet は T + D の
  match class の和、derivation は産物の数 n) の 2 つ。
  中止の線 (p102-rule の stage1_2_abort「共通の key < 50% → builder を 1 回見直す」) は **count 重みの割合の最小** で当てる:
    fragnet = 推論が読む stage A の鎖 (A・H) の全段、derivation = tf (71) と env r = 1, 2, 3。重み無しの割合は記述だけ
    (r = 3 の環境 id は 3 万親の抽出で 1 回しか出ない id が多く、重み無しでは抽出の揺れで下がる)。
  抽出の揺れの床 (結果を見た後に足した対照、2026-10-24): 自前 full を seed 1 で作り直した版 (full_s1) と seed 0 の差。Ahmed との差が
  床と同程度なら差は抽出の揺れで説明できる (記述)。
  ほか記述: 共通の key の上の LLR (stage A) / found 率 (derivation) の Pearson、stage B の V 内 MRR (集合内の正解の逆順位) を表 × featB の
  4 通り、両 stage B の点の Pearson、derivation の parity fixture (Ahmed、200 件) の gen_site_logfr の一致・Pearson
推論コードの通し: fragnet.compute を自前の表 (RES を差し替え) で V の集合 40 個 (正解 + decoy を候補に、library spectrum 1 本) に当て、
  特徴が全ゼロでないこと・Ahmed の表の特徴との Spearman を見る。derivation は Priors(TABLES 差し替え) を fixture の親・変換に当てる
出力: experiments/evidence/p102-s1/compare.json
usage: scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p102_s1_compare.py
"""
import json, os, pickle, sys, time
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p102_s1_fragnet as B  # noqa: E402  (Ahmed の code を sys.path に入れる)
fn = B.fn
from fams import derivation as dv  # noqa: E402

TAB = os.path.join(MAIN, 'processed/p102/tables')
AH_DER = os.path.join(B.CODE, 'fe_v4/res/derivation')
EV = os.path.join(ROOT, 'experiments/evidence/p102-s1')
STAGEA_TABS = [('A', 0), ('A', 1), ('A', 2), ('H', 0), ('H', 1), ('H', 2)]


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def share(ka, wa, ko):
    inn = np.isin(ka, ko)
    return dict(n_ahmed=int(len(ka)), n_own=int(len(ko)), common_unw=r4(inn.mean()) if len(ka) else None,
                common_w=r4(wa[inn].sum() / wa.sum()) if wa.sum() > 0 else None)


def cmp_counts(za, zo):
    out = {}
    for cn, chain in fn.CHAINS.items():
        for li in range(len(chain)):
            ka = np.union1d(za[f'{cn}_{li}_T_k'], za[f'{cn}_{li}_D_k'])
            w = np.zeros(len(ka))
            for g in 'TD':
                w[np.searchsorted(ka, za[f'{cn}_{li}_{g}_k'])] += za[f'{cn}_{li}_{g}_c'].sum(1)
            ko = np.union1d(zo[f'{cn}_{li}_T_k'], zo[f'{cn}_{li}_D_k'])
            out[f'{cn}_{li}'] = share(ka, w, ko)
    return out


def wcorr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return float(np.average((x - mx) * (y - my), weights=w) / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


def cmp_stageA(pa, po, za=None):
    """stage A の LLR 表 (鎖 A・H) を共通の key の上で比べる。za (基準側の countsA) があれば基準側の数 (T + D) で重みを付けた Pearson も。"""
    a = np.load(pa, allow_pickle=True); o = np.load(po, allow_pickle=True)
    out = {}
    for ci, cn in enumerate(('A', 'H')):
        for li in range(3):
            ka, la = a[f'k_{ci}_{li}'], a[f'l_{ci}_{li}']; ko, lo = o[f'k_{ci}_{li}'], o[f'l_{ci}_{li}']
            c, ia, io = np.intersect1d(ka, ko, return_indices=True)
            x, y = la[ia].ravel(), lo[io].ravel()
            e = dict(n_common=int(len(c)), llr_pearson=r4(np.corrcoef(x, y)[0, 1]) if len(c) > 1 else None,
                     llr_mad=r4(np.abs(x - y).mean()) if len(c) else None)
            if za is not None and len(c) > 1:
                w = np.zeros((len(c), 6))
                for g in 'TD':
                    kk = za[f'{cn}_{li}_{g}_k']; cc = za[f'{cn}_{li}_{g}_c']
                    _, i1, i2 = np.intersect1d(c, kk, return_indices=True)
                    w[i1] += cc[i2]
                w = w.ravel()
                e['llr_pearson_wcount'] = r4(wcorr(x, y, w + 1e-12))
            out[f'{ci}_{li}'] = e
    return out


def cmp_stageB(dirs):
    import lightgbm as lgb
    out = {}
    feats = {k: dict(np.load(os.path.join(d, 'featB.npz'))) for k, d in dirs.items()}
    models = {k: lgb.Booster(model_file=os.path.join(d, 'stageB.txt')) for k, d in dirs.items()}
    for fk, fb in feats.items():
        X, grp = B.stageB_X(fb)
        s = fb['set']; b = np.flatnonzero(np.r_[True, s[1:] != s[:-1]]); gp = fb['part'][b]; va = fb['part'] == 'V'
        sc = {}
        for mk, m in models.items():
            sc[mk] = m.predict(X[va], num_threads=4)
            out[f'feat_{fk}__model_{mk}'] = r4(B.within_mrr(sc[mk], fb['y'][va], grp[gp == 'V']))
        out[f'feat_{fk}__V_sets'] = int((gp == 'V').sum())
        if 'ahmed' in sc:
            for mk in sc:
                if mk != 'ahmed':
                    out[f'feat_{fk}__pearson_ahmed_vs_{mk}'] = r4(np.corrcoef(sc['ahmed'], sc[mk])[0, 1])
    return out


def cmp_derivation(ta, to):
    out = dict(glob_ahmed=r4(ta['glob']), glob_own=r4(to['glob']), meta_ahmed=ta['meta'], meta_own=to['meta'])
    names = sorted(ta['tf'])
    na = np.array([ta['tf'][n][1] for n in names]); sa = np.array([ta['tf'][n][0] for n in names])
    no = np.array([to['tf'].get(n, (0, 0))[1] for n in names]); so = np.array([to['tf'].get(n, (0, 0))[0] for n in names])
    ra = (sa + 2 * ta['glob']) / (na + 2); ro = (so + 2 * to['glob']) / (no + 2)
    out['tf'] = dict(n_names_common=int(sum(n in to['tf'] for n in names)), common_w=r4(na[np.isin(names, list(to['tf']))].sum() / na.sum()),
                     n_pearson=r4(np.corrcoef(na, no)[0, 1]), rate_pearson=r4(np.corrcoef(ra, ro)[0, 1]),
                     lograte_pearson=r4(np.corrcoef(np.log(ra), np.log(ro))[0, 1]))
    for r in (1, 2, 3):
        ea, eo = ta['env'][r], to['env'][r]
        ka = list(ea); w = np.array([ea[k][1] for k in ka]); inn = np.array([k in eo for k in ka])
        big = [k for k in ka if ea[k][1] >= dv.MIN_N and k in eo and eo[k][1] >= dv.MIN_N]
        fa = np.array([(ea[k][0] + 2 * ta['glob']) / (ea[k][1] + 2) for k in big]); fo = np.array([(eo[k][0] + 2 * to['glob']) / (eo[k][1] + 2) for k in big])
        out[f'env{r}'] = dict(n_ahmed=len(ka), n_own=len(eo), common_unw=r4(inn.mean()), common_w=r4(w[inn].sum() / w.sum()),
                              n_both_minN=len(big), lograte_pearson_minN=r4(np.corrcoef(np.log(fa), np.log(fo))[0, 1]) if len(big) > 2 else None)
    return out


def fixture_check(tables_path):
    fx = pickle.load(open(os.path.join(AH_DER, 'parity_fixture.pkl'), 'rb'))
    pr = dv.Priors(tables_path)
    same_feat = 0; a, o, rk_same, n = [], [], 0, 0
    for (psmi, combo, prod), fm, gm in fx['cases']:
        f = pr.features(psmi, prod, combo)
        same_feat += int(f == fm)
        if f is not None and fm is not None:
            a.append(fm['gen_site_logfr']); o.append(f['gen_site_logfr'])
            rk_same += int(f['gen_sib_rank'] == fm['gen_sib_rank']); n += 1
    return dict(cases=len(fx['cases']), identical=same_feat, both_found=n, site_logfr_pearson=r4(np.corrcoef(a, o)[0, 1]) if n > 2 else None,
                sib_rank_same=r4(rk_same / max(n, 1)), nonzero_site=r4(float(np.mean(np.array(o) != 0))) if n else None)


def fragnet_infer(ver, n_q=40, seed=3):
    """fragnet.compute (推論コードそのもの) を自前の表と Ahmed の表で通す。候補 = V の集合の正解 + decoy、fz は 0 (frag set は全候補)。"""
    from ctxlib import COL
    from scipy.stats import spearmanr
    sets = pickle.load(open(os.path.join(TAB, ver, 'res/fragnet/sets.pkl'), 'rb'))
    V = [x for x in sets if x['part'] == 'V']
    rng = np.random.default_rng(seed)
    qs = [V[i] for i in rng.choice(len(V), n_q, replace=False)]
    feats = {}
    for tag, res_dir in (('own', os.path.join(TAB, ver, 'res/fragnet')), ('ahmed', B.AHMED_RES)):
        fn._R.clear(); fn._GEN.clear(); fn.RES = res_dir
        P = SimpleNamespace(smiles=B.G['smiles'])
        out = []
        for x in qs:
            pid = np.r_[x['pid'], x['dec']].astype(np.int64)
            v = SimpleNamespace(n=len(pid), spectra=[B.spec_dict(x['spec'])], pid=pid, smiles=list(B.G['smiles'][pid]),
                                formula=list(B.G['formula'][pid]), X=np.zeros((len(pid), max(COL.values()) + 1), np.float32),
                                res=SimpleNamespace(P=P))
            out.append(fn.compute(v))
        feats[tag] = out
    fn.RES = B.AHMED_RES
    rep = {}
    for k in fn.NAMES:
        o = np.concatenate([f[k] for f in feats['own']]); a = np.concatenate([f[k] for f in feats['ahmed']])
        rep[k] = dict(nonzero=r4(float((o != 0).mean())), spearman_vs_ahmed=r4(spearmanr(o, a)[0]) if o.std() > 0 and a.std() > 0 else None)
    # 正解の集合内の逆順位 (fn_score、高いほど良い)
    mrr = {}
    for tag in feats:
        rr = []
        for f in feats[tag]:
            s = f['fn_score']; rr.append(1.0 / (1 + (s > s[0]).sum() + 0.5 * ((s == s[0]).sum() - 1)))
        mrr[tag] = r4(np.mean(rr))
    allzero = all(rep[k]['nonzero'] == 0 for k in fn.NAMES)
    assert not allzero, f'fragnet の特徴が全ゼロ ({ver})'
    return dict(n_queries=n_q, n_cands=int(sum(len(f['fn_score']) for f in feats['own'])), within_mrr_fn_score=mrr, feats=rep)


def sets_desc(sets, other=None):
    B.load_common()
    d = dict(n=len(sets), part=pd.Series([x['part'] for x in sets]).value_counts().to_dict(),
             dec_mean=r4(np.mean([len(x['dec']) for x in sets])))
    ds = np.concatenate([x['dsrc'] for x in sets]); d['dsrc_share'] = {int(k): r4(v) for k, v in pd.Series(ds).value_counts(normalize=True).items()}
    same = np.concatenate([B.G['formula'][x['dec']] == B.G['formula'][x['pid']] for x in sets]); d['same_formula_share'] = r4(same.mean())
    lib = B.G['meta'].lib.values[[x['spec'] for x in sets]]
    d['lib_share'] = {int(k): r4(v) for k, v in pd.Series(lib).value_counts(normalize=True).items()}
    d['mode_pos_share'] = r4(float((B.G['meta']['mode'].values[[x['spec'] for x in sets]] > 0).mean()))
    if other is not None:
        so = set(x['sid'] for x in other); d['common_truth_sid_share'] = r4(np.mean([x['sid'] in so for x in sets]))
    return d


def main():
    t0 = time.time()
    os.makedirs(EV, exist_ok=True)
    B.load_common()
    za = dict(np.load(os.path.join(B.AHMED_RES, 'countsA.npz')))
    sa = pickle.load(open(os.path.join(B.AHMED_RES, 'sets.pkl'), 'rb'))
    ta = pickle.load(open(os.path.join(AH_DER, 'prior_tables.pkl'), 'rb'))
    rep = dict(definition='共通の key = Ahmed の表の key のうち自前にもある割合。中止の線は count 重みの最小 (fragnet: stage A の鎖 A・H の全段、'
                          'derivation: tf と env r1-3) < 0.5 で builder を 1 回見直す')
    vers = [v for v in ('full_ahmedsets', 'full', 'jh', 'full_s1') if os.path.exists(os.path.join(TAB, v, 'res/fragnet/stageB.txt'))]
    # builder の検証 (Ahmed の sets で作り直した表 = Ahmed の表との差は手順の差だけ)
    fr = {}
    for v in vers:
        d = os.path.join(TAB, v, 'res/fragnet')
        zo = dict(np.load(os.path.join(d, 'countsA.npz')))
        so = pickle.load(open(os.path.join(d, 'sets.pkl'), 'rb'))
        e = dict(sets=sets_desc(so, sa), counts=cmp_counts(za, zo), stageA=cmp_stageA(os.path.join(B.AHMED_RES, 'stageA.npz'), os.path.join(d, 'stageA.npz'), za),
                 build_log=json.load(open(os.path.join(d, 'build_log.json'))))
        if v == 'full_ahmedsets':
            mx = 0.0
            for k in za:
                if k.endswith('_c') and k in zo and za[k].shape == zo[k].shape and np.array_equal(za[k[:-1] + 'k'], zo[k[:-1] + 'k']):
                    mx = max(mx, float(np.abs(za[k] - zo[k]).max()))
            e['counts_max_abs_diff'] = r4(mx)
            e['counts_tables_same_keys'] = int(sum(np.array_equal(za[k], zo[k]) for k in za if k.endswith('_k')))
            e['counts_tables'] = int(sum(1 for k in za if k.endswith('_k')))
        e['abort_min_common_w_stageA'] = r4(min(e['counts'][f'{c}_{l}']['common_w'] for c, l in STAGEA_TABS))
        fr[v] = e
    fr['sets_ahmed'] = sets_desc(sa)
    if 'full_s1' in vers:      # 抽出の揺れの床: 自前 full (seed 0) と自前 full (seed 1) の差
        d0, d1 = os.path.join(TAB, 'full/res/fragnet'), os.path.join(TAB, 'full_s1/res/fragnet')
        z0 = dict(np.load(os.path.join(d0, 'countsA.npz'))); z1 = dict(np.load(os.path.join(d1, 'countsA.npz')))
        fr['floor_full_vs_full_s1'] = dict(counts=cmp_counts(z0, z1), stageA=cmp_stageA(os.path.join(d0, 'stageA.npz'), os.path.join(d1, 'stageA.npz'), z0))
    fr['stageB'] = cmp_stageB({'ahmed': B.AHMED_RES, **{v: os.path.join(TAB, v, 'res/fragnet') for v in vers}})
    rep['fragnet'] = fr
    print('fragnet 照合済み', f'{time.time() - t0:.0f}s', flush=True)
    de = {}
    for v in ('full', 'jh'):
        p = os.path.join(TAB, v, 'res/derivation/prior_tables.pkl')
        if not os.path.exists(p):
            continue
        to = pickle.load(open(p, 'rb'))
        c = cmp_derivation(ta, to)
        c['abort_min_common_w'] = r4(min([c['tf']['common_w']] + [c[f'env{r}']['common_w'] for r in (1, 2, 3)]))
        c['fixture'] = fixture_check(p)
        de[v] = c
    if 'full' in de and 'jh' in de:
        tf_ = pickle.load(open(os.path.join(TAB, 'full/res/derivation/prior_tables.pkl'), 'rb'))
        tj_ = pickle.load(open(os.path.join(TAB, 'jh/res/derivation/prior_tables.pkl'), 'rb'))
        de['jh_vs_full'] = cmp_derivation(tf_, tj_)
    if os.path.exists(os.path.join(TAB, 'full_s1/res/derivation/prior_tables.pkl')):   # 抽出の揺れの床
        de['floor_full_vs_full_s1'] = cmp_derivation(pickle.load(open(os.path.join(TAB, 'full/res/derivation/prior_tables.pkl'), 'rb')),
                                                     pickle.load(open(os.path.join(TAB, 'full_s1/res/derivation/prior_tables.pkl'), 'rb')))
    de['fixture_ahmed_selftest'] = fixture_check(os.path.join(AH_DER, 'prior_tables.pkl'))
    rep['derivation'] = de
    print('derivation 照合済み', f'{time.time() - t0:.0f}s', flush=True)
    rep['infer'] = {v: fragnet_infer(v) for v in ('full', 'jh') if v in vers}
    # 中止の線
    ab = {}
    if 'full' in fr:
        ab['fragnet_full_min_common_w'] = fr['full']['abort_min_common_w_stageA']
    if 'full' in de:
        ab['derivation_full_min_common_w'] = de['full']['abort_min_common_w']
    ab['fires'] = bool(any(v is not None and v < 0.5 for v in ab.values()))
    rep['abort_line'] = ab
    rep['secs'] = round(time.time() - t0)
    json.dump(rep, open(os.path.join(EV, 'compare.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(ab, ensure_ascii=False), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
