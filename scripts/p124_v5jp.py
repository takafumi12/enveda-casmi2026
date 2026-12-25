"""PROP-124 (C) v5_J−′ の器と採点 (.venv = rdkit 2026.3.3、CPU)。rules: experiments/evidence/p124-rule/rules.json の C_v5jprime・health・reading_C。
段:
  prep  : lane × 腕ごとに p124_v5jp_spec の kw dir (v5 の run の kw の全 entry への symlink、e2 の 2 ファイルだけ腕の物)・BASE (v5jm_<ln> の写し)・
          keys の表 (universe = BASE ∪ PC ∪ 全腕と v5jm の e2 の list、lane で 1 枚を全腕の名前に置く) を作る
  score : 再生の rows (base の腕の r_post) を casmi.metric の dedupe + rank_of_truth (w_base/submission.csv) と突合し、
          v5_J− (p123/v5j/per_mol.parquet の v5_jminus) と並べて R1・H14・H13′・R2・床 (腕 base = v5_J−) を出す
          → data/processed/p124/v5jp/per_mol.parquet (git 外)・experiments/evidence/p124-c/c.json
usage:
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p124_v5jp.py --stage prep
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p124_v5jp.py --stage score --tag t0
"""
import argparse, json, os, pickle, shutil, sys, time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p124_v5jp_spec as JP  # noqa: E402  (先に)
import p123_v5j_spec as VS  # noqa: E402
import p114_spec as SP  # noqa: E402

EV = os.path.join(ROOT, 'experiments/evidence/p124-c')
OUTD = os.path.join(JP.P124, 'v5jp')
SEED, NB = 20261103, 2000
V5J_TAG = {'j_c1np': 'a1', 'j_c1x': 'a1', 'mm2a_0': 'a2', 'mm2a_1': 'a1', 'mm2a_2': 'a1'}   # v5_J− の最後の tag (GL/ICE の足し後、p123-s0)
T0 = time.time()


def log(*a):
    print(f'[p124 v5jp {time.time()-T0:.0f}s]', *a, flush=True)


def lane_arms(ln):
    return ['base', 'xf'] if ln == 'j_c1np' else ['base', 'f0', 'f1', 'f2', 'f3', 'f4']


def names():
    return [f'v5jp_{ln}_{a}' for ln in JP.LANES for a in lane_arms(ln)]


def make_kw(name):
    s = SP.spec(name)
    src, e2, dst = os.path.realpath(s['kw_src']), s['e2_src'], s['kw']
    for f in ('eng_lists.json', 'p086_agree.json'):
        assert os.path.exists(os.path.join(e2, f)), (name, e2, f)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    n = 0
    for f in sorted(os.listdir(src)):
        tgt = os.path.realpath(os.path.join(e2, f)) if f in ('eng_lists.json', 'p086_agree.json') else os.path.realpath(os.path.join(src, f))
        os.symlink(tgt, os.path.join(dst, f)); n += 1
    return n


def stage_prep():
    import pandas as pd
    import p114_prep as PP
    import p085_score as S85
    for sub in ('base_v5', 'keys'):
        os.makedirs(os.path.join(SP.OUT, sub), exist_ok=True)
    info = {}
    for ln in JP.LANES:
        nm = 'v5jm_' + ln
        src = os.path.join(VS.V5J, 'p114', 'base_v5', f'{nm}.pkl')
        Bj = pickle.load(open(src, 'rb'))
        t = pd.read_parquet(os.path.join(SP.spec(nm)['comp'], 'truth.parquet'))
        T = {str(m): (k, s) for m, k, s in zip(t.molecule_id, t.key, t.smiles)}
        Kold = pickle.load(open(os.path.join(VS.V5J, 'p114', 'keys', f'{nm}.pkl'), 'rb'))
        U = {m: list(o['C']) for m, o in Kold.items()}   # v5jm の表の universe (v5 の BASE ∪ e1_J− の BASE ∪ PC ∪ e2) から始める
        for m, lst in PP.universe(nm, Bj).items():
            U[m] = list(dict.fromkeys(U.get(m, []) + lst))
        n0 = sum(len(v) for v in U.values())
        nl = lane_arms(ln)
        for a in nl:
            name = f'v5jp_{ln}_{a}'
            nk = make_kw(name)
            shutil.copyfile(src, os.path.join(SP.OUT, 'base_v5', f'{name}.pkl'))
            for m, lst in PP.universe(name, Bj).items():
                U[m] = list(dict.fromkeys(U.get(m, []) + lst))
        assert set(U) <= set(T), (ln, len(set(U) - set(T)))
        mids = list(U)
        strs = sorted({s for m in mids for s in U[m]} | {T[m][1] for m in mids})
        C = S85.pmap(S85.comp, strs, 256)
        need = set()
        for m in mids:
            tc = C[T[m][1]]
            cnt = Counter(C[s] for s in U[m])
            need.update(s for s in U[m] if C[s] == tc or cnt[C[s]] > 1)
        K = S85.pmap(S85._mk, sorted(need), 16)
        out = {m: dict(tk=T[m][0], tc=C[T[m][1]], C={s: C[s] for s in U[m]}, K={s: K[s] for s in U[m] if s in K}) for m in mids}
        n_t = sum(any(v == o['tk'] for v in o['K'].values()) for o in out.values())
        # v5jm の keys の表との整合 (同じ文字列の key は同じ)
        n_bad = sum(1 for m in Kold for s, k in Kold[m]['K'].items() if m in out and s in out[m]['K'] and out[m]['K'][s] != k)
        assert n_bad == 0, (ln, '同じ文字列の key が v5jm の表と違う', n_bad)
        assert n_t >= info_t(Kold), (ln, '正解が universe に居る分子が v5jm より少ない')
        for a in nl:
            pickle.dump(out, open(os.path.join(SP.OUT, 'keys', f'v5jp_{ln}_{a}.pkl'), 'wb'))
        info[ln] = dict(arms=nl, n_mol=len(mids), n_universe_v5jm=n0, n_universe_union=sum(len(v) for v in U.values()), n_str=len(strs),
                        n_keyed=len(need), n_truth_in_universe=n_t, n_truth_in_universe_v5jm=sum(any(v == o['tk'] for v in o['K'].values()) for o in Kold.values()),
                        n_kw_entries=nk)
        log(ln, json.dumps(info[ln], ensure_ascii=False))
    os.makedirs(EV, exist_ok=True)
    json.dump(info, open(os.path.join(EV, 'prep.json'), 'w'), indent=1, ensure_ascii=False)
    log('prep DONE')


def info_t(K):
    return sum(any(v == o['tk'] for v in o['K'].values()) for o in K.values())


# ---------------------------------------------------------------- score
def rr(r):
    r = np.asarray(r, float)
    return np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)


def boot(d, seed=SEED):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    return dict(n=int(len(d)), d=float(d.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), se=float(b.std()))


def stage_score(tag):
    import pandas as pd
    from casmi.metric import dedupe_candidates, rank_of_truth, rdkit_version_ok
    assert rdkit_version_ok()
    V = pd.read_parquet(os.path.join(VS.V5J, 'per_mol.parquet'))
    V['molecule_id'] = V.molecule_id.astype(str)
    out = dict(tag=tag, lanes={}, v5j_tags=V5J_TAG)
    rows = []
    R = {}   # (ln, arm) -> Series(r_post)
    for ln in JP.LANES:
        nm = 'v5jm_' + ln
        t = pd.read_parquet(os.path.join(SP.spec(nm)['comp'], 'truth.parquet'))
        T = dict(zip(t.molecule_id.astype(str), t.key))
        mids = sorted(T)
        ref = V[(V.lane == ln) & (V.variant == 'v5_jminus')].set_index('molecule_id').r_post.reindex(mids)
        assert ref.notna().all(), (ln, 'v5_J− に居ない分子')
        R[(ln, 'v5jm')] = ref.astype(int)
        mm = json.load(open(os.path.join(VS.V5J, 'p114', 'replay', nm, V5J_TAG[ln], 'meta.json')))
        L = dict(n=len(mids), v5jm=dict(mrr=float(rr(ref.values).mean()), miss_c19=mm['metas'][0]['n_miss_mol'], miss_gl2=mm['metas'][0]['n_gl2_miss']), arms={})
        for a in lane_arms(ln):
            name = f'v5jp_{ln}_{a}'
            od = os.path.join(SP.OUT, 'replay', name, tag)
            X = pd.read_parquet(os.path.join(od, 'rows.parquet'))
            X = X[X.arm == 'base'].drop_duplicates('molecule_id').set_index('molecule_id')
            meta = json.load(open(os.path.join(od, 'meta.json')))
            s = pd.read_csv(os.path.join(od, 'w_base', 'submission.csv'))
            D = {str(m): [x for x in str(v).split(';') if x and x != 'nan'] for m, v in zip(s.molecule_id, s.smiles)}
            assert set(D) == set(mids), (name, '分子の集合が truth と違う')
            rp = np.array([int(rank_of_truth(dedupe_candidates(D[m], 25), {T[m]}) or 0) for m in mids])
            agree = int((X.r_post.reindex(mids).values == rp).sum())
            assert agree == len(mids), (name, 'rows の r_post と casmi.metric の順位が違う', len(mids) - agree)
            R[(ln, a)] = pd.Series(rp, index=mids)
            L['arms'][a] = dict(mrr=float(rr(rp).mean()), d_vs_v5jm=float((rr(rp) - rr(ref.values)).mean()), n_changed=int((rp != ref.values).sum()),
                                miss_c19=meta['metas'][0]['n_miss_mol'], miss_gl2=meta['metas'][0]['n_gl2_miss'], check=meta['check'])
            for m, r in zip(mids, rp):
                rows.append(dict(lane=ln, molecule_id=m, variant=a, r_post=int(r)))
        for m, r in zip(mids, ref.values):
            rows.append(dict(lane=ln, molecule_id=m, variant='v5jm', r_post=int(r)))
        # 床: 腕 base = v5_J− (e2 の list が同じなら再生も同じ)
        L['floor_base_vs_v5jm'] = dict(n_diff=int((R[(ln, 'base')].values != ref.values).sum()))
        out['lanes'][ln] = L
        log(ln, json.dumps({k: (v if k != 'arms' else {a: round(x['mrr'], 4) for a, x in v.items()}) for k, v in L.items()}, ensure_ascii=False, default=float))
    P = pd.DataFrame(rows)
    os.makedirs(OUTD, exist_ok=True)
    P.to_parquet(os.path.join(OUTD, 'per_mol.parquet'), index=False)
    # ---- R1 (J-c1np: xf − v5_J−)
    ln = 'j_c1np'; ref = rr(R[(ln, 'v5jm')].values)
    import zlib
    t = pd.read_parquet(os.path.join(SP.spec('v5jm_j_c1np')['comp'], 'truth.parquet'))
    T = dict(zip(t.molecule_id.astype(str), t.key))
    fold = np.array([zlib.crc32(str(T[m]).encode()) % 5 for m in R[(ln, 'v5jm')].index])
    d1 = rr(R[(ln, 'xf')].values) - ref
    out['R1'] = dict(boot(d1), mrr_v5jp=float(rr(R[(ln, 'xf')].values).mean()), mrr_v5jm=float(ref.mean()),
                     n_up=int((d1 > 0).sum()), n_down=int((d1 < 0).sum()),
                     by_fold={int(f): dict(n=int((fold == f).sum()), d=float(d1[fold == f].mean())) for f in range(5)},
                     base_minus_v5jm=boot(rr(R[(ln, 'base')].values) - ref),
                     xf_minus_base=boot(rr(R[(ln, 'xf')].values) - rr(R[(ln, 'base')].values)))
    p = out['R1']
    p['reading'] = ('上端 < 0 → e2 の記憶の層は実在' if p['hi'] < 0 else '上端 ≥ 0 → 実在は言えない') + ' / ' + \
                   ('点 > −0.010 → e2 の記憶の層は小さい' if p['d'] > -0.010 else '点 ≤ −0.010')
    # ---- H14 (J-c1x: 5 腕の平均 − v5_J−)
    def fivemean(ln_):
        return np.mean([rr(R[(ln_, f'f{k}')].values) for k in range(5)], axis=0)
    ln = 'j_c1x'; refx = rr(R[(ln, 'v5jm')].values)
    dx = fivemean(ln) - refx
    out['H14'] = dict(boot(dx), line=0.010, pass_=bool(abs(dx.mean()) <= 0.010),
                      per_arm={f'f{k}': float((rr(R[(ln, f'f{k}')].values) - refx).mean()) for k in range(5)},
                      base_minus_v5jm=float((rr(R[(ln, 'base')].values) - refx).mean()))
    out['R1_minus_H14'] = float(out['R1']['d'] - out['H14']['d'])
    # ---- H13′ (MM2-A: 3 lane を合わせて)
    dm, per_arm = [], {f'f{k}': [] for k in range(5)}
    for ln_ in VS.MM2A:
        refm = rr(R[(ln_, 'v5jm')].values)
        dm.append(fivemean(ln_) - refm)
        for k in range(5):
            per_arm[f'f{k}'].append(rr(R[(ln_, f'f{k}')].values) - refm)
    dm = np.concatenate(dm)
    out['H13p'] = dict(boot(dm), line=0.005, pass_=bool(abs(dm.mean()) <= 0.005),
                       per_arm={k: float(np.concatenate(v).mean()) for k, v in per_arm.items()},
                       per_lane={ln_: out['lanes'][ln_]['arms'] for ln_ in VS.MM2A})
    json.dump(out, open(os.path.join(EV, 'c_score.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('R1', json.dumps({k: out['R1'][k] for k in ('d', 'lo', 'hi', 'n_up', 'n_down')}), 'H14', json.dumps({k: out['H14'][k] for k in ('d', 'lo', 'hi', 'pass_')}),
        'H13p', json.dumps({k: out['H13p'][k] for k in ('d', 'lo', 'hi', 'pass_')}))
    log('score DONE')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['prep', 'score'])
    ap.add_argument('--tag', default='t0')
    a = ap.parse_args()
    stage_prep() if a.stage == 'prep' else stage_score(a.tag)
