"""PROP-146 段 1-0 K5-split と封印の台帳 (§2.2・§2.4)。正解の順位・点は読まない (p146-rule の前の段)。

1. 491 構造 (np 241 ∪ 未使用 250 = EV1.C1) を roles_v2 の塊 ∪ ECFP4 Tc >= 0.85 の直接の近傍の union-find で群にまとめる (137 の K-split と同じ)。
   群の id = 群の中の最小の key。np の群は 137 の k_split.parquet の grp と同じであることを assert (np と未使用は混ざらない)
2. fold = sha256(salt#群の id) の上位 8 byte % 5。salt は p146-u5-r1〜r10 の順に試し、assert を全部通った最初の 2 つを使う (値を見て替えない)
   assert: (a) fold ごとの構造の数 70〜130、np・未使用がそれぞれ 30〜70 (b) fold をまたぐ Tc の最大 < 0.85
   (c) 既存の割りとの連関 (群の単位) |φ| / Cramér の V < 0.2: HOLDX の側 crc(c#p134h)%2・H の 5 割り crc(c#p133f)%5・133 の K-set sha_bit(c#p133k2)・
       137 の割り r1 の半分 (np の群だけ)。c = 群の代表の塊 (群の中の最小の cluster)
   (d) 構成の差 (fold k と残りの 4 fold の割合の差の最大、k の最大) <= 0.20: 参照の本数の帯・主な adduct・イオンの向き・test 型の印 (c1_samelib)
   (e) 2 つの salt の fold の連関 V < 0.2 (2 つ目を選ぶときに 1 つ目と照らす)
3. 早期停止の内側の割り es_f = sha256('p146-es-fold' + 群の id) % 5 (np・未使用とも)。群が内側の割りをまたがないことを assert
4. 台帳 experiments/seal/p146_seal_registry.json: 割り 2 × 5 (CrossSplitK) と全学習 (FinalTrainU) の sha、universe の sha、salt の表の sha。
   台帳の sha は p146-rule の seal_registry_sha に入れる (この script は登録の前なので CASMI_P146_PRE_RULE=1 で照合を飛ばして読む)
5. 割りごとの near (学習側に近い EV1 の分子) と near_full (491 の全部に近い EV1 の分子)、守り 3 つ (MM2-A・MB32・E180) の正解と
   250 (と 491) の重なり (key・同じ塊・Tc >= 0.85)、H・hx の問いと 491 の key の重なり 0 を assert
6. 137 の回帰: 137 の台帳 (ledger の p137-rule と照合) に 137 の割り 10 本・FinalTrain の sha が今の式で居る、NP_full@R の重み 16 本が final_train で通る
出力: data/processed/p146/{k5_split.parquet, k5_seal_sets.json, guard_overlap_*.parquet} (git 外)、evidence p146-s0/k5_split.json (数と sha だけ)
起動: CASMI_P146_PRE_RULE=1 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p146/k5_split.py
"""
import hashlib, json, os, pickle, sys, zlib
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from casmi import roles as R  # noqa: E402
from casmi import metric  # noqa: E402

assert str(Path(R.__file__).resolve()).startswith(str(ROOT / 'src')), R.__file__
D = Path(os.path.realpath(ROOT / 'data')) / 'processed'
OUT = D / 'p146'
EV = ROOT / 'experiments/evidence/p146-s0'
TC = R.TC_SIB
K = 5
N_NEED = 2
GUARD = {'mm2a': ['mm2a_0', 'mm2a_1', 'mm2a_2'], 'mb32': ['mb32'], 'e180': ['e180_400', 'rest_0', 'rest_1', 'rest_2']}


def crc(s):
    return zlib.crc32(str(s).encode())


def sha_int(s):
    return int.from_bytes(hashlib.sha256(str(s).encode()).digest()[:8], 'big')


def sha_bit(s):
    return sha_int(s) >> 63


def phi(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def cramers_v(a, b):
    ct = pd.crosstab(np.asarray(a), np.asarray(b)).values.astype(float)
    n = ct.sum(); e = ct.sum(1, keepdims=True) * ct.sum(0, keepdims=True) / n
    chi2 = ((ct - e) ** 2 / e).sum()
    k = min(ct.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else float('nan')


def load():
    S = pd.read_parquet(R.RV / 'structs.parquet', columns=['group_id', 'key', 'smiles_orig', 'cluster', 'role', 'holdout', 'source'])
    A = S[S.source.isin(['np_examples', 'dev_np_c1'])].reset_index(drop=True)
    A['src'] = A.source.map({'np_examples': 'np', 'dev_np_c1': 'unused'})
    assert len(A) == 491 and A.key.is_unique and (A.role == 'dev').all() and (A.holdout == 'query').all(), len(A)
    assert frozenset(A.key) == R.learnable_keys_p146()
    SP = pd.read_parquet(R.RV / 'spectra.parquet', columns=['row', 'group_id', 'excl'])
    SP = SP[SP.group_id.isin(set(A.group_id))]
    nref = SP[SP.excl == ''].groupby('group_id').size()
    q = SP[SP.excl == 'query'].merge(pd.read_parquet(D / 'train_meta.parquet', columns=['row', 'adduct', 'ionization_mode']), on='row', how='left')
    assert q.adduct.notna().all() and q.group_id.nunique() == 491, q.group_id.nunique()
    A['nref'] = A.group_id.map(nref).fillna(0).astype(int)
    ad = q.groupby('group_id').adduct.agg(lambda x: x.value_counts().index[0])
    A['adduct'] = A.group_id.map(ad).map(lambda a: a if a in ('[M+H]+', '[M-H]-') else 'other')
    io = q.groupby('group_id').ionization_mode.agg(lambda x: tuple(sorted(set(x))))
    A['ctx'] = A.group_id.map(io).map(lambda t: 2 if len(t) == 2 else (0 if t == ('positive',) else 1))
    A['ref_band'] = pd.cut(A.nref, [-1, 10, 100, 10 ** 9], labels=['<=10', '11-100', '>100']).astype(str)
    E = pickle.load(open(D / 'p137/fit/s1/res.pkl', 'rb'))['E']
    sl = dict(zip(E.key, E.c1_samelib))
    A['testcell'] = A.key.map(sl)
    assert A.testcell.notna().all() and (A.testcell == 'same=0').sum() == 314, A.testcell.value_counts()
    return A


def groups(A):
    fps = R._fps(A.smiles_orig.tolist())
    n = len(A); par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    sim = np.array([DataStructs.BulkTanimotoSimilarity(fps[i], fps) for i in range(n)])
    cl = A.cluster.tolist()
    for i in range(n):
        for j in range(i + 1, n):
            if (isinstance(cl[i], str) and cl[i] == cl[j]) or sim[i, j] >= TC:
                a, b = f(i), f(j)
                if a != b:
                    par[a] = b
    root = [f(i) for i in range(n)]
    mem = {}
    for i, r in enumerate(root):
        mem.setdefault(r, []).append(A.key[i])
    name = {r: min(v) for r, v in mem.items()}
    A['grp'] = [name[r] for r in root]
    A['grp_cluster'] = A.grp.map(A.groupby('grp').cluster.agg(lambda x: min(str(c) for c in x)))
    assert A.groupby('grp').src.nunique().max() == 1, 'np と未使用が同じ群に居る'
    return A, sim


def comp_diff(A, fold, col):
    out = []
    for k in range(K):
        a = A[fold == k][col].value_counts(normalize=True); b = A[fold != k][col].value_counts(normalize=True)
        idx = a.index.union(b.index)
        out.append(float((a.reindex(idx, fill_value=0) - b.reindex(idx, fill_value=0)).abs().max()))
    return max(out)


def check(A, sim, salt, ks137, first=None):
    g = A.drop_duplicates('grp').reset_index(drop=True)
    gf = {x: sha_int(f'{salt}#{x}') % K for x in g.grp}
    fold = A.grp.map(gf).values
    gb = g.grp.map(gf).values
    c = g.grp_cluster
    cnt = [int((fold == k).sum()) for k in range(K)]
    cnp = [int(((fold == k) & (A.src == 'np').values).sum()) for k in range(K)]
    cun = [int(((fold == k) & (A.src == 'unused').values).sum()) for k in range(K)]
    cross = max(float(sim[np.ix_(fold == k, fold != k)].max()) for k in range(K))
    gn = g[g.src == 'np']
    r1 = gn.grp.map(dict(zip(ks137.grp, ks137['p137-npx-r1'])))
    assert r1.notna().all()
    assoc = dict(holdx_p134h=cramers_v(gb, c.map(lambda x: crc(f'{x}#p134h') % 2)),
                 h5_p133f=cramers_v(gb, c.map(lambda x: crc(f'{x}#p133f') % 5)),
                 kset_p133k2=cramers_v(gb, c.map(lambda x: sha_bit(f'{x}#p133k2'))),
                 p137_r1_np=cramers_v(gn.grp.map(gf).values, r1.values))
    if first is not None:
        assoc['salt_pair'] = cramers_v(gb, g.grp.map(first).values)
    comp = {col: comp_diff(A, fold, col) for col in ('ref_band', 'adduct', 'ctx', 'testcell')}
    fails = []
    if not all(70 <= x <= 130 for x in cnt) or not all(30 <= x <= 70 for x in cnp + cun):
        fails.append(f'(a) fold の数 {cnt} np {cnp} 未使用 {cun}')
    if cross >= TC:
        fails.append(f'(b) fold をまたぐ Tc の最大 {cross:.3f}')
    for k, v in assoc.items():
        if not np.isfinite(v) or abs(v) >= 0.2:
            fails.append(f'(c/e) {k} {v:.3f}')
    for k, v in comp.items():
        if v > 0.20:
            fails.append(f'(d) {k} {v:.3f}')
    return fold, gf, dict(salt=salt, n_fold=cnt, n_np=cnp, n_unused=cun, cross_tc_max=cross, assoc=assoc, comp_diff=comp,
                          fails=fails, ok=not fails)


def main():
    A = load()
    A, sim = groups(A)
    ks137 = pd.read_parquet(D / 'p137/k_split.parquet')
    m = A[A.src == 'np'].merge(ks137[['key', 'grp']], on='key', suffixes=('', '_137'))
    assert len(m) == 241 and (m.grp == m.grp_137).all(), 'np の群が 137 の k_split と違う'
    rep = dict(prop='PROP-146', stage='段 1-0 K5-split', n_struct=len(A), n_grp=int(A.grp.nunique()),
               grp_size=A.grp.value_counts().value_counts().sort_index().to_dict(),
               by_src={s: dict(n=int((A.src == s).sum()), n_grp=int(A[A.src == s].grp.nunique())) for s in ('np', 'unused')},
               ref_band=A.ref_band.value_counts().to_dict(), adduct=A.adduct.value_counts().to_dict(), ctx=A.ctx.value_counts().to_dict(),
               testcell=A.testcell.value_counts().to_dict(),
               rule="fold = sha256(f'{salt}#{grp}') の上位 8 byte % 5、grp = 塊 ∪ Tc>=0.85 の union-find の最小 key (np の群は 137 と同じ)",
               salts=[])
    used = {}
    for i in range(1, 11):
        salt = f'p146-u5-r{i}'
        first = used[next(iter(used))][1] if used else None
        fold, gf, r = check(A, sim, salt, ks137, first)
        rep['salts'].append(r)
        if r['ok']:
            used[salt] = (fold, gf)
        if len(used) == N_NEED:
            break
    assert len(used) == N_NEED, 'r1〜r10 で 2 つ揃わない (司令へ、§3.5)'
    salts = list(used)
    rep['used_salts'] = salts
    rep['rejected_salts'] = [r['salt'] for r in rep['salts'] if not r['ok']]
    for s in salts:
        A[s] = used[s][0]
    A['es_f'] = A.grp.map(lambda x: sha_int(f'p146-es-fold{x}') % 5)
    assert A.groupby('grp').es_f.nunique().max() == 1
    rep['es_fold'] = dict(rule="es_f = sha256(f'p146-es-fold{grp}') の上位 8 byte % 5", counts=A.es_f.value_counts().sort_index().to_dict(),
                          assoc_with_salts={s: cramers_v(A.drop_duplicates('grp').es_f, A.drop_duplicates('grp')[s]) for s in salts})
    OUT.mkdir(parents=True, exist_ok=True)
    tab = A[['group_id', 'key', 'src', 'grp', 'grp_cluster', 'nref', 'ref_band', 'adduct', 'ctx', 'testcell', 'es_f'] + salts]
    tab.to_parquet(OUT / 'k5_split.parquet', index=False)
    uni = R.learnable_keys_p146()
    rep['fold_sha'] = {s: hashlib.sha256(json.dumps([sorted(tab.key[tab[s] == k]) for k in range(K)]).encode()).hexdigest() for s in salts}
    rep['universe_sha'] = R._sha_keys(uni)
    # ---- 4. 台帳
    cross = {f'{s}/f{k}': R.CrossSplitK(s, K, k, frozenset(tab.key[tab[s] != k]), frozenset(tab.key[tab[s] == k]), uni)
             for s in salts for k in range(K)}
    fu = R.FinalTrainU(uni, uni)
    salt_table = dict(tried=[r['salt'] for r in rep['salts']], used=salts, rejected=rep['rejected_salts'])
    reg = dict(prop='PROP-146', note='封印の例外 (491 の k 割り) の台帳 (§2.4)。sha を p146-rule の seal_registry_sha に入れる。137 の台帳は別',
               universe=R.UNIVERSE_P146, universe_sha=rep['universe_sha'], k=K,
               cross_splits={k: v.sha() for k, v in cross.items()}, final_trains={'final': fu.sha()},
               fold_sha=rep['fold_sha'], salt_table=salt_table,
               salt_table_sha=hashlib.sha256(json.dumps(salt_table, sort_keys=True).encode()).hexdigest(),
               es_fold_rule=rep['es_fold']['rule'])
    if R.SEAL_REG_P146.exists():
        old = json.loads(R.SEAL_REG_P146.read_text())
        assert {k: old.get(k) for k in ('cross_splits', 'final_trains', 'universe_sha')} == \
               {k: reg[k] for k in ('cross_splits', 'final_trains', 'universe_sha')}, '台帳が既にあり中身が違う (上書きしない)'
    else:
        R.SEAL_REG_P146.write_text(json.dumps(reg, ensure_ascii=False, indent=1, sort_keys=True))
    rep['seal_registry_sha'] = R.file_sha(R.SEAL_REG_P146)
    # ---- 5. near
    S = R._structs()
    src = dict(zip(S.key, S.source)); lay = dict(zip(S.key, S.layer0))
    near = {}
    rep['splits'] = {}
    for k, cx in cross.items():
        r = R.assert_sealed_queries_k(cx.train_keys, f'K5-seal {k}', cross=cx)
        assert r['pre_rule'], 'p146-rule の後にこの script を回した'
        near[k] = sorted(r['near'])
        rep['splits'][k] = dict(n_train=len(cx.train_keys), n_score=len(cx.score_keys), n_near=r['n_near'],
                                near_by_source=pd.Series([src[x] for x in r['near']]).value_counts().to_dict() if r['near'] else {})
    rf = R.assert_sealed_queries_k(uni, 'K5-seal final', final=fu)
    nf = set(rf['near'])
    ev1 = S[S.role == 'dev']
    rep['near_full'] = dict(n=len(nf), sha=R._sha_keys(nf), by_source=pd.Series([src[x] for x in nf]).value_counts().to_dict() if nf else {},
                            by_layer0={l: dict(n_layer=int((ev1.layer0 == l).sum()), n_near=int(sum(lay[x] == l for x in nf)))
                                       for l in sorted(ev1.layer0.unique())})
    p137 = json.load(open(ROOT / 'experiments/evidence/p137-s0/k_seal.json'))
    rep['near_full']['p137_near_full_n'] = p137['near_full']['n']
    # ---- 守り 3 つの正解と 250 (と 491) の重なり
    mem = pd.read_parquet(D / 'p114/member.parquet', columns=['lane', 'molecule_id', 'smiles'])
    cache = pickle.load(open(D / 'p133/fit_truth_mkey_cache.pkl', 'rb'))
    SA = R._all_structs()
    kcl = dict(zip(S.key, S.cluster))
    rep['guard_overlap'] = {}
    for nm, ks in (('unused250', R.unused_keys()), ('all491', uni)):
        us = SA[SA.key.isin(ks)]
        ufp = R._fps(us.smiles_orig.tolist()); ucl = set(us.cluster.dropna())
        for g, lanes in GUARD.items():
            m = mem[mem.lane.isin(lanes)].drop_duplicates(['lane', 'molecule_id'])
            sm = m.smiles.astype(str).tolist()
            keys = [cache.get(s_) or metric.metric_key(s_) for s_ in sm]
            assert all(keys), g
            kh = [k_ in ks for k_ in keys]
            ch = [isinstance(kcl.get(k_), str) and kcl[k_] in ucl for k_ in keys]
            th = [max(DataStructs.BulkTanimotoSimilarity(f_, ufp)) >= TC for f_ in R._fps(sm)]
            anyh = [a or b or c_ for a, b, c_ in zip(kh, ch, th)]
            rep['guard_overlap'][f'{nm}|{g}'] = dict(n_mol=len(m), key=sum(kh), cluster=sum(ch), tc=sum(th), any=sum(anyh))
            pd.DataFrame(dict(lane=m.lane.values, molecule_id=m.molecule_id.astype(str).values, overlap=anyh)).to_parquet(
                OUT / f'guard_overlap_{nm}_{g}.parquet', index=False)
    # ---- H・hx の問いと 491 の key の重なり 0
    hk = {}
    for nm, p in (('h', D / 'p096/panels/h/truth.parquet'), ('hx', D / 'p133/hx/panel/truth.parquet')):
        t = pd.read_parquet(p)
        hk[nm] = len(set(cache.get(s_) or metric.metric_key(s_) for s_ in t.smiles.astype(str)) & uni)
    rep['h_key_overlap'] = hk
    assert all(v == 0 for v in hk.values()), ('H の問いと 491 の key が重なる', hk)
    # ---- 6. 137 の回帰 (137 の台帳を ledger の p137-rule と照らして読み、今の式の sha が居る)
    reg137 = R._registry()
    rule137 = json.load(open(ROOT / 'experiments/evidence/p137-rule/rules.json'))
    shas = set(reg137['cross_splits'].values())
    n_ok = 0
    for s in rule137['seal']['splits_used']:
        for h in (0, 1):
            cx = R.CrossSplit(s, h, frozenset(ks137.key[ks137[s] == h]), frozenset(ks137.key[ks137[s] != h]))
            assert cx.sha() in shas, ('137 の割りの sha が台帳に無い', s, h)
            R._check_registered(cx, 'cross'); n_ok += 1
    R._check_registered(R.FinalTrain(R.np_keys()), 'final')
    MD = D / 'p136/fit_xr/R/arms/NP_full/models'
    wk = {p.name: R.weight_kind(p)[0] for p in sorted(MD.glob('*.txt'))}
    assert len(wk) == 16 and set(wk.values()) == {'final_train'}, wk
    for p in sorted(MD.glob('*.txt'))[:1]:
        assert R.assert_exportable(p) == 'final_train'
    rep['p137_regression'] = dict(cross_splits_ok=n_ok, final_train_ok=True, np_full_R_weights=len(wk), weights_kind='final_train',
                                  n_weights_reg=len(R._weight_reg()))
    with open(OUT / 'k5_seal_sets.json', 'w') as f:
        json.dump(dict(near=near, near_full=sorted(nf)), f)
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(EV / 'k5_split.json', 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: rep[k] for k in ('n_struct', 'n_grp', 'grp_size', 'by_src', 'used_salts', 'rejected_salts', 'seal_registry_sha',
                                          'near_full', 'guard_overlap', 'h_key_overlap', 'p137_regression')}, ensure_ascii=False, default=str))
    for r in rep['salts']:
        print(r['salt'], r['n_fold'], r['n_np'], r['n_unused'], round(r['cross_tc_max'], 3), {k: round(v, 3) for k, v in r['assoc'].items()},
              {k: round(v, 3) for k, v in r['comp_diff'].items()}, r['fails'])
    print({k: v['n_near'] for k, v in rep['splits'].items()})


if __name__ == '__main__':
    sys.exit(main())
