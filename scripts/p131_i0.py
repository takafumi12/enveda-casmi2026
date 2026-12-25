"""PROP-131 段 0 の I0: key の memo と 4 worker の先回しが、包む前の関数と全 SMILES で文字列一致することを確かめ、1 本ずつの秒を測る。

lane ごとに (p128-smoke の保存物、読むだけ):
  std   : 集合の SMILES (p128/ctab.parquet の行の順) を Injector.rec と同じ 2 段 (standardize_smiles、None なら keep_charged=True) で主が作る
  ref   : 包む前の関数 (chem.score_key(std)・nb35 の source の canonicalize(s)) を文字列ごとに 1 回、主で順に計算 (秒つき)
          対象 = 集合の std と s・nb35/nb37 の入力 (eng_lists.json の e と submission_pre68.csv の v の代理) の生の文字列・p125/mk_nb.json の文字列
  (b)   : c131.keys.prefetch (新しい python の子 4 つ・ファイル) の結果 = ref
  (a)   : memo (先回しの結果で埋める) を nb22 (e1 の注入)・nb35 (fuse2、NB の source を exec)・nb37 (NB の cell をそのまま exec) の順に再生し、
          全呼び出しの返り値 = ref。セルごとの呼び出し・当たり・今の NB と新の NB で計算する秒 (ref の秒の和)
  (c)   : canonicalize は NB の nb35 から抜いた source。ref を NB が書いた値 (p125/mk_nb.json・ctab.parquet の mkey) とも照合 (錨)
  det   : ref の関数を 500 本ずつで 2 回計算して一致
fault (別の項目): e180_400 の集合の先頭 1,500 本で、締切・子の異常終了・子の停止・子を起こせない の 4 つを注入して結果 = ref
出力: experiments/evidence/p131-i0/<lane>.json (数だけ)、data/processed/p131/i0/<lane>/ (ref の表・子の作業場所、git 外)
usage: scripts/run_limited.sh --cores 5 .venv_fwd/bin/python scripts/p131_i0.py --lanes jnp_c1 [e180_400 ...] [fault]
"""
import argparse, ast, json, os, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parent
sys.path.insert(0, str(WT / 'src'))
P = (WT / 'data').resolve() / 'processed'
SM = P / 'p128/smoke'
NB = P / 'kaggle_push/casmi26-p128g-src/casmi26-p128g.ipynb'
CODE = (P / 'kaggle_assets/casmi26-p112-assets/casmi26-p103-assets/casmi26-v3-models/code').resolve()
EV = WT / 'experiments/evidence/p131-i0'
OUT = P / 'p131/i0'
SIG_VISIBLE = '654e030e4173780e945252b4a5adf70b'
sys.path.insert(0, str(CODE))

import numpy as np, pandas as pd   # noqa: E402
import rdkit   # noqa: E402
from rdkit import Chem, RDLogger   # noqa: E402
from casmi import chem   # noqa: E402
from c131 import keys as K   # noqa: E402
RDLogger.DisableLog('rdApp.*')


def nb_cells():
    nb = json.load(open(NB))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    c35, c37 = code[25], code[27]
    assert c35.startswith('# [PROP-042 置換: cell 19'), c35[:60]
    assert c37.startswith('# [PROP-059 追加] metric-identity fusion の健全性'), c37[:60]
    return c35, c37


def seg35(c35):
    """nb35 の定義の部分 (lru_cache の import から fuse2 の終わりまで)。ENG 等に触る後半は除く"""
    a = c35.index('from functools import lru_cache\n')
    b = c35.index('\nN_C19_FAIL = 0')
    return c35[a:b] + '\n'


def n_heavy(s):
    m = Chem.MolFromSmiles(s, sanitize=False) if isinstance(s, str) else None
    return m.GetNumHeavyAtoms() if m is not None else len(s or '')


def timed(f, s):
    t0 = time.perf_counter()
    v = f(s)
    return v, time.perf_counter() - t0


def q(a):
    a = np.asarray(a, float)
    if not len(a):
        return {}
    srt = np.sort(a)
    return dict(n=int(len(a)), sum_s=round(float(a.sum()), 1), mean_ms=round(1000 * float(a.mean()), 2), p50_ms=round(1000 * float(np.quantile(a, .5)), 2),
                p99_ms=round(1000 * float(np.quantile(a, .99)), 1), max_ms=round(1000 * float(a.max()), 1),
                top1pct_share=round(float(srt[-max(1, len(a) // 100):].sum() / a.sum()), 3) if a.sum() > 0 else None)


class Checker:
    """memo の前に置き、返り値を ref と照合し、セルごとに今の NB / 新の NB で計算する秒を数える"""

    def __init__(self, g, ref, f_raw):
        self.g, self.ref, self.f_raw = g, ref, f_raw
        self.mis, self.unref, self.ex = 0, 0, []
        self.now_s, self.new_s, self.calls = {}, {}, {}

    def __call__(self, s):
        cell = self.g.cell
        before = self.g.stats.get(cell, [0, 0, 0])[2]
        v = self.g(s)
        miss = self.g.stats[cell][2] > before
        r = self.ref.get(s) if isinstance(s, str) else None
        if r is None:
            self.unref += 1
            rv, t = timed(self.f_raw, s)
            if isinstance(s, str):
                self.ref[s] = (rv, t)
            r = (rv, t)
        if v != r[0]:
            self.mis += 1
            if len(self.ex) < 5:
                self.ex.append([s, v, r[0]])
        self.calls[cell] = self.calls.get(cell, 0) + 1
        self.now_s[cell] = self.now_s.get(cell, 0.0) + r[1]
        if miss:
            self.new_s[cell] = self.new_s.get(cell, 0.0) + r[1]
        return v


class Shim:
    pass


def load_lane(L):
    w = SM / L / 'kroot/kaggle/working'
    D = pd.read_parquet(w / 'p128/ctab.parquet', columns=['molecule_id', 'smiles', 'mkey'])
    assert len(D) > 0 and D.smiles.notna().all(), ('集合が空・SMILES の欠け', L)
    ENG = json.load(open(w / 'eng_lists.json'))
    V = pd.read_csv(w / 'submission_pre68.csv')
    mk_nb = json.load(open(w / 'p125/mk_nb.json'))
    assert ENG and len(V) and mk_nb, L
    return w, D, ENG, V, mk_nb


def replay(L, tag, V, ENG, mk_nb, tasks, vals, RK, RM, c35, c37):
    """先回しの結果で埋めた memo を nb22 → nb35 → nb37 の順に再生し、全呼び出しを ref と照合する (NB の source を exec)"""
    shim = Shim()
    ns = dict(chem=shim, ALPHA=0.6, KRR=3.0)
    exec(seg35(c35), ns)
    canon_nb35 = ns['canonicalize_smiles_to_ik14']
    sk = K.memo(chem.score_key, 'score_key'); mk = K.memo(canon_nb35, 'canonicalize_smiles_to_ik14')
    for (k, s), v in zip(tasks, vals):
        if v is not None:
            (sk if k == 'k' else mk).d[s] = v
    ck_sk, ck_mk = Checker(sk, RK, chem.score_key), Checker(mk, RM, canon_nb35)
    shim.score_key = ck_sk
    ns['canonicalize_smiles_to_ik14'] = ck_mk      # NB: nb35 の定義の直後に大域の名前を差し替える
    out = {}
    # nb22: Injector.rec (smi ごとの cache → score_key(std))
    sk.cell = mk.cell = 'nb22'
    for k, s in tasks:
        if k == 'k':
            ck_sk(s)
    # nb35: fuse2
    sk.cell = mk.cell = 'nb35'
    t0 = time.time(); n35 = 0
    for mid, s in zip(V.molecule_id, V.smiles):
        vs = [x for x in str(s).split(';') if x and x != 'CCO']
        e = ENG.get(str(mid))
        if e and e['smiles']:
            ns['fuse2'](vs, e['smiles'], e['keys']); n35 += 1
    out['nb35'] = dict(mols=n35, secs=round(time.time() - t0, 1), lru=str(ns['metric_identity'].cache_info()))
    # nb37: NB のセルをそのまま exec (_sig = visible の値で半数未満の assert を外す)
    sk.cell = mk.cell = 'nb37'
    ns.update(v4=V, ENG=ENG, te=pd.DataFrame(dict(molecule_id=V.molecule_id)), _sig=SIG_VISIBLE, json=json)
    cwd = os.getcwd(); wd37 = OUT / L / f'nb37_{tag}'; wd37.mkdir(parents=True, exist_ok=True); os.chdir(wd37)
    t0 = time.time()
    try:
        exec(c37, ns)
    finally:
        os.chdir(cwd)
    out['nb37'] = dict(secs=round(time.time() - t0, 1), P59_H={k: v for k, v in ns['P59_H'].items() if k != 'metric_identity_cache'})
    # nb49・nb50: metric key (_mk125 → canonicalize) の当たりは mk_nb.json の文字列が memo に居るかで数える (呼ばない)
    hit49 = [s in mk.d for s in mk_nb]
    out['nb49_50'] = dict(n=len(mk_nb), hit=int(sum(hit49)), hit_frac=round(sum(hit49) / len(mk_nb), 4),
                          now_s=round(sum(RM[s][1] for s in mk_nb), 1), new_s=round(sum(RM[s][1] for s, h in zip(mk_nb, hit49) if not h), 1))
    out['a'] = dict(mis_score_key=ck_sk.mis, mis_canon=ck_mk.mis, unref=ck_sk.unref + ck_mk.unref, ex=ck_sk.ex + ck_mk.ex)
    out['memo'] = {nm: dict(stats=g.stats, now_s={c: round(v, 1) for c, v in ck.now_s.items()},
                            new_s={c: round(v, 1) for c, v in ck.new_s.items()})
                   for nm, g, ck in (('score_key', sk, ck_sk), ('canon', mk, ck_mk))}
    return out, dict(score_key=len(sk.d), canon=len(mk.d))


def run_lane(L, workers):
    t_lane = time.time()
    c35, c37 = nb_cells()
    csrc = K.canon_src(c35)
    w, D, ENG, V, mk_nb = load_lane(L)
    import pickle
    B12 = pickle.load(open(w / 'p121/lists_c12.pkl', 'rb'))['BASE']
    VB = pd.DataFrame([(str(m), ';'.join([x for x in b[0] if isinstance(x, str) and x][:25])) for m, b in B12.items()], columns=['molecule_id', 'smiles'])
    assert len(VB) and (VB.smiles.str.len() > 0).any(), ('BASE が空', L)
    out = dict(lane=L, rdkit=rdkit.__version__, chem_file=chem.__file__, chem_sha=K.sha256_file(chem.__file__), canon_sha=K.sha256_text(csrc),
               nb=str(NB.name), nb_sha=K.sha256_file(NB))
    # ns35: NB の nb35 の定義をそのまま exec (chem は shim、canonicalize は後で memo に差し替える)
    shim = Shim()
    ns = dict(chem=shim, ALPHA=0.6, KRR=3.0)
    exec(seg35(c35), ns)
    canon_nb35 = ns['canonicalize_smiles_to_ik14']
    canon_c = K.canon_from_src(csrc)          # 子と同じ経路 (抜き出した source の exec)
    set_smis = list(dict.fromkeys(D.smiles.tolist()))
    # --- std (主、Injector.rec と同じ 2 段)
    t0 = time.time(); std, n_kc = {}, 0
    for s in set_smis:
        x = chem.standardize_smiles(s) if s else None
        if x is None and s:
            x = chem.standardize_smiles(s, keep_charged=True); n_kc += int(x is not None)
        std[s] = x
    out['std'] = dict(secs=round(time.time() - t0, 1), n=len(set_smis), none=sum(v is None for v in std.values()), keep_charged=n_kc,
                      eq_raw=round(sum(std[s] == s for s in set_smis) / len(set_smis), 4))   # M3 の記述: s == std の割合
    std_u = list(dict.fromkeys(x for x in std.values() if x is not None))
    ve = []
    for e in ENG.values():
        ve += [x for x in (e.get('smiles') or []) if isinstance(x, str) and x]
    for s in V.smiles:
        ve += [x for x in str(s).split(';') if x and x != 'CCO']
    for s in VB.smiles:
        ve += [x for x in str(s).split(';') if x]
    ve = list(dict.fromkeys(ve))
    # --- ref (包む前の関数、主で順に、秒つき)
    t0 = time.time()
    RK, RM = {}, {}
    for x in std_u:
        RK[x] = timed(chem.score_key, x)
    t_k_set = time.time() - t0
    for s in set_smis:
        RM[s] = timed(canon_nb35, s)
    t_m_set = time.time() - t0 - t_k_set
    for x in ve:
        if x not in RK:
            RK[x] = timed(chem.score_key, x)
        if x not in RM:
            RM[x] = timed(canon_nb35, x)
    for x in mk_nb:
        if x not in RM:
            RM[x] = timed(canon_nb35, x)
    out['ref_secs'] = dict(k_set=round(t_k_set, 1), m_set=round(t_m_set, 1), total=round(time.time() - t0, 1), nK=len(RK), nM=len(RM))
    # 錨 (c): NB が書いた metric key と照合
    out['anchor'] = dict(mk_nb_n=len(mk_nb), mk_nb_mis=sum(RM[s][0] != v for s, v in mk_nb.items()),
                         ctab_mkey_mis=int(sum(RM[s][0] != (m if isinstance(m, str) else None) for s, m in zip(D.smiles, D.mkey))),
                         canon_c_vs_nb35_mis=sum(canon_c(s) != RM[s][0] for s in random.Random(1).sample(set_smis, min(300, len(set_smis)))))
    # 決定性
    rr = random.Random(0)
    sk_s = rr.sample(list(RK), min(500, len(RK))); sm_s = rr.sample(list(RM), min(500, len(RM)))
    out['det'] = dict(n=len(sk_s) + len(sm_s), mis=sum(chem.score_key(x) != RK[x][0] for x in sk_s) + sum(canon_nb35(x) != RM[x][0] for x in sm_s))
    # 時間の量 (今の e1 = 集合の SMILES ごとに score_key(std)、新 = std の重複なしを子で)
    tk_now = [RK[std[s]][1] for s in set_smis if std[s] is not None]
    out['secs'] = dict(key_now=q(tk_now), key_uniq_std=q([RK[x][1] for x in std_u]), mk_set=q([RM[s][1] for s in set_smis]),
                       mk_nb_extra=q([RM[s][1] for s in mk_nb if s not in std]))
    # bench の標本 (p131_t0 と同じ 400 本) で負荷の補正比
    bs = D.smiles.drop_duplicates().sample(n=min(400, D.smiles.nunique()), random_state=0).tolist()
    bk = [RK[std[s]][1] for s in bs if std[s] is not None]
    out['bench_sample'] = dict(n=len(bs), score_key_ms=round(1000 * float(np.mean(bk)), 2), mkey_ms=round(1000 * float(np.mean([RM[s][1] for s in bs])), 2))
    # --- (b) 先回し (子 4 つ)
    tasks = [('k', x) for x in std_u] + [('m', s) for s in set_smis]
    t0 = time.time(); nh = [n_heavy(s) for _, s in tasks]; t_nh = time.time() - t0
    wd = OUT / L / 'pool'; wd.mkdir(parents=True, exist_ok=True)
    vals, hp = K.prefetch(tasks, nh, chem.score_key, canon_nb35, str(wd), str(CODE), csrc, chem.__file__, rdkit.__version__, n_workers=workers)
    hp['secs_heavy'] = round(t_nh, 1)
    mis_b = [(k, s, v) for (k, s), v in zip(tasks, vals) if v != (RK if k == 'k' else RM)[s][0]]
    out['pool'] = hp
    out['b'] = dict(n=len(tasks), mis=len(mis_b), ex=mis_b[:5])
    # --- (a) memo の再生 (v の代理 2 つ: pre68 = fuse2 の後の list (上側)、base = lists_c12.pkl の BASE の上位 25 (c12 の入口、下側))
    out['replay'] = {}
    mis_a = 0
    for tag, VV in (('pre68', V), ('base', VB)):
        r, d = replay(L, tag, VV, ENG, mk_nb, tasks, vals, RK, RM, c35, c37)
        out['replay'][tag] = r
        mis_a += r['a']['mis_score_key'] + r['a']['mis_canon']
    out['a'] = dict(mis=mis_a, by={t: out['replay'][t]['a'] for t in out['replay']})
    out['dict_n'] = d
    out['I0_pass'] = bool(out['a']['mis'] == 0 and out['b']['mis'] == 0 and out['det']['mis'] == 0
                          and out['anchor']['canon_c_vs_nb35_mis'] == 0)
    out['secs_lane'] = round(time.time() - t_lane, 1)
    # ref の表 (git 外)
    pd.DataFrame([(s, v, t) for s, (v, t) in RK.items()], columns=['smiles', 'val', 't']).to_parquet(OUT / L / 'ref_score_key.parquet', index=False)
    pd.DataFrame([(s, v, t) for s, (v, t) in RM.items()], columns=['smiles', 'val', 't']).to_parquet(OUT / L / 'ref_canon.parquet', index=False)
    return out


def run_fault(workers, n=1500):
    c35, _ = nb_cells()
    csrc = K.canon_src(c35)
    canon = K.canon_from_src(csrc)
    _, D, _, _, _ = load_lane('e180_400')
    smis = list(dict.fromkeys(D.smiles.tolist()))[:n]
    stds = []
    for s in smis:
        x = chem.standardize_smiles(s) or chem.standardize_smiles(s, keep_charged=True)
        if x is not None:
            stds.append(x)
    tasks = [('k', x) for x in dict.fromkeys(stds)] + [('m', s) for s in smis]
    ref = [chem.score_key(s) if k == 'k' else canon(s) for k, s in tasks]
    nh = [n_heavy(s) for _, s in tasks]
    cases = dict(
        none=dict(kw={}, expect=['pool']),
        deadline=dict(kw=dict(deadline_s=1.5), expect=['partial', 'serial']),
        crash=dict(kw=dict(fault=dict(crash=0, after=2)), expect=['partial']),
        hang=dict(kw=dict(fault=dict(hang=1, after=1), deadline_s=40.0), expect=['partial']),
        nopython=dict(kw=dict(python='/nonexistent/python3'), expect=['serial']),
    )
    out = dict(n_tasks=len(tasks))
    for nm, c in cases.items():
        wd = OUT / 'fault' / nm; wd.mkdir(parents=True, exist_ok=True)
        vals, h = K.prefetch(tasks, nh, chem.score_key, canon, str(wd), str(CODE), csrc, chem.__file__, rdkit.__version__, n_workers=workers, **c['kw'])
        mis = sum(v != r for v, r in zip(vals, ref))
        out[nm] = dict(mis=mis, mode=h['mode'], expect=c['expect'], ok=bool(mis == 0 and h['mode'] in c['expect']),
                       reason=h['reason'], n_child=h['n_child'], n_serial=h['n_serial'], secs_pool=h['secs_pool'], rc=h['rc'])
        print('[p131] fault', nm, out[nm], flush=True)
    out['pass'] = all(out[nm]['ok'] for nm in cases)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', nargs='+', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    for L in a.lanes:
        o = run_fault(a.workers) if L == 'fault' else run_lane(L, a.workers)
        json.dump(o, open(EV / f'{L}.json', 'w'), indent=1, ensure_ascii=False, default=str)
        print('[p131] I0', L, json.dumps({k: o.get(k) for k in ('I0_pass', 'a', 'b', 'det', 'anchor', 'pool', 'secs_lane', 'pass')}, ensure_ascii=False, default=str), flush=True)


if __name__ == '__main__':
    main()
