"""PROP-114 段 2b: δ′ v5 の提出 NB の c12 以降 (c12 → c15 (枠・昇格) → fraggap → c19 (RRF・GL/ICE) → XF → r2 → r2 の健全性 → stereo 除去) を
CPU で再生し、段を抜く腕・閾値の格子・tie20 を走らせる (.venv_fwd、rdkit 2025.3.6)。p113_replay の型 (files の組み立て) で、違いは:
  - 入力: scripts/p114_spec.spec (v5 = p112/runs/9c/<lane>、MM2-A = p111/judge/runs/base ∪ new の点)。BASE = p114_prep の v5 の BASE
  - 腕ごとに c12 から全部を走らせる (枠・昇格に触る腕があるので前段も腕ごと)。fork した worker が腕を順に、名前空間は腕ごとに deepcopy
  - 腕 = セルの文字列の置換 (p114_spec.parse の touch ごとに 1 か所を assert)。base は置換なし (metric_identity の memo だけ、p113 と同じ)
  - 連鎖: e1 (BASE の 25 本)・c15 後・c19 後・XF 後・r2h 後 (stereo 除去の直前) の list の正解の順位 (p113_replay.rank_of、公式 key)
  - 被覆: c19 の rerank の入力 (同じ式が 2 本以上の群) で点の無い候補がある分子の数と、XF の GL2 の欠け (fake run_gl) を腕ごとに数える
identity (v5 の spec): base の post の文字列 = その run の submission.csv (全分子) を主プロセスで検査し、違えば止める。
  ID_ARMS (今の値で置換の経路を通す) と base_end (worker の最後) の順位 = base (全分子) も検査する。
出力: data/processed/p114/replay/<spec>/<tag>/{rows.parquet, meta.json, exec_*.log} (git 外)
usage: CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p114_replay.py --spec e180_400 --arms id|all|<a,b,..> --tag t
"""
import argparse, contextlib, copy, io, json, math, os, pickle, shutil, sys, time, types, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p104_replay as P  # noqa: E402
import p107_gate as G7  # noqa: E402
import p113_replay as R3  # noqa: E402
import p114_spec as SP  # noqa: E402

DATA = ('BASE', 'PC', 'te', 'GL_SCORES', 'ICE_SCORES', 'ENG')


# ---------------------------------------------------------------- 名前空間
def _union(dst, src):
    n = 0
    for m, d in src.items():
        tg = dst.setdefault(m, {})
        if not isinstance(d, dict):
            continue
        for c, v in d.items():
            if tg.get(c) is None and v is not None:
                tg[c] = v; n += 1
    return n


def build_ns0(name):
    import numpy as np
    import pandas as pd
    import p071_replay as R
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    sp = SP.spec(name)
    kw = sp['kw']
    chem, ice_fuse, gl_fuse = R._mods()
    jl = lambda d, p: json.load(open(os.path.join(d, p)))
    NS0 = dict(GL_SCORES=jl(kw, 'gl_work/gl_out.json'), ICE_SCORES=jl(kw, 'ice_work/ice_out.json'), GL_LAM=1.0, BASE_ICE=False,
               GL_PKG='', ICE_PKG='', CLAW_ICE_HEALTH='(p114 files)', CLAW_GL_HEALTH='(p114 files)')
    GL2 = {k: dict(v) for k, v in jl(kw, 'gl_work2/gl_out.json').items()}
    info = dict(add_gl=0, add_ice=0, add_gl2=0)
    for ka in sp['kw_add']:
        info['add_gl'] += _union(NS0['GL_SCORES'], jl(ka, 'gl_work/gl_out.json'))
        info['add_ice'] += _union(NS0['ICE_SCORES'], jl(ka, 'ice_work/ice_out.json'))
        info['add_gl2'] += _union(GL2, jl(ka, 'gl_work2/gl_out.json'))
    if os.environ.get('P114_GL2ADD') == '1':   # §3.4 の 6 の add (p114_gl2add の出力、腕の欠けの和)
        fa = os.path.join(SP.OUT, 'add', name, 'gl2_out.json')
        assert os.path.exists(fa), fa
        info['add_gl2_p114'] = _union(GL2, json.load(open(fa)))
        assert info['add_gl2_p114'] > 0, 'add の点が 0 本 (配線)'
    assert NS0['GL_SCORES'] and NS0['ICE_SCORES'] and GL2, f'{name}: GL・ICE・GL2 のファイルが空'
    BASE = pickle.load(open(os.path.join(SP.OUT, 'base_v5', f'{name}.pkl'), 'rb'))
    te = pd.read_parquet(os.path.join(sp['comp'], 'test.parquet'))
    te['molecule_id'] = te.molecule_id.astype(str)
    mids = list(dict.fromkeys(te.molecule_id))
    assert set(BASE) == set(mids), f'{name}: BASE {len(BASE)} 分子 vs test {len(mids)}'
    assert sum(len(v[0]) for v in BASE.values()) > 0, f'{name}: BASE が全部空'
    NS0['BASE'] = BASE
    NS0['ENG'] = jl(kw, 'eng_lists.json')
    NS0['PC'] = jl(kw, 'pc_lists.json')
    NS0['te'] = te
    od = os.path.join(SP.OUT, 'replay', name)
    NS0.update(LIB_TAU=0.9, REL_TH=653.0493, TOPN=60, ICE_LAM=1.0, ICE_BUDGET=5400, ICE_PC=True,
               SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20], COMP=os.path.join(od, 'comp'), MAN={'families': None}, n_err=0)
    os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
    pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)

    def _form(x):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(x))
        except Exception:
            return x
    PCF = {m: [_form(x) for x in p['pc']] for m, p in NS0['PC'].items() if p and p.get('pc')}
    assert PCF, 'pc の list が 0 分子 (配線)'
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None))
    NS0.update(np=np, math=math, pd=pd, json=json, os=os, sys=sys, gc=__import__('gc'), time=time, chem=chem, ice_fuse=ice_fuse,
               gl_fuse=gl_fuse, torch=torch_stub, _Ch2=Chem, _CMF2=CalcMolFormula, IS_RERUN=True, _sig='p114-replay', dev='cpu', _MI104={})
    SUB = None
    if sp['identity']:
        sub = pd.read_csv(os.path.join(kw, 'submission.csv'))
        SUB = dict(zip(sub.molecule_id.astype(str), sub.smiles.astype(str)))
    return sp, NS0, GL2, PCF, mids, SUB, od, info


# ---------------------------------------------------------------- セル
def raw_cells(sp, od):
    raw = json.load(open(SP.NB_V5))
    cells = [''.join(c['source']) for c in raw['cells'] if c['cell_type'] == 'code']
    kw = sp['kw']
    i12, i15, ifg, i19 = P.one(cells, '# --- CLAW FIX'), P.one(cells, '# [PROP-033 置換 A+p4'), P.one(cells, '# [PROP-060 追加: fraggap'), P.one(cells, '# [PROP-042 置換: cell 19')
    ixf, ir2, ir2h, ipost = P.one(cells, '# [PROP-062 追加 (採点経路)]'), P.one(cells, '# [PROP-068 追加 (採点経路)]'), P.one(cells, '# [PROP-068 追加] rank2 の健全性'), P.one(cells, '# [PROP-026 追加] 採点経路の唯一の改変')
    c12 = cells[i12][cells[i12].index('def gl_of(m):'):].replace("'/kaggle/working/", "'" + kw + '/')
    c15 = cells[i15]
    assert c15.count("'/kaggle/working/p086_agree.json'") == 1
    c15 = c15.replace('/kaggle/working/', kw + '/')
    c19 = cells[i19]
    assert c19.count(P.MI_OLD) == 1
    c19 = c19.replace(P.MI_OLD, P.MI_NEW)
    fgc = cells[ifg]
    assert fgc.count("'/kaggle/working") == 3
    fgc = fgc.replace("'/kaggle/working", "'" + od)
    cxf = cells[ixf].replace("'/kaggle/working/", "'" + od + '/')
    return dict(c12=c12, v4=c15, fg=fgc, c19=c19, xf=cxf, r2=cells[ir2], r2h=cells[ir2h], post=cells[ipost])


def _rep(code, old, new, what):
    assert code.count(old) == 1, (what, old[:70], code.count(old))
    return code.replace(old, new)


C19_FG_IF = "if FRAG_GAP.get(str(mid)) and not gl_of(mid) and not any(v is not None for v in ice.values()):"


def arm_cells(C, cfg):
    """腕の置換 (touch の knob ごとに 1 か所)。返り値 = [(stage, code)]"""
    C = dict(C)
    t = cfg['touch']
    if 'noframe' in t:
        C['v4'] = _rep(C['v4'], "    elif lib_max >= LIB_TAU:\n", "    elif True:   # [p114] -枠\n", 'noframe')
    if 'promo' in t:
        C['v4'] = _rep(C['v4'], "        if ((S is not None and float(S) > S_TAU", "        if False and ((S is not None and float(S) > S_TAU", 'nopromo')
    if 'promote_rel' in t:
        C['v4'] = _rep(C['v4'], "(rel > 143.1243)", f"(rel > {cfg['promote_rel']!r})", 'promote_rel')
    if 'gate' in t:
        C['v4'] = G7.patch_c15(C['v4'], C['c19'], P.MI_NEW, cfg['gate'])
    if 'rrf' in t:
        C['c19'] = _rep(C['c19'], "(e_smis, ALPHA)", "(e_smis if ALPHA else [], ALPHA)", 'norrf')
        C['c19'] = _rep(C['c19'], "ALPHA, KRR = 0.6, 3.0", "ALPHA, KRR = 0.0, 3.0", 'norrf')
    if 'rrf_k' in t or 'rrf_w2' in t:
        C['c19'] = _rep(C['c19'], "ALPHA, KRR = 0.6, 3.0", f"ALPHA, KRR = {cfg['rrf_w2']!r}, {cfg['rrf_k']!r}", 'rrf_kw')
    if 'c19' in t or ('fraggap' in t and cfg['fraggap'] == 0):
        C['c19'] = _rep(C['c19'], C19_FG_IF, "if False and " + C19_FG_IF[3:], 'no fraggap')
    if 'c19' in t:
        C['c19'] = _rep(C['c19'], "            elif ice:\n", "            elif False and ice:\n", 'noc19')
    if 'fraggap' in t and cfg['fraggap'] != 0:
        C['c19'] = _rep(C['c19'], "[FRAG_GAP[str(mid)]], [0.5]", f"[FRAG_GAP[str(mid)]], [{cfg['fraggap']!r}]", 'fraggap')
    if 'gl_lam' in t:
        C['c19'] = _rep(C['c19'], "[ICE_LAM, GL_LAM], top_n=len(fsm))", f"[ICE_LAM, {cfg['gl_lam']!r}], top_n=len(fsm))", 'gl_lam')
    if 'tie' in t:
        C['c19'] = _rep(C['c19'], "order = sorted(sc, key=lambda k: -sc[k])[:n]",
                        f"order = sorted(sc, key=lambda k: (-sc[k], _zlib114.crc32(('{cfg['tie']}|' + repr(k)).encode())))[:n]", 'tie')
        C['c19'] = 'import zlib as _zlib114\n' + C['c19']
    if 'xf' in t:
        C['xf'] = _rep(C['xf'], "    L2 = p62_f2(L, g) if g else L\n", "    L2 = L   # [p114] -XF\n", 'noxf')
    if 'xf_z' in t:
        C['xf'] = _rep(C['xf'], "p62_f2(L, g) if g else L", f"p62_f2(L, g, delta={cfg['xf_z']!r}) if g else L", 'xf_z')
    if 'r2' in t:
        C['r2'] = _rep(C['r2'], "    if _out is None:\n        _o68.append", "    _out = None   # [p114] -r2\n    if _out is None:\n        _o68.append", 'nor2')
    return [(k, C[k]) for k in ('c12', 'v4', 'fg', 'c19', 'xf', 'r2', 'r2h', 'post')]


# ---------------------------------------------------------------- 腕を 1 本
def _keyseq(kk, lst, n=25):
    from collections import Counter
    C, K, tc = kk['C'], kk['K'], kk['tc']
    cnt = Counter(C.get(s, ('?', s)) for s in lst)
    seen, out = set(), []
    for s in lst:
        k = K.get(s) if (C.get(s) == tc or cnt[C.get(s, ('?', s))] > 1) else None
        k = k or ('~' + s)
        if k in seen:
            continue
        seen.add(k); out.append(k)
        if len(out) == n:
            break
    return zlib.crc32('|'.join(out).encode())


def run_arm(arm, NS0, C, GL2, PCF, wd, mids, keys):
    import pandas as pd
    cfg = SP.parse(arm)
    cells = arm_cells(C, cfg)
    ns = dict(NS0)
    for k in DATA:
        ns[k] = copy.deepcopy(NS0[k])
    ns['LIB_TAU'], ns['REL_TH'] = cfg['lib_tau'], cfg['agg_rel']
    n_pf = 0
    for m, p in ns['PC'].items():
        if m in PCF and m in ns['BASE'] and ns['BASE'][m][2] < ns['LIB_TAU']:
            p['pc_form'] = PCF[m]; n_pf += 1
    assert n_pf > 0, 'pc_form を足した分子が 0 (配線)'
    ns.update(ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0), gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
    # 被覆の数え (c19 の rerank の入力の群と XF の GL2)
    stage = ['']
    miss_mol, MISS, gl2_miss = set(), dict(ice_cand=0, ice_missing=0, gl_cand=0, gl_missing=0), set()
    NEED = dict(ice={}, gl={}, gl2={})   # 欠けた (分子, 候補) を add 用に記録 (§3.4 の 6)
    cnt = P._miss_counter(MISS)
    _rm0, _ir0 = NS0['gl_fuse'].rerank_multi, NS0['ice_fuse'].rerank

    def _cnt(kind, smis, keys_, forms, d, top_n):
        if stage[0] != 'c19' or not isinstance(d, dict) or not any(R3._fin(v) for v in d.values()):
            return   # 有限の点が 1 つも無い dict (fraggap の分子の ICE の殻など) は「点の無い分子」で欠けに数えない
        b = MISS[kind + '_missing']
        cnt(kind, smis, keys_, forms, d, top_n)
        if MISS[kind + '_missing'] > b:
            mid_ = str(ns.get('mid'))
            miss_mol.add(mid_)
            mm = min(int(top_n), len(smis)); g = {}
            for i in range(mm):
                g.setdefault(forms[i], []).append(i)
            for idx in g.values():
                if len(idx) >= 2:
                    for i in idx:
                        if d.get(smis[i]) is None and (keys_ is None or d.get(keys_[i]) is None):
                            NEED[kind].setdefault(mid_, set()).add(smis[i])

    def rerank_multi(smis, keys_, scs, forms, dicts, lams, top_n=60, **kw):
        for j, d in enumerate(dicts):
            _cnt('ice' if j == 0 else 'gl', smis, keys_, forms, d, top_n)
        return _rm0(smis, keys_, scs, forms, dicts, lams, top_n=top_n, **kw)

    def ice_rerank(smis, keys_, scs, forms, d, lam=0.5, top_n=60, **kw):
        _cnt('ice', smis, keys_, forms, d, top_n)
        return _ir0(smis, keys_, scs, forms, d, lam=lam, top_n=top_n, **kw)

    def fake_run_gl(pkg_dir, items, workdir='', **kw):
        o = {}
        for it in items:
            m, cs = it['mid'], list(it['cands'])
            sv = GL2.get(m) or {}
            if any(sv.get(c) is None for c in cs):
                gl2_miss.add(str(m))
                NEED['gl2'].setdefault(str(m), set()).update(c for c in cs if sv.get(c) is None)
            o[m] = {c: sv.get(c) for c in cs}
        return o
    gl_mod = types.SimpleNamespace(**{k: getattr(NS0['gl_fuse'], k) for k in dir(NS0['gl_fuse']) if not k.startswith('__')})
    gl_mod.rerank_multi, gl_mod.run_gl = rerank_multi, fake_run_gl
    ice_mod = types.SimpleNamespace(**{k: getattr(NS0['ice_fuse'], k) for k in dir(NS0['ice_fuse']) if not k.startswith('__')})
    ice_mod.rerank = ice_rerank
    ns.update(gl_fuse=gl_mod, ice_fuse=ice_mod, __name__='__main__', T0=time.time())
    if os.path.exists(wd):
        shutil.rmtree(wd)
    os.makedirs(wd)
    cwd = os.getcwd(); os.chdir(wd)
    log = io.StringIO(); L = {}
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(log):
            for st, code in cells:
                stage[0] = st
                exec(compile(code, f'{arm}:{st}', 'exec'), ns)
                if st in ('v4', 'c19', 'xf', 'r2h'):
                    L[st] = R3.read_lists('submission.csv')
                if st == 'post':
                    s = pd.read_csv('submission.csv')
                    L['post_str'] = dict(zip(s.molecule_id.astype(str), s.smiles.astype(str)))
    finally:
        os.chdir(cwd)
    lg = log.getvalue()
    assert 'fused ICE rerank failed' not in lg and 'gl rerank failed' not in lg, f'{arm}: except\n{lg[-2000:]}'
    assert '[p068] HEALTH_OK' in lg, f'{arm}: rank2 の健全性が通らない\n{lg[-1500:]}'
    rows = []
    for m in mids:
        kk = keys[m]
        r = {st: R3.rank_of(kk, L[st][m]) for st in ('v4', 'c19', 'xf', 'r2h')}
        top = L['r2h'][m][0] if L['r2h'][m] else ''
        rows.append((arm, m, r['v4'], r['c19'], r['xf'], r['r2h'], top, _keyseq(kk, L['r2h'][m]), m in miss_mol, m in gl2_miss))
    meta = dict(arm=arm, n_c19_fail=int(ns['N_C19_FAIL']), xf=dict(ns['P62']), r2=dict(ns['P68']), miss=MISS, n_miss_mol=len(miss_mol),
                n_gl2_miss=len(gl2_miss), need={k: {m: sorted(v) for m, v in d.items()} for k, d in NEED.items()}, secs=round(time.time() - t0, 1), n_pc_form=n_pf, g107=dict(ns.get('_G107') or {}))
    return rows, L, meta, lg


_PRE = {}


def _mi_one(s):
    return _PRE['metric_identity'](s), _PRE['chem'].score_key(s)


def prefill_mi(C, NS0, keys, workers):
    """metric_identity の memo を universe の文字列で先に埋める (c19 の定義そのものを fork の pool で。値は lru_cache 版と同じ)"""
    import multiprocessing as mp
    _PRE.clear(); _PRE['_MI104'] = {}
    exec(G7.mi_prelude(C['c19'], P.MI_NEW), _PRE)
    chem = NS0['chem']
    _PRE['chem'] = chem
    strs = sorted({s for m in keys for s in keys[m]['C']} - set(NS0['_MI104']))
    with mp.get_context('fork').Pool(workers) as pool:
        vals = pool.map(_mi_one, strs, chunksize=64)
    NS0['_MI104'].update(zip(strs, [v[0] for v in vals]))
    SK = dict(zip(strs, [v[1] for v in vals]))
    c2 = types.SimpleNamespace(**{k: getattr(chem, k) for k in dir(chem) if not k.startswith('__')})
    c2.score_key = lambda x: SK[x] if x in SK else chem.score_key(x)   # chem.score_key (lru_cache) と同じ値の memo
    NS0['chem'] = c2
    return len(strs)


COLS = ['arm', 'molecule_id', 'r_v4', 'r_c19', 'r_xf', 'r_post', 'top1', 'kseq', 'miss_c19', 'miss_gl2']


def worker(k, arms, NS0, C, GL2, PCF, od, mids, keys):
    rows, metas = [], []
    for j, arm in enumerate(arms + ['base']):
        rw, _, meta, _ = run_arm(arm, NS0, C, GL2, PCF, os.path.join(od, f'w{k:02d}'), mids, keys)
        if j == len(arms):
            meta['arm'] = 'base_end'
            rw = [('base_end',) + r[1:] for r in rw]
        rows += rw; metas.append(meta)
    pickle.dump(dict(rows=rows, metas=metas), open(os.path.join(od, f'part_{k:02d}.pkl'), 'wb'))


def main():
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--arms', default='id', help="'id' = base + ID_ARMS / 'all' = p114_spec.ALL_ARMS / 'a,b,..'")
    ap.add_argument('--workers', type=int, default=int(os.environ.get('CASMI_MAX_WORKERS', '8')))
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    name = a.spec
    sp, NS0, GL2, PCF, mids, SUB, od, info = build_ns0(name)
    od_run = os.path.join(od, a.tag)
    os.makedirs(od_run, exist_ok=True)
    assert not os.path.exists(os.path.join(od_run, 'rows.parquet')), f'{od_run} に出力が既にある'
    keys = pickle.load(open(os.path.join(SP.OUT, 'keys', f'{name}.pkl'), 'rb'))
    assert all(m in keys for m in mids), f'{name}: keys に無い分子'
    C = raw_cells(sp, od_run)
    for k in ('BASE', 'PC', 'te'):
        assert k in NS0
    t0 = time.time()
    info['n_mi_prefill'] = prefill_mi(C, NS0, keys, a.workers)
    print(f'[p114 replay] {name} metric_identity の memo {info["n_mi_prefill"]} 本 ({time.time() - t0:.0f}s)', flush=True)
    # base を主プロセスで (identity)
    rows_b, Lb, meta_b, lgb = run_arm('base', NS0, C, GL2, PCF, os.path.join(od_run, 'w_base'), mids, keys)
    open(os.path.join(od_run, 'exec_base.log'), 'w').write(lgb)
    e1 = {m: R3.rank_of(keys[m], [x for x in NS0['BASE'][m][0][:25] if x]) for m in mids}
    idn = None
    if SUB is not None:
        diff = [m for m in mids if Lb['post_str'][m] != SUB[m]]
        idn = dict(n_diff=len(diff), diff=diff[:20])
        print(f'[p114 replay] {name} base identity: post の文字列が submission.csv と違う分子 {len(diff)} / {len(mids)} ({time.time() - t0:.0f}s)', flush=True)
        if diff:
            json.dump(dict(spec=name, identity=idn, info=info), open(os.path.join(od_run, 'meta.json'), 'w'), indent=1)
            raise SystemExit(f'identity が通らない: {len(diff)} 分子 (例 {diff[:3]})')
    arms = SP.ID_ARMS if a.arms == 'id' else [x for x in SP.ALL_ARMS if x != 'base'] if a.arms == 'all' else a.arms.split(',')
    for x in arms:
        arm_cells(C, SP.parse(x))   # 置換の場所を fork の前に全部検査
    nw = max(1, min(a.workers, len(arms)))
    chunks = [arms[i::nw] for i in range(nw)]
    pids = []
    for k, ch in enumerate(chunks):
        pid = os.fork()
        if pid == 0:
            code = 0
            try:
                worker(k, ch, NS0, C, GL2, PCF, od_run, mids, keys)
            except BaseException:
                import traceback
                open(os.path.join(od_run, f'fail_{k:02d}.txt'), 'w').write(traceback.format_exc())
                code = 1
            os._exit(code)
        pids.append(pid)
    bad = sum(int(os.waitpid(pid, 0)[1] != 0) for pid in pids)
    assert bad == 0, f'worker {bad} 本が落ちた ({od_run}/fail_*.txt)'
    rows, metas = list(rows_b), [meta_b]
    for k in range(nw):
        d = pickle.load(open(os.path.join(od_run, f'part_{k:02d}.pkl'), 'rb'))
        rows += d['rows']; metas += d['metas']
    R = pd.DataFrame(rows, columns=COLS)
    R['r_e1'] = R.molecule_id.map(e1)
    B = R[R.arm == 'base'].set_index('molecule_id')
    chk = {}
    for arm in SP.ID_ARMS + ['base_end']:
        Xa = R[R.arm == arm]
        if not len(Xa):
            continue
        cons = bool((Xa.groupby('molecule_id')[['r_post', 'kseq']].nunique() == 1).all().all())
        X = Xa.drop_duplicates('molecule_id').set_index('molecule_id')
        chk[arm] = dict(n_diff_post=int((X.r_post != B.r_post.reindex(X.index)).sum()), n_diff_kseq=int((X.kseq != B.kseq.reindex(X.index)).sum()),
                        consistent=cons)
    R = R[R.arm != 'base_end']
    R.to_parquet(os.path.join(od_run, 'rows.parquet'), index=False)
    meta = dict(spec=name, sp=sp, n_mol=len(mids), identity=idn, info=info, check=chk, n_arms=len(arms), metas=metas,
                secs_arm_mean=round(sum(m['secs'] for m in metas) / len(metas), 1), secs_total=round(time.time() - t0, 1))
    json.dump(meta, open(os.path.join(od_run, 'meta.json'), 'w'), indent=1, default=str)
    for k in range(nw):
        os.remove(os.path.join(od_run, f'part_{k:02d}.pkl'))
    bad_id = {k: v for k, v in chk.items() if v['n_diff_post'] or v['n_diff_kseq'] or not v['consistent']}
    print(f'[p114 replay] {name} CHECK {json.dumps(chk)} base miss_c19 {meta_b["n_miss_mol"]} gl2 {meta_b["n_gl2_miss"]}', flush=True)
    assert not bad_id, f'identity の腕が base と違う: {bad_id}'
    print(f'[p114 replay] {name} ALL DONE', flush=True)


if __name__ == '__main__':
    main()
