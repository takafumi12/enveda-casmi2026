"""PROP-113 段 0: δ′ v4 の提出 NB の下流 (cell 12 の gl_of 以降 → v4 → fraggap → c19 → XF → rank2 → 健全性 → stereo 除去) を CPU で再生し、
c19 に XS (λ × z(XS)) を分岐ごとに足す腕を作る (.venv_fwd、rdkit 2025.3.6)。XS は作らない (段 0): 合成 XS (正解に N(μ,1)、他に N(0,1)) と
identity の腕 (lam0・const) だけ。scripts/p104_replay.run_arm の型 (セルの置き換えは同じ) で、違いは:
  - 入力: spec (scripts/p113_common.spec)。'files' は capture の無い run (PROP-111 judge の MM2-A) を保存のファイルから組み立てる
  - 前段 (c12・v4・fg) は 1 回だけ走らせ、fork した worker が腕ごとに c19 以降を走らせる (腕の間で名前空間を共有しない: dict のコピー)
  - c19 の置き換え (各 assert で 1 か所): GL の分岐の rerank_multi・GL の無い ICE の分岐・fraggap の分岐に XS の dict と λ を足し、
    どの点も無い分子 (ICE の dict が空で fraggap の分岐でない) には XS だけの rerank_multi を足す。腕 base は XS を足さない (元のコードと同じ演算)
  - 腕ごとに c19 の後と rank2 の健全性の後 (stereo 除去の直前) の list の正解の順位 (公式 key、p113_keys の表、p085_score.Ranker と同じ規則) を記録
identity: base の post の文字列 = その run の submission.csv (全分子)。lam0・const の順位 = base (全分子)。
(lam0・const の列は XS.active で rerank_multi に渡さない: 渡すと tie_eps の丸めが掛かり同点の割り方が変わる。検査するのは c19 の置き換え・分岐の経路)worker の最後に base をもう一度
(base_end、腕の間の漏れの検査)。合成 XS の被覆 (c19 の群の候補のうち XS の値がある割合、key でも引く) ≥ 0.95 を assert。
出力: data/processed/p113/replay/<spec>/{ranks.parquet, c19rec.pkl, meta.json, exec_*.log}
usage: CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p113_replay.py --spec mm2a_0 --arms id|map|<a,b,..> --workers 16
"""
import argparse, contextlib, copy, io, json, math, os, pickle, shutil, sys, time, types, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p104_replay as P  # noqa: E402
import p113_common as CM  # noqa: E402

ID_ARMS = ['base', 'lam0', 'const']


# ---------------------------------------------------------------- 名前空間の組み立て
def build_ns0(name):
    import numpy as np
    import pandas as pd
    import p071_replay as R
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    sp = CM.spec(name)
    P.T0 = sp['root']
    panel = sp['panel']
    kw = os.path.join(sp['root'], panel, 'kroot/kaggle/working')
    chem, ice_fuse, gl_fuse = R._mods()
    if sp['mode'] == 'cap':
        C = P.cap(panel, 12)
        NS0 = {k: v for k, v in C.items() if not isinstance(v, (P._Stub, types.ModuleType))}
        GL2 = {k: dict(v) for k, v in (P.cap(panel, 26).get('GL2_SCORES') or {}).items()}
    else:
        jl = lambda p: json.load(open(os.path.join(kw, p)))
        NS0 = dict(GL_SCORES=jl('gl_work/gl_out.json'), ICE_SCORES=jl('ice_work/ice_out.json'), GL_LAM=1.0, BASE_ICE=False,
                   GL_PKG='', ICE_PKG='', CLAW_ICE_HEALTH='(p113 files)', CLAW_GL_HEALTH='(p113 files)')
        GL2 = {k: dict(v) for k, v in jl('gl_work2/gl_out.json').items()}
        assert NS0['GL_SCORES'] and NS0['ICE_SCORES'] and GL2, f'{name}: GL・ICE・GL2 のファイルが空'
    if sp['mode'] == 'files' and name.startswith('mm2a'):
        d = pickle.load(open(CM.FEATS_MM2A, 'rb'))
        BASE = {str(m): (list(v['smis']), list(v['keys']), float(v['lib_max']), [float(x) for x in v['scs']], list(v['forms'])) for m, v in d['BASE'].items()}
    else:
        with open(sp['base10'], 'rb') as f:
            BASE = P._U(f).load()['names']['BASE']
    te = pd.read_parquet(os.path.join(sp['comp'], 'test.parquet'))
    te['molecule_id'] = te.molecule_id.astype(str)
    if sp['mids'] == 'pep_free':
        I6 = pd.read_parquet(os.path.join(CM.PR, 'p103/s3/i6_per_molecule.parquet'))
        keep = set(I6[(I6.panel == panel) & ~I6.pep.astype(bool)].molecule_id.astype(str))
        assert len(keep) == 32
        te = te[te.molecule_id.isin(keep)].reset_index(drop=True)
    mids = list(dict.fromkeys(te.molecule_id))
    BASE = {m: v for m, v in BASE.items() if str(m) in set(mids)}
    assert len(BASE) == len(mids), f'{name}: BASE {len(BASE)} 分子 vs test {len(mids)}'
    NS0['BASE'] = BASE
    NS0['ENG'] = json.load(open(os.path.join(kw, 'eng_lists.json')))
    NS0['PC'] = json.load(open(os.path.join(kw, 'pc_lists.json')))
    NS0['te'] = te
    od = os.path.join(CM.OUT, 'replay', name)
    NS0.update(LIB_TAU=0.9, REL_TH=653.0493, TOPN=60, ICE_LAM=1.0, ICE_BUDGET=5400, ICE_PC=True,
               SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20], COMP=os.path.join(od, 'comp'), MAN={'families': None}, n_err=0)
    os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
    pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)

    def _form(x):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(x))
        except Exception:
            return x
    n_pf = 0
    for m, p in NS0['PC'].items():
        if p and p.get('pc') and m in NS0['BASE'] and NS0['BASE'][m][2] < NS0['LIB_TAU']:
            p['pc_form'] = [_form(x) for x in p['pc']]; n_pf += 1
    assert n_pf > 0, 'pc_form を足した分子が 0 (配線)'
    NS0.update(ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0), gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
    n_add = 0
    for p in sp['gl2add']:
        for m, dd in json.load(open(p)).items():
            tg = GL2.setdefault(m, {})
            for c, v in dd.items():
                if c not in tg:
                    tg[c] = v; n_add += 1
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None))
    NS0.update(np=np, math=math, pd=pd, json=json, os=os, sys=sys, gc=__import__('gc'), time=time, chem=chem, ice_fuse=ice_fuse,
               gl_fuse=gl_fuse, torch=torch_stub, _Ch2=Chem, _CMF2=CalcMolFormula, IS_RERUN=True, _sig='p113-replay', dev='cpu')
    sub = pd.read_csv(os.path.join(kw, 'submission.csv'))
    SUB = dict(zip(sub.molecule_id.astype(str), sub.smiles.astype(str)))
    return sp, NS0, GL2, mids, SUB, od, dict(gl2_add=n_add)


# ---------------------------------------------------------------- セル
C19_ICE = "o = ice_fuse.rerank(fsm, fk, fsc, [_form2(x) for x in fsm], (ice if (CELL19_ICE or not gl_of(mid)) else {}), lam=ICE_LAM, top_n=len(fsm))"
C19_ICE_NEW = ("o = (gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [ice] + _xs_d('ice', mid, fsm, fk, ice), [ICE_LAM] + _xs_l('ice', mid, ice), "
               "top_n=len(fsm)) if (not gl_of(mid) and _xs_on('ice', mid, ice)) else " + C19_ICE[4:] + ")")
C19_GL = "[(ice if (CELL19_ICE or _n1_first(mid)) else {}), _g], [ICE_LAM, GL_LAM], top_n=len(fsm))"
C19_GL_NEW = "[(ice if (CELL19_ICE or _n1_first(mid)) else {}), _g] + _xs_d('gl', mid, fsm, fk, ice), [ICE_LAM, GL_LAM] + _xs_l('gl', mid, ice), top_n=len(fsm))"
C19_FG = "[FRAG_GAP[str(mid)]], [0.5], top_n=len(fsm))"
C19_FG_NEW = "[FRAG_GAP[str(mid)]] + _xs_d('fg', mid, fsm, fk, ice), [0.5] + _xs_l('fg', mid, ice), top_n=len(fsm))"
C19_F2 = "            fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'])\n"
C19_CH = "            changed += int(bool(vs) and fsm[:1] != vs[:1])\n"
C19_NONE = ("            if not ice and not (FRAG_GAP.get(str(mid)) and not gl_of(mid)) and _xs_on('none', mid, ice):   # [p113] どの点も無い分子は XS だけ\n"
            "                fsm = [fsm[i] for i in gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], _xs_d('none', mid, fsm, fk, ice), "
            "_xs_l('none', mid, ice), top_n=len(fsm))]\n"
            "            _xs_rec(mid, _xs_in, fsm, ice)\n")


def cells_for(sp, od):
    raw = json.load(open(P.NB))
    cells = [''.join(c['source']) for c in raw['cells'] if c['cell_type'] == 'code']
    panel = sp['panel']
    kw = os.path.join(sp['root'], panel, 'kroot/kaggle/working')
    i12, i15, ifg, i19 = P.one(cells, '# --- CLAW FIX'), P.one(cells, '# [PROP-033 置換 A+p4'), P.one(cells, '# [PROP-060 追加: fraggap'), P.one(cells, '# [PROP-042 置換: cell 19')
    ixf, ir2, ir2h, ipost = P.one(cells, '# [PROP-062 追加 (採点経路)]'), P.one(cells, '# [PROP-068 追加 (採点経路)]'), P.one(cells, '# [PROP-068 追加] rank2 の健全性'), P.one(cells, '# [PROP-026 追加] 採点経路の唯一の改変')
    c12 = cells[i12][cells[i12].index('def gl_of(m):'):].replace("'/kaggle/working/", "'" + kw + '/')
    c15 = cells[i15]
    assert c15.count("'/kaggle/working/p086_agree.json'") == 1
    c15 = c15.replace('/kaggle/working/', kw + '/')
    c19 = cells[i19]
    for old, new in ((P.MI_OLD, P.MI_NEW), (C19_ICE, C19_ICE_NEW), (C19_GL, C19_GL_NEW), (C19_FG, C19_FG_NEW),
                     (C19_F2, C19_F2 + '            _xs_in = list(fsm)\n'), (C19_CH, C19_NONE + C19_CH)):
        assert c19.count(old) == 1, ('c19 の置き換えの場所', old[:60], c19.count(old))
        c19 = c19.replace(old, new)
    fgc = cells[ifg]
    assert fgc.count("'/kaggle/working") == 3
    fgc = fgc.replace("'/kaggle/working", "'" + od)
    cxf = cells[ixf].replace("'/kaggle/working/", "'" + od + '/')
    pre = [('c12', c12), ('v4', c15), ('fg', fgc)]
    post = [('c19', c19), ('xf', cxf), ('r2', cells[ir2]), ('r2h', cells[ir2h]), ('post', cells[ipost])]
    return pre, post


def wrap_mods(NS0, GL2):
    gl2_log = []

    def fake_run_gl(pkg_dir, items, workdir='', **kw):
        o = {}
        for it in items:
            m, cs = it['mid'], list(it['cands'])
            sv = GL2.get(m) or {}
            gl2_log.append(dict(molecule_id=m, n_missing=sum(c not in sv for c in cs)))
            o[m] = {c: sv.get(c) for c in cs}
        return o
    gl_mod = types.SimpleNamespace(**{k: getattr(NS0['gl_fuse'], k) for k in dir(NS0['gl_fuse']) if not k.startswith('__')})
    gl_mod.run_gl = fake_run_gl
    return gl_mod, gl2_log


# ---------------------------------------------------------------- XS と順位
class XS:
    """腕ごとの XS の設定と c19 の記録。ns に _xs_on・_xs_d・_xs_l・_xs_rec を入れる"""

    def __init__(self, keys, side=None):
        self.keys, self.side, self.cfg, self.rec, self.cov = keys, side or {}, dict(mode='off'), {}, [0, 0]
        self.ns = None

    def site(self, s, mid, ice):
        if s == 'ice' and not any(_fin(v) for v in (ice or {}).values()):
            return 'none'
        return s

    def on(self, s, mid, ice):
        c = self.cfg
        return c['mode'] != 'off' and self.site(s, mid, ice) in c['br']

    def d(self, s, mid, fsm, fk, ice):
        if not self.on(s, mid, ice):
            return []
        import numpy as np
        c, mid = self.cfg, str(mid)
        if c['mode'] == 'const':
            x = {q: 1.0 for q in fsm}
        else:
            kk = self.keys[mid]
            side = self.side.get(mid, 'gain')
            mu = CM.mu_of(c['a_g'] if side == 'gain' else c['a_h'])
            rng = np.random.default_rng([c['r'], zlib.crc32(mid.encode())])
            v = rng.standard_normal(len(fsm))
            x = {}
            for i, q in enumerate(fsm):
                assert q in kk['C'], f'{mid}: c19 の候補 {q[:40]} が keys の universe に無い'
                x.setdefault(q, float(v[i] + (mu if kk['K'].get(q) == kk['tk'] and kk['tk'] is not None else 0.0)))
        # 被覆 (c19 の群 = 同じ式が 2 本以上の候補のうち XS の値があるもの、文字列か key で引く)
        forms = [self.ns['_form2'](q) for q in fsm]
        cnt = {}
        for f in forms:
            cnt[f] = cnt.get(f, 0) + 1
        ing = [i for i, f in enumerate(forms) if cnt[f] >= 2]
        hit = sum((fsm[i] in x) or (fk is not None and fk[i] in x) for i in ing)
        self.cov[0] += hit; self.cov[1] += len(ing)
        return [x] if self.active() else []

    def active(self):
        """λ 0 か定数の XS は「XS が無い」と同じに扱う (列を rerank_multi に渡さない)。rerank_multi は寄与する点が 2 本以上の群で
        融合の値を tie_eps (1e-9) の格子に丸める (n_act ≥ 2) ので、重み 0 / z 0 の列でも渡すと同点 (例: 2 本の群で ranker と GL が
        逆向き ±0.707 − 0.707 ≈ 0) の割り方が浮動小数の雑音から安定順に変わる (mm2a_1 の M2A_00823 で 3 位 → 1 位、10-30)。
        λ > 0 の連続値の XS (合成・本物) では結果は変わらない"""
        c = self.cfg
        return c['mode'] == 'synth' and c['lam'] != 0

    def l(self, s, mid, ice):
        return [self.cfg['lam']] if (self.on(s, mid, ice) and self.active()) else []

    def record(self, mid, fin, fout, ice):
        ns = self.ns
        icef = any(_fin(v) for v in (ice or {}).values())
        if ns['FRAG_GAP'].get(str(mid)) and not ns['gl_of'](mid) and not any(v is not None for v in (ice or {}).values()):
            br = 'fg'
        elif ice:
            br = 'gl' if ns['gl_of'](mid) else ('ice' if icef else 'none')
        else:
            br = 'none'
        self.rec[str(mid)] = (list(fin), list(fout), br)

    def install(self, ns):
        self.ns = ns
        ns.update(_xs_on=self.on, _xs_d=self.d, _xs_l=self.l, _xs_rec=self.record)


def _fin(v):
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def rank_of(kk, lst, n=25):
    """p085_score.Ranker.rank と同じ規則 (正解と組成が同じか list の中で組成が重なる文字列だけ key、None は飛ばす)"""
    from collections import Counter
    C, K, tk, tc = kk['C'], kk['K'], kk['tk'], kk['tc']
    cnt = Counter(C.get(s, ('?', s)) for s in lst)
    seen, out = set(), []
    for s in lst:
        assert s in C, f'list の文字列 {s[:40]} が keys の universe に無い'
        if C[s] == tc or cnt[C[s]] > 1:
            assert s in K, s
            k = K[s]
        else:
            k = '~' + s
        if k is None or k in seen:
            continue
        seen.add(k); out.append(k)
        if len(out) == n:
            break
    return out.index(tk) + 1 if tk in out else 0


def read_lists(f):
    import pandas as pd
    s = pd.read_csv(f)
    return {str(m): [x for x in str(v).split(';') if x and x != 'CCO'] for m, v in zip(s.molecule_id, s.smiles)}


# ---------------------------------------------------------------- 腕
def run_suffix(arm, ns0, post_cells, xs, wd, mids, keys, gl2_log):
    import pandas as pd
    xs.cfg = CM.parse_arm(arm)
    xs.rec = {}
    ns = dict(ns0)
    xs.install(ns)
    shutil.copy(os.path.join(wd, '..', 'v4_fg.csv'), os.path.join(wd, 'submission.csv'))
    cwd = os.getcwd(); os.chdir(wd)
    log = io.StringIO(); out = {}
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(log):
            for st, code in post_cells:
                exec(compile(code, f'{arm}:{st}', 'exec'), ns)
                if st in ('c19', 'r2h'):
                    out[st] = read_lists('submission.csv')
                if st == 'post':
                    out['post_str'] = dict(zip(*[pd.read_csv('submission.csv')[c].astype(str) for c in ('molecule_id', 'smiles')]))
    finally:
        os.chdir(cwd)
    L = log.getvalue()
    assert 'fused ICE rerank failed' not in L and 'gl rerank failed' not in L, f'{arm}: except\n{L[-2000:]}'
    assert '[p068] HEALTH_OK' in L, f'{arm}: rank2 の健全性が通らない'
    rk = {st: {m: rank_of(keys[m], out[st][m]) for m in mids} for st in ('c19', 'r2h')}
    meta = dict(arm=arm, n_c19_fail=int(ns['N_C19_FAIL']), xf=dict(ns['P62']), r2=dict(ns['P68']), secs=round(time.time() - t0, 1))
    return rk, out, meta, L


def worker(k, arms, ns0, post_cells, xs, od, mids, keys, gl2_log, q):
    wd = os.path.join(od, f'w{k:02d}')
    os.makedirs(wd, exist_ok=True)
    rows, metas = [], []
    for arm in arms + ['base']:
        rk, out, meta, L = run_suffix(arm, ns0, post_cells, xs, wd, mids, keys, gl2_log)
        nm = arm if len(metas) < len(arms) else 'base_end'
        meta['arm'] = nm
        meta['xs_cov'] = list(xs.cov); xs.cov[:] = [0, 0]
        rows += [(nm, m, rk['c19'][m], rk['r2h'][m]) for m in mids]
        metas.append(meta)
    with open(os.path.join(od, f'part_{k:02d}.pkl'), 'wb') as f:
        pickle.dump(dict(rows=rows, metas=metas), f)


def main():
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--arms', default='id', help="'id' = base,lam0,const / 'map' = 合成の格子 (p113_common.map_arms) / 'a,b,..'")
    ap.add_argument('--workers', type=int, default=int(os.environ.get('CASMI_MAX_WORKERS', '8')))
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    name = a.spec
    sp, NS0, GL2, mids, SUB, od, info = build_ns0(name)
    od_run = os.path.join(od, a.tag or a.arms if a.arms in ('id', 'map') else a.tag or 'custom')
    os.makedirs(od_run, exist_ok=True)
    assert not os.path.exists(os.path.join(od_run, 'ranks.parquet')), f'{od_run} に出力が既にある'
    keys = pickle.load(open(os.path.join(CM.OUT, 'keys', f'{name.rstrip("f") if name.endswith("400f") else name}.pkl'), 'rb'))
    assert all(m in keys for m in mids), f'{name}: keys に無い分子'
    pre, post_cells = cells_for(sp, od_run)
    gl_mod, gl2_log = wrap_mods(NS0, GL2)
    # 前段 (c12・v4・fg) を 1 回
    t0 = time.time()
    ns = dict(NS0)
    for k in ('BASE', 'PC', 'te'):
        ns[k] = copy.deepcopy(NS0[k])
    ns.update(gl_fuse=gl_mod, _MI104={}, __name__='__main__', T0=time.time())
    log = io.StringIO()
    cwd = os.getcwd(); os.chdir(od_run)
    try:
        with contextlib.redirect_stdout(log):
            for st, code in pre:
                exec(compile(code, f'{name}:pre:{st}', 'exec'), ns)
    finally:
        os.chdir(cwd)
    open(os.path.join(od_run, 'exec_pre.log'), 'w').write(log.getvalue())
    assert 'FRAG FAILED' not in log.getvalue(), 'fraggap が落ちた'
    shutil.copy(os.path.join(od_run, 'submission.csv'), os.path.join(od_run, 'v4_fg.csv'))
    secs_pre = round(time.time() - t0, 1)
    print(f'[p113 replay] {name} 前段 {secs_pre}s', flush=True)
    # base を主プロセスで (identity と c19 の記録 → 正解の群の側)
    xs = XS(keys)
    wd0 = os.path.join(od_run, 'w_base'); os.makedirs(wd0, exist_ok=True)
    rk, out, meta_b, Lb = run_suffix('base', ns, post_cells, xs, wd0, mids, keys, gl2_log)
    open(os.path.join(od_run, 'exec_base.log'), 'w').write(Lb)
    diff = [m for m in mids if out['post_str'][m] != SUB[m]]
    rec = dict(xs.rec)
    side = {}
    for m, (fin, fout, br) in rec.items():
        kk = keys[m]
        tpos = [i for i, q in enumerate(fout) if kk['K'].get(q) == kk['tk'] and kk['tk'] is not None]
        if not tpos:
            side[m] = 'na'; continue
        f = xs.ns['_form2'](fout[tpos[0]])
        grp = [i for i, q in enumerate(fout) if xs.ns['_form2'](q) == f]
        side[m] = 'na' if len(grp) < 2 else ('harm' if grp[0] == tpos[0] else 'gain')
    pickle.dump(dict(rec=rec, side=side), open(os.path.join(od_run, 'c19rec.pkl'), 'wb'))
    print(f'[p113 replay] {name} base identity: post の文字列が submission.csv と違う分子 {len(diff)} / {len(mids)}', flush=True)
    if diff:
        json.dump(dict(spec=name, identity=False, diff=diff[:50], n_diff=len(diff)), open(os.path.join(od_run, 'meta.json'), 'w'), indent=1)
        raise SystemExit(f'identity が通らない: {len(diff)} 分子 (例 {diff[:3]})')
    xs.side = side
    arms = ID_ARMS[1:] if a.arms == 'id' else (ID_ARMS[1:] + CM.map_arms()) if a.arms == 'map' else a.arms.split(',')
    nw = max(1, min(a.workers, len(arms)))
    chunks = [arms[i::nw] for i in range(nw)]
    pids = []
    for k, ch in enumerate(chunks):
        pid = os.fork()
        if pid == 0:
            code = 0
            try:
                worker(k, ch, ns, post_cells, xs, od_run, mids, keys, gl2_log, None)
            except BaseException as ex:
                import traceback
                open(os.path.join(od_run, f'fail_{k:02d}.txt'), 'w').write(traceback.format_exc())
                code = 1
            os._exit(code)
        pids.append(pid)
    bad = 0
    for pid in pids:
        _, st = os.waitpid(pid, 0)
        bad += int(st != 0)
    assert bad == 0, f'worker {bad} 本が落ちた ({od_run}/fail_*.txt)'
    rows = [('base', m, rk['c19'][m], rk['r2h'][m]) for m in mids]
    metas = [dict(meta_b, xs_cov=[0, 0])]
    for k in range(nw):
        d = pickle.load(open(os.path.join(od_run, f'part_{k:02d}.pkl'), 'rb'))
        rows += d['rows']; metas += d['metas']
    R = pd.DataFrame(rows, columns=['arm', 'molecule_id', 'r_c19', 'r_post'])
    # identity の腕と base_end
    B = R[R.arm == 'base'].set_index('molecule_id')
    chk = {}
    for arm in ('lam0', 'const', 'base_end'):
        X = R[R.arm == arm]
        if len(X):
            X = X.drop_duplicates('molecule_id').set_index('molecule_id')   # base_end は worker の数だけある (全部同じはず)
            Xa = R[R.arm == arm]
            same = all((Xa.groupby('molecule_id')[c].nunique() == 1).all() for c in ('r_c19', 'r_post'))
            chk[arm] = dict(n_diff_c19=int((X.r_c19 != B.r_c19.reindex(X.index)).sum()), n_diff_post=int((X.r_post != B.r_post.reindex(X.index)).sum()),
                            consistent=bool(same))
    cov = [sum(mt['xs_cov'][0] for mt in metas), sum(mt['xs_cov'][1] for mt in metas)]
    R = R[R.arm != 'base_end']
    R.to_parquet(os.path.join(od_run, 'ranks.parquet'), index=False)
    meta = dict(spec=name, sp=sp, n_mol=len(mids), identity=True, secs_pre=secs_pre, info=info, check=chk, xs_cov=cov,
                xs_cov_frac=round(cov[0] / cov[1], 4) if cov[1] else None, n_arms=len(arms),
                branches=dict(__import__('collections').Counter(b for _, _, b in rec.values())),
                side=dict(__import__('collections').Counter(side.values())), metas=metas[:8], secs_arm_mean=round(sum(m['secs'] for m in metas) / len(metas), 1))
    json.dump(meta, open(os.path.join(od_run, 'meta.json'), 'w'), indent=1, default=str)
    for k in range(nw):
        os.remove(os.path.join(od_run, f'part_{k:02d}.pkl'))
    print(f'[p113 replay] {name} CHECK {json.dumps(chk)} xs_cov {meta["xs_cov_frac"]}', flush=True)
    bad_id = {k: v for k, v in chk.items() if v['n_diff_c19'] or v['n_diff_post'] or not v['consistent']}
    assert not bad_id, f'identity の腕が base と違う: {bad_id}'
    if cov[1]:
        assert cov[0] / cov[1] >= 0.95, f'XS の被覆 {cov[0]}/{cov[1]} < 0.95'
    print(f'[p113 replay] {name} ALL DONE', flush=True)


if __name__ == '__main__':
    main()
