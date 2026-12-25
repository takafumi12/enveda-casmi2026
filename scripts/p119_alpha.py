"""PROP-119 段 1b: v5 の提出 NB の c12 以降を CPU で再生し (p114_replay の器)、c12 の入力の 3 本の list と _ag86 の rank を腕ごとに
A の集合に合わせる (p119_lists.transform、規則 = experiments/evidence/p119-rule/rules.json)。下流 6 段は値も閾値も変えない (セルの置換なし)。

p114_replay との違い:
  - 腕 = データの変換 (BASE・PC・ENG と _AG86_EXTRA = 変換した _ag86 の dict。c15 は _AG86.update(_AG86_EXTRA) で上書きする)
  - keys = data/processed/p119/keys/<lane>.pkl (p119_prep: p114 の keys + 深い PC の候補)
  - 被覆の欠け (NEED) を c19 に加えて c12 (PC の同じ式の群の並べ替え) でも記録 (§3.3 H5・add の入力)
  - add: P119_ADD=1 で data/processed/p119/add/<lane>/{gl_out,ice_out,gl2_out}.json を保存物に足す (GL は GL の点がある分子、ICE は有限の
    ICE がある分子だけ = v5 で点が付いた分子の範囲を広げない。base の値は変わらない: 足すのは保存物に無い候補だけ)
  - H1: base の post = submission.csv (v5 の lane)、alpha_id の post の文字列・順位・kseq = base (全分子)。違えば止める
  - H4 (a): c12 の入力の段の各 list の中の正解の順位 (e1 25・e2 40・PC の全部) を腕ごとに記録 (集計で base と比べる)
出力: data/processed/p119/replay/<lane>/<tag>/{rows.parquet, lists.parquet, meta.json, exec_base.log} (git 外)
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p119_alpha.py --lane e180_400 --arms all --tag t
"""
import argparse, contextlib, copy, io, json, os, pickle, shutil, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p104_replay as P  # noqa: E402
import p113_replay as R3  # noqa: E402
import p114_replay as R14  # noqa: E402
import p114_spec as SP  # noqa: E402
import p119_lists as PL  # noqa: E402

OUT = os.path.join(SP.PR, os.environ.get('P119_OUT', 'p119'))   # PROP-121: P119_OUT=p121 で出力先を替える (p119 の出力は上書きしない)
DATA = ('BASE', 'PC', 'te', 'GL_SCORES', 'ICE_SCORES', 'ENG')


def _fin(v):
    return R3._fin(v)


def load_add(name, NS0, GL2):
    info = {}
    seed = [os.path.join(SP.PR, r, 'add', name + sfx) for r in filter(None, os.environ.get('P119_ADD_SEED', '').split(',')) for sfx in ('', '_r2', '_r3')]
    dirs = seed + [os.path.join(OUT, 'add', name + sfx) for sfx in ('', '_r2', '_r3')]   # PROP-121: 先に p119 の add を読み、足りない分だけ p121 で足す
    info['add_dirs'] = [os.path.relpath(d, SP.PR) for d in dirs if os.path.exists(os.path.join(d, 'control.json'))]
    for kind, tgt in (('gl', NS0['GL_SCORES']), ('ice', NS0['ICE_SCORES']), ('gl2', GL2)):
        info[f'add_{kind}'] = 0
        for d in dirs:
          f = os.path.join(d, f'{kind}_out.json')
          if not os.path.exists(f):
            continue
          A = json.load(open(f))
          n = 0
          for m, dd in A.items():
            t = tgt.get(m)
            assert isinstance(t, dict) and any(_fin(v) for v in t.values()), f'{name} {kind} {m}: 保存物に点の無い分子に足そうとした'
            for c, v in dd.items():
                if t.get(c) is None and v is not None:
                    t[c] = v; n += 1
          info[f'add_{kind}'] += n
    return info


def arm_data(arm, D, NS0, mids, form_cache):
    """腕の BASE・PC・ENG・_AG86_EXTRA・PCF と分子ごとの記録"""
    chem = NS0['chem']
    BASE, PC, ENG, AGX, PCF, INFO = {}, {}, {}, {}, {}, {}
    for m in mids:
        if arm == 'base':
            b, p, e, ag, info = D['BASE'][m], D['PC'].get(m), D['ENG'].get(m), None, {}
        else:
            b, p, e, ag, info = PL.transform(arm, D, m, keyfn=chem.score_key)
        BASE[m] = b
        if p is not None:
            PC[m] = copy.deepcopy(p)
            fs = []
            for x in p['pc']:
                if x not in form_cache:
                    form_cache[x] = R14_form(x)
                fs.append(form_cache[x])
            if fs:
                PCF[m] = fs
        if e is not None:
            ENG[m] = copy.deepcopy(e)
        if ag is not None:
            AGX[m] = ag
        INFO[m] = info
    return BASE, PC, ENG, AGX, PCF, INFO


def R14_form(x):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    try:
        return CalcMolFormula(Chem.MolFromSmiles(x))
    except Exception:
        return x


def jitter_scores(ns, GL2, arm):
    """腕名 'alpha_d@<seed>' の雑音: 各候補の点を確率 frac で U(-big, big) ずらす (P119_JITTER='frac,big'、既定 0.02,0.1 =
    add の identity control の |差| > 1e-3 の割合 0〜4.7%・最大 ~0.1 に合わせた模型)。GL2 は複製して返す"""
    import numpy as np
    frac, big = (float(x) for x in os.environ.get('P119_JITTER', '0.02,0.1').split(','))
    rng = np.random.default_rng(int(arm.split('@')[1]))
    n = 0
    GL2 = copy.deepcopy(GL2)
    for D in (ns['GL_SCORES'], ns['ICE_SCORES'], GL2):
        for m, d in D.items():
            if not isinstance(d, dict):
                continue
            for c, v in d.items():
                if _fin(v) and rng.random() < frac:
                    d[c] = float(v) + float(rng.uniform(-big, big)); n += 1
    assert n > 0, 'jitter: 点を 1 本もずらしていない (配線)'
    return GL2


def run_arm(arm, NS0, AD, C, GL2, wd, mids, keys):
    """p114_replay.run_arm と同じ (腕 = データ、セルは置換なし)。NEED は c12 と c19 で記録"""
    import pandas as pd
    BASE, PC, ENG, AGX, PCF, INFO = AD
    cells = R14.arm_cells(C, SP.parse('base'))
    ns = dict(NS0)
    for k in DATA:
        ns[k] = copy.deepcopy(NS0[k])
    ns['BASE'], ns['PC'], ns['ENG'] = copy.deepcopy(BASE), copy.deepcopy(PC), copy.deepcopy(ENG)
    if '@' in arm:   # §7 の感度 (記述): GLACIER の batch の揺れを模して GL・GL2・ICE の点に雑音を足す (base には足さない)
        GL2 = jitter_scores(ns, GL2, arm)
    if AGX:
        ns['_AG86_EXTRA'] = copy.deepcopy(AGX)
    n_pf = 0
    for m, p in ns['PC'].items():
        if m in PCF and m in ns['BASE'] and ns['BASE'][m][2] < ns['LIB_TAU']:
            p['pc_form'] = PCF[m]; n_pf += 1
    assert n_pf > 0, 'pc_form を足した分子が 0 (配線)'
    ns.update(ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0), gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
    stage = ['']
    miss_mol, MISS, gl2_miss = {'c12': set(), 'c19': set()}, dict(ice_cand=0, ice_missing=0, gl_cand=0, gl_missing=0), set()
    NEED = dict(ice={}, gl={}, gl2={}, ice12={}, gl12={})
    cnt = P._miss_counter(MISS)
    _rm0, _ir0 = NS0['gl_fuse'].rerank_multi, NS0['ice_fuse'].rerank

    def _cnt(kind, smis, keys_, forms, d, top_n):
        st = stage[0]
        if st not in ('c12', 'c19') or not isinstance(d, dict) or not any(_fin(v) for v in d.values()):
            return
        b = MISS[kind + '_missing']
        cnt(kind, smis, keys_, forms, d, top_n)
        if MISS[kind + '_missing'] > b:
            mid_ = str(ns.get('m') if st == 'c12' else ns.get('mid'))   # c12 の loop 変数は m、c19 は mid (どちらも名前空間の global)
            miss_mol[st].add(mid_)
            mm = min(int(top_n), len(smis)); g = {}
            for i in range(mm):
                g.setdefault(forms[i], []).append(i)
            for idx in g.values():
                if len(idx) >= 2:
                    for i in idx:
                        if d.get(smis[i]) is None and (keys_ is None or d.get(keys_[i]) is None):
                            NEED[kind + ('12' if st == 'c12' else '')].setdefault(mid_, set()).add(smis[i])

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
    assert 'fused ICE rerank failed' not in lg and 'gl rerank failed' not in lg and 'pc rerank failed' not in lg, f'{arm}: except\n{lg[-2000:]}'
    assert '[p068] HEALTH_OK' in lg, f'{arm}: rank2 の健全性が通らない\n{lg[-1500:]}'
    rows = []
    for m in mids:
        kk = keys[m]
        r = {st: R3.rank_of(kk, L[st][m]) for st in ('v4', 'c19', 'xf', 'r2h')}
        top = L['r2h'][m][0] if L['r2h'][m] else ''
        b, p, e = BASE[m], PC.get(m), ENG.get(m)
        r_in = dict(r_in_e1=R3.rank_of(kk, [x for x in b[0][:25] if x]),
                    r_in_e2=R3.rank_of(kk, list((e or {}).get('smiles') or [])[:40], n=40),
                    r_in_pc=R3.rank_of(kk, list((p or {}).get('pc') or []), n=max(1, len((p or {}).get('pc') or []))) if p and p.get('pc') else 0)
        rows.append(dict(arm=arm, molecule_id=m, r_v4=r['v4'], r_c19=r['c19'], r_xf=r['xf'], r_post=r['r2h'], top1=top, kseq=R14._keyseq(kk, L['r2h'][m]),
                         miss_c12=m in miss_mol['c12'], miss_c19=m in miss_mol['c19'], miss_gl2=m in gl2_miss, n_v4=len(L['v4'][m]),
                         n_e1=len(b[0]), n_e2=len((e or {}).get('smiles') or []), n_pc=len((p or {}).get('pc') or []),
                         pc_top_changed=bool((INFO.get(m) or {}).get('pc_top_changed', False)), post_str=L['post_str'][m], **r_in))
    meta = dict(arm=arm, n_c19_fail=int(ns['N_C19_FAIL']), xf=dict(ns['P62']), r2=dict(ns['P68']), miss=MISS, n_miss_c12=len(miss_mol['c12']),
                n_miss_c19=len(miss_mol['c19']), n_gl2_miss=len(gl2_miss), merge=dict(ns.get('stats') or {}), ag86=dict(ns.get('_AG86_STATS') or {}),
                ice_stats=dict(ns.get('ice_stats') or {}), need={k: {m: sorted(v) for m, v in d.items()} for k, d in NEED.items()},
                secs=round(time.time() - t0, 1), n_pc_form=n_pf)
    return rows, meta, lg


def worker(k, arms, NS0, ADS, C, GL2, od, mids, keys):
    rows, metas = [], []
    for arm in arms:
        rw, meta, _ = run_arm(arm, NS0, ADS[arm], C, GL2, os.path.join(od, f'w{k:02d}'), mids, keys)
        rows += rw; metas.append(meta)
    pickle.dump(dict(rows=rows, metas=metas), open(os.path.join(od, f'part_{k:02d}.pkl'), 'wb'))


def main():
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    ap = argparse.ArgumentParser()
    ap.add_argument('--lane', required=True)
    ap.add_argument('--arms', default='all', help="'all' = p119_lists.ARMS / 'a,b,..'")
    ap.add_argument('--workers', type=int, default=int(os.environ.get('CASMI_MAX_WORKERS', '8')))
    ap.add_argument('--tag', required=True)
    ap.add_argument('--deep-tag', default='')
    ap.add_argument('--max', type=int, default=0, help='smoke 用 (分子数を絞ると identity は検査しない)')
    a = ap.parse_args()
    name = a.lane
    sp, NS0, GL2, _, mids, SUB, od0, info = R14.build_ns0(name)
    if os.environ.get('P119_ADD') == '1':
        info.update(load_add(name, NS0, GL2))
        assert sum(v for k, v in info.items() if k.startswith('add_') and k in ('add_gl', 'add_ice', 'add_gl2')) > 0, 'add の点が 0 本 (配線)'
    if os.environ.get('P121_N2_SRC'):   # PROP-121 N2′: GL/ICE/GL2 の点を NB の run (working) のものに丸ごと替える。base は NB の点で v5 と違うので identity は見ない
        assert os.environ.get('P119_ADD') != '1', 'N2′ と add は同時に使わない'
        kw2 = os.environ['P121_N2_SRC']
        jl2 = lambda p: json.load(open(os.path.join(kw2, p)))
        NS0['GL_SCORES'], NS0['ICE_SCORES'] = jl2('gl_work/gl_out.json'), jl2('ice_work/ice_out.json')
        GL2 = {k: dict(v) for k, v in jl2('gl_work2/gl_out.json').items()}
        assert NS0['GL_SCORES'] and NS0['ICE_SCORES'] and GL2, f'{kw2}: NB の GL・ICE・GL2 が空'
        info['n2_src'] = kw2; SUB = None
    od = os.path.join(OUT, 'replay', name, a.tag)
    os.makedirs(od, exist_ok=True)
    assert not os.path.exists(os.path.join(od, 'rows.parquet')), f'{od} に出力が既にある'
    keys = pickle.load(open(os.path.join(OUT, 'keys', f'{name}.pkl'), 'rb'))
    assert all(m in keys for m in mids)
    D = PL.load_lane(name, a.deep_tag)
    if a.max:
        mids = mids[:a.max]
    C = R14.raw_cells(sp, od)
    if os.environ.get('P121_N1_SRC') and not os.environ.get('P121_N2_SRC'):
        # PROP-121 (runner 8): α_d′ の値の変化の記録用。保存の GL/ICE/GL2 のまま、c12 の N1 の proxy GL だけ NB の working のものに替える
        kw, kw1 = sp['kw'], os.environ['P121_N1_SRC']
        assert C['c12'].count("'" + kw + '/') == 1 and os.path.exists(os.path.join(kw1, 'n1_work/n1_gl_raw.json')), kw1
        C['c12'] = C['c12'].replace("'" + kw + '/', "'" + kw1 + '/')
        info['n1_src'] = kw1; SUB = None   # base の N1 の点も替わるので v5 の submission との identity は見ない
    if os.environ.get('P121_N2_SRC'):
        # PROP-121 N2′ (runner 8): c12 の N1 の proxy GL (n1_work/n1_gl_raw.json) と c15 の ICE/GL の meta も NB の working から読む。
        # 旧の器は v5 の working のままで、NB が α_d の候補に付けた N1 の proxy の点を見ず jnp_c1 の N1 の分子 3 つで miss → 2 分子で順が違った
        kw, kw2 = sp['kw'], os.environ['P121_N2_SRC']
        assert C['c12'].count("'" + kw + '/') == 1, C['c12'].count("'" + kw + '/')
        C['c12'] = C['c12'].replace("'" + kw + '/', "'" + kw2 + '/')
        for p in ('ice_work/ice_out.json.meta.json', 'gl_work/gl_out.json.meta.json'):
            C['v4'] = R14._rep(C['v4'], os.path.join(kw, p), os.path.join(kw2, p), 'n2 meta')
        assert os.path.exists(os.path.join(kw2, 'n1_work/n1_gl_raw.json')), kw2
        info['n2_cells_src'] = kw2
    t0 = time.time()
    info['n_mi_prefill'] = R14.prefill_mi(C, NS0, keys, a.workers)
    arms = PL.ARMS if a.arms == 'all' else a.arms.split(',')
    fc = {}
    ADS = {arm: arm_data(arm.split('@')[0], D, NS0, mids, fc) for arm in ['base'] + arms}
    print(f'[p119 alpha] {name} 準備 {time.time() - t0:.0f}s (mi {info["n_mi_prefill"]})', flush=True)
    if os.environ.get('P119_A_SRC'):   # PROP-121 N1 の参照: c12 の入口の BASE・PC・ENG と c15 の _AG86 の上書き (腕ごと)
        pickle.dump({arm: dict(zip(('BASE', 'PC', 'ENG', 'AGX'), ADS[arm][:4])) for arm in ADS}, open(os.path.join(od, 'n1_ref.pkl'), 'wb'))
        info['a_src'] = D['a_src']
    rows_b, meta_b, lgb = run_arm('base', NS0, ADS['base'], C, GL2, os.path.join(od, 'w_base'), mids, keys)
    open(os.path.join(od, 'exec_base.log'), 'w').write(lgb)
    idn = None
    if SUB is not None and not a.max:
        pb = {r['molecule_id']: r['post_str'] for r in rows_b}
        diff = [m for m in mids if pb[m] != SUB[m]]
        idn = dict(n_diff=len(diff), diff=diff[:20])
        print(f'[p119 alpha] {name} base identity: submission.csv と違う分子 {len(diff)} / {len(mids)}', flush=True)
        if diff:
            json.dump(dict(lane=name, identity=idn, info=info), open(os.path.join(od, 'meta.json'), 'w'), indent=1)
            raise SystemExit(f'base の identity が通らない: {len(diff)} 分子')
    nw = max(1, min(a.workers, len(arms)))
    chunks = [arms[i::nw] for i in range(nw)]
    pids = []
    for k, ch in enumerate(chunks):
        pid = os.fork()
        if pid == 0:
            code = 0
            try:
                worker(k, ch, NS0, ADS, C, GL2, od, mids, keys)
            except BaseException:
                import traceback
                open(os.path.join(od, f'fail_{k:02d}.txt'), 'w').write(traceback.format_exc())
                code = 1
            os._exit(code)
        pids.append(pid)
    bad = sum(int(os.waitpid(pid, 0)[1] != 0) for pid in pids)
    assert bad == 0, f'worker {bad} 本が落ちた ({od}/fail_*.txt)'
    rows, metas = list(rows_b), [meta_b]
    for k in range(nw):
        d = pickle.load(open(os.path.join(od, f'part_{k:02d}.pkl'), 'rb'))
        rows += d['rows']; metas += d['metas']
    R = pd.DataFrame(rows)
    B = R[R.arm == 'base'].set_index('molecule_id')
    chk = {}
    if 'alpha_id' in arms:
        X = R[R.arm == 'alpha_id'].set_index('molecule_id')
        chk['alpha_id'] = dict(n_diff_post=int((X.r_post != B.r_post.reindex(X.index)).sum()), n_diff_kseq=int((X.kseq != B.kseq.reindex(X.index)).sum()),
                               n_diff_str=int((X.post_str != B.post_str.reindex(X.index)).sum()))
    R.drop(columns=['post_str']).to_parquet(os.path.join(od, 'rows.parquet'), index=False)
    pd.DataFrame([dict(molecule_id=r['molecule_id'], arm=r['arm'], post_str=r['post_str']) for r in rows]).to_parquet(os.path.join(od, 'lists.parquet'), index=False)
    meta = dict(lane=name, sp=sp, n_mol=len(mids), identity=idn, info=info, check=chk, arms=arms, metas=metas, secs_total=round(time.time() - t0, 1))
    json.dump(meta, open(os.path.join(od, 'meta.json'), 'w'), indent=1, default=str)
    for k in range(nw):
        os.remove(os.path.join(od, f'part_{k:02d}.pkl'))
    print(f'[p119 alpha] {name} CHECK {json.dumps(chk)} | miss c12/c19/gl2 ' +
          ' '.join(f'{x["arm"]}:{x["n_miss_c12"]}/{x["n_miss_c19"]}/{x["n_gl2_miss"]}' for x in metas), flush=True)
    bad_id = {k: v for k, v in chk.items() if any(v.values())}
    assert not bad_id, f'H1: alpha_id が base と違う: {bad_id}'
    print(f'[p119 alpha] {name} ALL DONE', flush=True)


if __name__ == '__main__':
    main()
