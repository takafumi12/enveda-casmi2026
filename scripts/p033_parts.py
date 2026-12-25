"""PROP-033 S2+S3: 外部 panel で v180 を 1 回だけ重い段まで回し、部品 p1-p7 の on/off の変種を同じプロセスで作る。

重い段 (1 回): engine 2 を 2 回 (A = seed (0,1)/N_ANALOG 200 → v180 = seed 4/N 250)、PubChem、engine 1 (cell 13、μ を当てる前の
list を RAW13 に保存。adduct の読み直しで target が変わった分子だけ、読み直し無しでもう 1 回 → RAW13_NR)、ICE/GL (候補は両方の
engine 2 と読み直し無しの list の和集合、予算は外す)。
変種 (軽い段): cell 13 の μ の並べ替え (元のコードの断片をそのまま exec) → cell 15 の BASE の切り詰め → cell 17 (p4 の置き換え) →
cell 19 (p5・p6・p7 の置き換え) を exec して submission.csv を取る。全部外した変種 (= A) は、b421 の本物の cell 17・19 を同じ
キャッシュで回した出力と一致することを assert する (toggle の置き換えの検算)。
置き換えは p033_local.PATCHES + 下の PART_PATCHES だけ (一致数を assert)。
出力: <work>/kroot/kaggle/working/p033_variants.parquet (variant, molecule_id, smiles = ';' 区切り) と p033_parts_meta.json。採点は p033_score.py (.venv)
usage: CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 \
         .venv_fwd/bin/python scripts/p033_parts.py --comp data/processed/p033/panels/mb116 --work data/processed/p033/local/mb116
"""
import argparse, copy, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p033_local as L

B421 = os.path.join(ROOT, 'data/external/pub420/casmi26-b421/casmi26-b421.ipynb')
PARTS = ['p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7a', 'p7b']      # p7 = p7a (式の分散) + p7b (engine 2 / pool の充填)

ENG_V = 'E.RANK.SEEDS = (0, 1, 2, 3); E.CFG.N_ANALOG = 250'
ENG_A = 'E.RANK.SEEDS = (0, 1); E.CFG.N_ANALOG = 200'

# cell 13 (code 6): RAW13 の保存・読み直しの切り替え・分子の絞り込み
C13 = [
    ("mols = list(te.groupby('molecule_id', sort=False))",
     "mols = [x for x in te.groupby('molecule_id', sort=False) if P33_ONLY is None or x[0] in P33_ONLY]", 1),
    ("target = rec_targets[0] if rec_targets else float(np.median(nms))",
     "target = rec_targets[0] if (rec_targets and not P33_NORECON) else float(np.median(nms))", 1),
    ("    if POOLPOP_MU > 0 and len(scs) > 1:\n",
     "    RAW13[mid] = (list(smis), list(keys), lib_max, list(scs), list(forms), list(pids_),\n"
     "                  bool(len(nms) and rec_targets and abs(rec_targets[0] - float(np.median(nms))) > 1e-4))\n"
     "    if POOLPOP_MU > 0 and len(scs) > 1:\n", 1),
]
# cell 15 (code 7): 和集合の候補を入れるための上限と予算
C15 = [
    ("es = [s for s, k in zip(e['smiles'][:40], e['keys'][:40]) if k not in bk]",
     "es = [s for s, k in zip(e['smiles'][:P33_UNION], e['keys'][:P33_UNION]) if k not in bk]", 1),
    ("GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), 1.0, 4000",
     "GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), 1.0, P33_BUDGET", 1),
]
# 部品を外す置き換え (cell 17 = code 8、cell 19 = code 9)
OFF = {
    'p4': [(8, "if (S is not None and float(S) > S_TAU and pop_top >= POP_TAU) or (rel > 250.0):",
            "if (S is not None and float(S) > S_TAU and pop_top >= POP_TAU):", 1)],
    'p5': [(9, "alpha_cur = 0.70 if lib_max < 0.70 else ALPHA_BASE", "alpha_cur = ALPHA_BASE", 1)],
    'p6': [(9, "top_shield_candidate = vs[0] if (is_lib or is_consensus) else None", "top_shield_candidate = None", 1)],
    'p7a': [(9, "if _g and len(fsm) > 7:", "if False:", 1)],
    'p7b': [(9, "if len(vs) < 25 and e.get('smiles'):", "if False:", 1),
            (9, "if len(smis) < 25 and pool_sample_smiles:", "if False:", 1)],
}


def variants():
    on = {p: True for p in PARTS}
    off = {p: False for p in PARTS}
    V = {'v180': dict(on), 'A': dict(off)}
    groups = {'p7': ['p7a', 'p7b'], 'p4p6': ['p4', 'p6']}
    for p in PARTS + list(groups):
        ps = groups.get(p, [p])
        V[f'v180-{p}'] = dict(on, **{q: False for q in ps})
        V[f'A+{p}'] = dict(off, **{q: True for q in ps})
    return V


def sub_patch(src, rules):
    for old, new, n in rules:
        assert src.count(old) == n, (old[:70], src.count(old))
        src = src.replace(old, new)
    return src


def mu_snippet(c13):
    a = c13.index('    if POOLPOP_MU > 0 and len(scs) > 1:\n')
    b = c13.index('    BASE[mid] = (smis, keys, lib_max, scs, forms)')
    import textwrap
    return textwrap.dedent(c13[a:b])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--comp', required=True)
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    kroot, wk = L.setup(a.work, a.comp)
    os.chdir(wk)
    # 同じ work を別の chain が回している (並走の E180) なら、それの終わりを待って何もせず抜ける
    if os.path.exists(os.path.join(wk, 'p033_variants.parquet')) and not os.environ.get('P33_FORCE'):
        print(f'[p033 parts] {wk} に p033_variants.parquet が既にある → 何もしない (やり直すなら P33_FORCE=1)', flush=True)
        return
    own = os.path.join(wk, 'p033_parts.owner')
    if os.path.exists(own):
        pid = int(open(own).read().split()[0])
        if pid != os.getpid() and os.path.exists(f'/proc/{pid}'):
            print(f'[p033 parts] {wk} は pid {pid} が実行中 → 終わるまで待って抜ける', flush=True)
            while os.path.exists(f'/proc/{pid}'):
                time.sleep(300)
            assert os.path.exists(os.path.join(wk, 'p033_variants.parquet')), '並走の run が出力を残さずに終わった'
            return
    open(own, 'w').write(f'{os.getpid()} {time.strftime("%F %T")}')
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    cells = L.patched(kroot)
    orig = L.code_cells()
    k = os.path.join(kroot, 'kaggle') + '/'
    b421 = [''.join(x['source']).replace('/kaggle/', k) for x in json.load(open(B421))['cells'] if x['cell_type'] == 'code']
    assert len(b421) == 10, len(b421)
    ns = {'__name__': '__main__', 'P33_ONLY': None, 'P33_NORECON': False, 'RAW13': {}, 'P33_UNION': 200, 'P33_BUDGET': 10 ** 6}
    T = {}
    def run(i, src, tag=None):
        t = time.time(); print(f'[p033 parts] ==== {tag or i} start', flush=True)
        exec(compile(src, f'v180_{tag or i}', 'exec'), ns)
        T[tag or str(i)] = round(time.time() - t, 1); print(f'[p033 parts] ==== {tag or i} done {T[tag or str(i)]}s', flush=True)
    run(0, cells[0]); run(1, cells[1])
    assert ns['IS_RERUN'], 'panel は hidden 扱い (IS_RERUN) のはず'
    ns['ICE_BUDGET'] = 10 ** 6
    # engine 2: A → v180
    assert cells[2].count(ENG_V) == 1
    run(2, cells[2].replace(ENG_V, ENG_A), 'eng_A')
    eng_a = copy.deepcopy(ns['ENG']); os.replace('eng_lists.json', 'eng_lists_A.json')
    run(2, cells[2], 'eng_v180')
    eng_v = copy.deepcopy(ns['ENG'])
    assert eng_a and eng_v, 'engine 2 の list が空'
    run(3, cells[3]); run(4, cells[4]); run(5, cells[5])
    c13 = sub_patch(cells[6], C13)
    run(6, c13, 'cell13')
    raw = dict(ns['RAW13']); base_v = dict(ns['BASE']); mols_v = ns['mols']
    keep = {x: ns[x] for x in ('n_err', 'n_pp', 'n_recon')}
    changed = {m for m, v in raw.items() if v[6]}
    raw_nr = {}
    if changed:
        ns.update(P33_ONLY=changed, P33_NORECON=True, RAW13={})
        run(6, c13, 'cell13_norecon')
        raw_nr = dict(ns['RAW13'])
        ns.update(P33_ONLY=None, P33_NORECON=False, BASE=base_v, mols=mols_v, **keep)
    print('[p033 parts] recon changed', len(changed), flush=True)
    # ICE/GL: engine 2 の両方 + 読み直し無しの base を ENG 側に足して 1 回で採点
    eng_u = {}
    for m in set(eng_v) | set(eng_a) | set(raw_nr):
        sm, ky = [], []
        for src in (eng_v.get(m), eng_a.get(m), {'smiles': raw_nr[m][0], 'keys': raw_nr[m][1]} if m in raw_nr else None):
            if not src:
                continue
            for s, kk in zip(src['smiles'], src['keys']):
                if kk not in ky:
                    sm.append(s); ky.append(kk)
        eng_u[m] = {'smiles': sm, 'keys': ky}
    ns['ENG'] = eng_u
    k_par = int(os.environ.get('P33_ICE_PAR', '1'))
    if k_par > 1:                     # ICE/GL を分子単位で並走 (p033_icepar.py、1 worker と同じ点になることは icepar_check で確認)
        import p033_icepar
        p033_icepar.install(os.path.dirname(ns['find']('casmi26-iceberg/**/ice_runner.py')),
                            os.path.dirname(ns['find']('casmi26-glacier/**/gl_runner.py')), k_par)
    real = [x for x in os.environ.get('P33_REAL', '').split(',') if x]
    if real:
        # 予算を本物に合わせる (端点の検算の 1 回目の不合格の原因 = 実走は ICE が 5,400 s で打ち切り): ICE/GL を回さず、
        # 実走 (v180, b421) の ice_out・gl_out をそのまま使う。ICE は 2 本の実走で完全一致、GL は batch の違いで ≤ 0.003 違うので arm ごとに使い分ける
        assert len(real) == 2, real
        rd = lambda d, k: json.load(open(os.path.join(d, f'{k}_work', f'{k}_out.json')))
        ice_v, ice_a, gl_v, gl_a = rd(real[0], 'ice'), rd(real[1], 'ice'), rd(real[0], 'gl'), rd(real[1], 'gl')
        # ICE は 2 本の実走で、点の付いた候補 (None でない) が同じ集合・同じ値 (厳密一致)。候補の key は v180 側に engine 2 の 2 本が多い (どちらも None)
        _sc = lambda d: {(m, k): v for m, dd in d.items() for k, v in (dd or {}).items() if v is not None}
        assert _sc(ice_v) == _sc(ice_a), 'ICE の点 (None でない) が 2 本の実走で違う'
        import shutil
        def _load(kind, data):
            def f(pkg_dir, items, workdir, **kw):
                os.makedirs(workdir, exist_ok=True)
                shutil.copyfile(os.path.join(real[0], f'{kind}_work', f'{kind}_out.json.meta.json'), os.path.join(workdir, f'{kind}_out.json.meta.json'))
                json.dump(data, open(os.path.join(workdir, f'{kind}_out.json'), 'w'))
                print(f'[p033 parts] {kind}: 実走の点を読み込み ({len(data)} 分子)', flush=True)
                return copy.deepcopy(data)
            return f
        for pk in (os.path.dirname(ns['find']('casmi26-iceberg/**/ice_runner.py')), os.path.dirname(ns['find']('casmi26-glacier/**/gl_runner.py'))):
            if pk not in sys.path:
                sys.path.append(pk)
        import fuse as _fz, gl_fuse as _gz
        _fz.run_ice = _load('ice', ice_v); _gz.run_gl = _load('gl', gl_v)
        pc_pre = copy.deepcopy(ns['PC'])
    run(7, sub_patch(cells[7], C15), 'cell15')
    pc_v = ns['PC']
    pc_a = pc_v
    if real:
        # A 側 (p1 off) の PubChem list: 実走 b421 の GL で cell 15 の末尾の並べ替えをもう 1 回 (元のコード片をそのまま exec)
        c15 = orig[7]
        tail = c15[c15.index('for m in list(BASE):'):c15.index("print('ICE rerank stats'")]
        pc_a = copy.deepcopy(pc_pre)
        for m, p in pc_a.items():
            if pc_v.get(m) and 'pc_form' in pc_v[m]:
                p['pc_form'] = list(pc_v[m]['pc_form'])
        keep15 = {x: ns[x] for x in ('PC', 'GL_SCORES', 'BASE', 'ice_stats', 'gl_stats')}
        keep15['ICE_SCORES'] = ns['ICE_SCORES']
        ns.update(PC=pc_a, ICE_SCORES=ice_a, GL_SCORES=gl_a, BASE={m: (list(v[0]), list(v[1]), v[2], list(v[3]), list(v[4])) for m, v in raw.items()},
                  ice_stats=copy.deepcopy(keep15['ice_stats']), gl_stats=copy.deepcopy(keep15['gl_stats']))
        exec(compile(tail, 'cell15_tail_A', 'exec'), ns)
        ns.update(**keep15)
    ns['ENG'] = eng_v
    assert ns.get('BASE_ICE') is False, 'BASE_ICE が False でない (BASE の切り詰めだけで済まない)'
    mu_src = mu_snippet(orig[6])
    import numpy as np, pandas as pd
    POOL_POP = ns['POOL_POP']
    def make_base(f):
        out = {}
        for m, v in raw.items():
            r = raw_nr[m] if (not f['p2'] and m in raw_nr) else v
            loc = dict(np=np, POOL_POP=POOL_POP, POOLPOP_MU=0.25 if f['p3'] else 0.15, mid=m, n_pp=0,
                       smis=list(r[0]), keys=list(r[1]), scs=list(r[3]), forms=list(r[4]), pids_=list(r[5]))
            exec(mu_src, loc)
            out[m] = (loc['smis'], loc['keys'], r[2], loc['scs'], loc['forms'])      # cell 13 の出力 (5 つ組)
        return out
    def trunc(b5):
        return {m: (v[0][:25], v[1][:25], v[2]) for m, v in b5.items()}       # cell 15 の切り詰め (BASE_ICE=False)
    ice_fuse, LIB_TAU, TOPN, ICE_PC = ns['ice_fuse'], ns['LIB_TAU'], ns['TOPN'], ns['ICE_PC']
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMF
    from rdkit import Chem as _Ch
    _fc = {}
    def _f2(x):
        if x not in _fc:
            try:
                _fc[x] = _CMF(_Ch.MolFromSmiles(x))
            except Exception:
                _fc[x] = x
        return _fc[x]
    ICE_BY_P1 = {True: (ice_v if real else ns['ICE_SCORES']), False: (ice_a if real else ns['ICE_SCORES'])}
    GL_BY_P1 = {True: (gl_v if real else ns['GL_SCORES']), False: (gl_a if real else ns['GL_SCORES'])}
    def restrict(b5, eng, p1=True):
        GL_ALL, ICE_ALL = GL_BY_P1[p1], ICE_BY_P1[p1]
        """設計レビュー §2.4 B1 (a): その arm の本物の cell 15 が ICE/GL に渡す候補 (base の上位 TOPN + その arm の engine 2 の 40 本
        + lib_max < LIB_TAU の PubChem 25 本、同じ式が 2 個以上の候補だけ) に、和集合で付けた点を絞る"""
        ice_r, gl_r = {}, {}
        for m in b5:
            c = []
            e = eng.get(str(m))
            if e and e.get('smiles'):
                bs, bk, bf = list(b5[m][0][:TOPN]), set(b5[m][1][:TOPN]), list(b5[m][4][:TOPN])
                es = [x for x, kk in zip(e['smiles'][:40], e['keys'][:40]) if kk not in bk]
                c = list(dict.fromkeys(c + ice_fuse.ice_candidates(bs + es, bf + [_f2(x) for x in es], len(bs) + len(es))))
            p = ns['PC'].get(m)
            if ICE_PC and p and p.get('pc') and b5[m][2] < LIB_TAU:
                c = list(dict.fromkeys(c + ice_fuse.ice_candidates(p['pc'], p.get('pc_form') or [_f2(x) for x in p['pc']], 25)))
            cs = set(c)
            for src, dst in ((ICE_ALL, ice_r), (GL_ALL, gl_r)):
                d = src.get(str(m)) if isinstance(src, dict) else None
                if d and cs:
                    dst[str(m)] = {kk: vv for kk, vv in d.items() if kk in cs}
        return ice_r, gl_r
    rows, meta = [], {}
    # 変種の cell 19 は chem.score_key (tautomer canonical) を候補ごとに何度も呼ぶ → 純関数なので memo 化 (MB116 で 1 変種 25 分 → 数十秒)
    import functools
    if not hasattr(ns['chem'].score_key, 'cache_info'):
        ns['chem'].score_key = functools.lru_cache(maxsize=None)(ns['chem'].score_key)
    def finish(name):
        s = pd.read_csv('submission.csv')
        for m, x in zip(s.molecule_id, s.smiles):
            rows.append((name, str(m), str(x)))
        meta[name] = {k: (int(ns[k]) if isinstance(ns.get(k), (int, np.integer)) else None) for k in
                      ('changed', 'n_ice', 'n_lib_shield', 'n_consensus_shield', 'n_backfill', 'n_pool_fill')}
        meta[name]['merge'] = dict(ns.get('stats', {}))
    for name, f in variants().items():
        ns['ENG'] = eng_v if f['p1'] else eng_a
        b5 = make_base(f)
        ns['BASE'] = trunc(b5)
        ns['ICE_SCORES'], ns['GL_SCORES'] = restrict(b5, ns['ENG'], f['p1'])
        ns['PC'] = pc_v if f['p1'] else pc_a
        c17, c19 = cells[8], cells[9]
        for p, rules in OFF.items():
            if not f[p]:
                for ci, old, new, n in rules:
                    if ci == 8:
                        c17 = sub_patch(c17, [(old, new, n)])
                    else:
                        c19 = sub_patch(c19, [(old, new, n)])
        for x in ('n_lib_shield', 'n_consensus_shield', 'n_backfill', 'n_pool_fill', 'changed', 'n_ice'):
            ns.pop(x, None)
        run(8, c17, f'{name}:c17'); run(9, c19, f'{name}:c19')
        finish(name)
    # 検算: 全部外した変種 == b421 の本物の cell 17・19 (同じキャッシュ、engine 2 = A、μ 0.15、読み直し無し)
    ns['ENG'] = eng_a; b5 = make_base({p: False for p in PARTS}); ns['BASE'] = trunc(b5)
    ns['ICE_SCORES'], ns['GL_SCORES'] = restrict(b5, eng_a, False)
    ns['PC'] = pc_a
    assert 'gated PubChem merge' in b421[8] and 'CELL19_ICE = False' in b421[9]
    run(8, b421[8], 'b421:c17'); run(9, b421[9], 'b421:c19')
    finish('b421_real')
    # R1: 経路 (engine 1 の base 25 / engine 2 の 40 / PubChem 25) の key を v180 と A で保存 (正解の届き方の内訳。key は engine 側の score_key)
    routes = []
    for name, f in (('v180', {p: True for p in PARTS}), ('A', {p: False for p in PARTS})):
        b5 = make_base(f); eng = eng_v if f['p1'] else eng_a
        for m in b5:
            e = eng.get(str(m)) or {}
            p = ns['PC'].get(m) or {}
            routes.append(dict(variant=name, molecule_id=str(m), base=list(b5[m][1][:25]), eng=list((e.get('keys') or [])[:40]),
                               pc=list((p.get('pc_keys') or [])[:25]), lib_max=float(b5[m][2])))
    pd.DataFrame(routes).to_parquet('p033_routes.parquet', index=False)
    # R3: 読み直しの有無で lib_max が LIB_TAU をまたぐ分子 (cell 15 の PC 並べ替えは p2 on の lib_max で 1 回だけ決まる)
    n_cross = sum(1 for m in raw_nr if (raw[m][2] >= LIB_TAU) != (raw_nr[m][2] >= LIB_TAU))
    df = pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles'])
    a_ = df[df.variant == 'A'].set_index('molecule_id').smiles; r_ = df[df.variant == 'b421_real'].set_index('molecule_id').smiles
    n_diff = int((a_ != r_.reindex(a_.index)).sum())
    meta['_check'] = dict(A_vs_b421_real_diff=n_diff, recon_changed=len(changed), recon_lib_cross=n_cross, n_mol=len(raw), timing=T)
    df.to_parquet('p033_variants.parquet', index=False)
    json.dump(meta, open('p033_parts_meta.json', 'w'), indent=1, default=str)
    print('[p033 parts] A vs b421 real diff', n_diff, flush=True)
    assert n_diff == 0, f'全部外した変種が b421 の本物と {n_diff} 分子で違う (toggle の置き換えが b421 を再現しない)'
    print('[p033 parts] DONE', flush=True)


if __name__ == '__main__':
    main()
