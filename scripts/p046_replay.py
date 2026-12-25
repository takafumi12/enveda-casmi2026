"""PROP-046 g-C・g-pc: PROP-042 の gate の作業 dir (重い段の出力) から b421 の cell 15 の後半・cell 17・cell 19 を CPU で再生し、
merge の枠の本数 (g-C) と cell 19 の ICE を lib_max < τ の分子だけ戻す (g-pc) 変種を作る。

重い段 (engine 2・PubChem runner・engine 1・ICE/GL) は回さない。読むもの (p042 の作業 dir、読むだけ):
  eng_lists.json (ENG) / pc_lists.json (runner の素の PC) / ice_work/ice_out.json・gl_work/gl_out.json (p042 が使った点)
  BASE = PROP-033 の routes の A (engine 1 の上位 25 の key と lib_max)。SMILES は、ICE/GL の候補の SMILES (= 元の C.smiles の文字列)
  → v2 pool の SMILES → 変種の最終 list の SMILES の順で key から引く (key は runner と同じ chem.score_key)
cell の文字列は b421 の NB から (無改変、A+p4 は p033_make_nb_a4 の OLD→NEW、q1・q2・pc は p042_parts の置き換え)。
配線の検査 (identity): 再生した A+p4 / A+p4+q1q2 / A+p4+pc が p042_variants.parquet の同名の変種と chem.score_key の list で一致する分子の割合
(p046-prereg: MB116 は 116/116、E180 は 99% 以上。満たさなければ g-C・g-pc の数字は invalid)。
変種 (土台はすべて A+p4 の cell 17):
  A+p4 / A+p4+pc (identity 用) / A+p4+q1q2 (= 本線、基準) /
  C8a = q1q2 + 枠 8 本・後ろに足す (AGG 2,4,…,16 / GENTLE 4,8,12,16,20,22,24,25)
  C8b = q1q2 + 枠 8 本・同じ幅に詰める (AGG 2,3,4,5,6,8,9,10 / GENTLE 4,6,8,10,12,14,16,20)
  pcT{0.3,0.5,0.7,0.9} = q1q2 + cell 19 の ICE を lib_max < τ の分子でも有効に (2 か所とも) / pcAll = q1q2 + CELL19_ICE = True
出力: data/processed/p046/replay/<panel>/{p046_variants.parquet, p046_diag.parquet, p046_replay_meta.json}
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p046_replay.py
"""
import contextlib, copy, functools, io, json, os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
ASSET = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets')
V3CODE = os.path.join(ASSET, 'casmi26-v3-models/code')
sys.path.insert(0, V3CODE)
sys.path.append(os.path.join(ASSET, 'casmi26-iceberg'))
sys.path.append(os.path.join(ASSET, 'casmi26-glacier'))
from casmi import chem                                   # noqa: E402  (b421 の cell 19 と同じ chem = v4b と同一ファイル)
import fuse as ice_fuse                                  # noqa: E402
import gl_fuse                                           # noqa: E402
from p033_make_nb_a4 import OLD as P4_OLD, NEW as P4_NEW  # noqa: E402
from p042_parts import Q1, Q2, PC as PC_T, replace_nth    # noqa: E402

B421 = os.path.join(ROOT, 'data/external/pub420/casmi26-b421/casmi26-b421.ipynb')
EV33 = os.path.join(ROOT, 'experiments/evidence/p033-parts')
PAN = os.path.join(ROOT, 'data/processed/p033/panels')
OUT = os.path.join(ROOT, 'data/processed/p046/replay')
WK = 'kroot/kaggle/working'
PANELS = {'mb116': 'data/processed/p042/local/mb116',
          'e180_400': 'data/processed/p042/local/e180_400_ref',
          'e180_rest1172': 'data/processed/p042/local/e180_rest1172_ref'}
LIB_TAU, REL_TH, TOPN, ICE_LAM, GL_LAM = 0.9, 600.0, 60, 1.0, 1.0
SLOTS5 = ([2, 4, 6, 8, 10], [4, 8, 12, 16, 20])
SLOTS = {'C8a': ([2, 4, 6, 8, 10, 12, 14, 16], [4, 8, 12, 16, 20, 22, 24, 25]),
         'C8b': ([2, 3, 4, 5, 6, 8, 9, 10], [4, 6, 8, 10, 12, 14, 16, 20])}
TAUS = [0.3, 0.5, 0.7, 0.9]
P033_E180 = os.path.join(ROOT, 'data/processed/p033/local/e180_all1572_variants.parquet')
MAX_UNRESOLVED = 5          # これを超える欠けは配線の誤りとみなして止める
Q1_NEW = Q1[1]
Q1_TAU = "(ice if (CELL19_ICE or not gl_of(mid) or _P46_LM(mid) < P46_TAU) else {})"
Q2ND_OLD, Q2ND_TAU = "(ice if CELL19_ICE else {})", "(ice if (CELL19_ICE or _P46_LM(mid) < P46_TAU) else {})"


def code_cells():
    nb = json.load(open(B421))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(cells) == 10
    return cells


def _sk(s):
    try:
        return s, chem.score_key(s)
    except Exception:
        return s, None


def keymap(smis, workers):
    uniq = sorted(set(smis))
    with Pool(workers) as P:
        return dict(P.map(_sk, uniq, chunksize=64))


def variant_cells(cells):
    c17 = cells[8]
    assert c17.count(P4_OLD) == 1
    c17 = c17.replace(P4_OLD, P4_NEW)
    c19 = cells[9]
    q1q2 = replace_nth(replace_nth(c19, *Q1), *Q2)
    V = {'A+p4': (None, c19), 'A+p4+pc': (None, replace_nth(c19, *PC_T)), 'A+p4+q1q2': (None, q1q2),
         'pcAll': (None, replace_nth(q1q2, *PC_T))}
    for name, sl in SLOTS.items():
        V[name] = (sl, q1q2)
    for t in TAUS:
        src = replace_nth(q1q2, Q1_NEW, Q1_TAU, 1, 0)
        src = replace_nth(src, Q2ND_OLD, Q2ND_TAU, 1, 0)
        V[f'pcT{t}'] = (None, src.replace('P46_TAU', repr(float(t))))
    return c17, V


def run_panel(panel, work, cells, workers):
    t0 = time.time()
    wk = os.path.join(ROOT, work, WK)
    comp = os.path.join(PAN, panel)
    od = os.path.join(OUT, panel)
    os.makedirs(od, exist_ok=True)
    ENG = json.load(open(os.path.join(wk, 'eng_lists.json')))
    PC = json.load(open(os.path.join(wk, 'pc_lists.json')))
    ICE = json.load(open(os.path.join(wk, 'ice_work', 'ice_out.json')))
    GL = json.load(open(os.path.join(wk, 'gl_work', 'gl_out.json')))
    ref = pd.read_parquet(os.path.join(wk, 'p042_variants.parquet'))
    routes = pd.read_parquet(os.path.join(EV33, f'routes_{panel}.parquet'))
    routes = routes[routes.variant == 'A'].set_index('molecule_id')
    te = pd.read_parquet(os.path.join(comp, 'test.parquet'), columns=['molecule_id', 'adduct'])
    mids = list(te.molecule_id.unique())
    assert set(mids) == set(routes.index), 'routes と panel の分子が合わない'
    # ---- key → SMILES (分子ごと: ICE/GL の候補 → 全体: pool → 変種の最終 list)
    cand = {m: set(ICE.get(m, {}) or {}) | set(GL.get(m, {}) or {}) for m in mids}
    fin = [x for s in ref.smiles for x in str(s).split(';') if x and x != 'CCO']
    if panel.startswith('e180'):                     # PROP-033 の変種 24 本の最終 list も SMILES の出どころに足す (2026-10-12、欠け 2 件の対処)
        v33 = pd.read_parquet(P033_E180, columns=['molecule_id', 'smiles'])
        fin += [x for s in v33[v33.molecule_id.isin(mids)].smiles for x in str(s).split(';') if x and x != 'CCO']
    km = keymap([s for c in cand.values() for s in c] + fin, workers)
    base_keys = {k for m in mids for k in routes.at[m, 'base']}
    pool = pd.read_parquet(os.path.join(ASSET, 'casmi26-v2-pool/pool_meta.parquet'), columns=['key', 'smiles'])
    pool = pool[pool.key.isin(base_keys)].drop_duplicates('key').set_index('key').smiles.to_dict()
    glob_k = {}
    for s in fin:
        k = km.get(s)
        if k:
            glob_k.setdefault(k, s)
    src_n = dict(cand=0, pool=0, final=0, missing=0, conflict=0)
    unresolved = []
    BASE = {}
    for m in mids:
        loc = {}
        for s in cand[m]:
            k = km.get(s)
            if k:
                if k in loc and loc[k] != s:
                    src_n['conflict'] += 1
                loc.setdefault(k, s)
        smis, keys = [], []
        for k in routes.at[m, 'base']:
            if k in loc:
                s = loc[k]; src_n['cand'] += 1
            elif k in pool:
                s = pool[k]; src_n['pool'] += 1
            elif k in glob_k:
                s = glob_k[k]; src_n['final'] += 1
            else:
                # 既知の欠け: engine 1 の生成構造 (pool 外) で、ICE/GL の候補にもどの変種の最終 list にも出ない key。
                # 元の SMILES は保存されていないので、他と衝突しない仮の SMILES (直鎖アルカン、key・式とも単独) を置き、件数と位置を記録する。
                # 正解ではありえず同式群も作らないので、影響は「その枠を占める」ことだけ。identity の一致で影響が無いことを確かめる
                src_n['missing'] += 1
                unresolved.append(dict(molecule_id=m, key=k, pos=len(smis) + 1))
                s = 'C' * (40 + len(unresolved))
            smis.append(s); keys.append(k)
        BASE[m] = (smis, keys, float(routes.at[m, 'lib_max']), [0.0] * len(smis), [''] * len(smis))
    assert src_n['missing'] <= MAX_UNRESOLVED, f'base の key の SMILES が見つからない: {src_n} {unresolved[:5]}'
    if unresolved:
        print(f'[p046 replay] {panel}: 既知の欠け {len(unresolved)} 件 (仮の SMILES で枠を占める) {unresolved}', flush=True)
    # ---- cell 15 の後半 (PC の pc_form → 並べ替え・BASE を 25 本に)。ICE/GL の実行は p042 の点を読む
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from rdkit import Chem

    def _form(s):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(s))
        except Exception:
            return s
    for m in mids:
        p = PC.get(m)
        if p and p.get('pc') and BASE[m][2] < LIB_TAU:
            p['pc_form'] = [_form(x) for x in p['pc']]
    if not hasattr(chem.score_key, 'cache_info'):
        chem.score_key = functools.lru_cache(maxsize=None)(chem.score_key)
    ns = dict(np=np, pd=pd, json=json, os=os, time=time, T0=time.time(), chem=chem, ice_fuse=ice_fuse, gl_fuse=gl_fuse,
              te=te, COMP=comp, MAN={'families': None}, dev='cpu', n_err=0, CLAW_ICE_HEALTH='ICE replay', CLAW_GL_HEALTH='GL replay',
              LIB_TAU=LIB_TAU, REL_TH=REL_TH, TOPN=TOPN, ICE_LAM=ICE_LAM, GL_LAM=GL_LAM, ICE_PC=True, BASE_ICE=False,
              ICE_SCORES=ICE, GL_SCORES=GL, ENG=ENG, PC=PC, BASE=BASE,
              ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0),
              gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
    c15 = cells[7]
    i = c15.index('def gl_of(m):')
    cwd = os.getcwd(); os.chdir(od)
    try:
        exec(compile(c15[i:], 'b421_cell15_tail', 'exec'), ns)
        ns['_P46_LM'] = lambda m: float(ns['BASE'].get(m, ([], [], 0.0))[2])
        snap = {k: copy.deepcopy(ns[k]) for k in ('BASE', 'PC', 'ENG', 'ICE_SCORES', 'GL_SCORES')}
        c17, V = variant_cells(cells)
        rows, meta = [], {}
        for name, (sl, c19) in V.items():
            for k, v in snap.items():
                ns[k] = copy.deepcopy(v)
            ns['SLOTS_AGG'], ns['SLOTS_GENTLE'] = sl if sl else SLOTS5
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(c17, f'{name}:c17', 'exec'), ns)
                v4 = pd.read_csv('submission.csv')
                exec(compile(c19, f'{name}:c19', 'exec'), ns)
            out = buf.getvalue()
            nfail = out.count('fused ICE rerank failed')
            assert nfail == 0, f'{panel} {name}: cell 19 の except {nfail} 回'
            s = pd.read_csv('submission.csv')
            rows += [(name, str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
            rows += [(name + ':v4', str(m), str(x)) for m, x in zip(v4.molecule_id, v4.smiles)]
            meta[name] = dict(merge=dict(ns['stats']), changed=int(ns['changed']), n_ice=int(ns['n_ice']),
                              slots=ns['SLOTS_AGG'] if sl else 'default', fuse_n=ns['fuse2'].__defaults__[0])
    finally:
        os.chdir(cwd)
    df = pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles'])
    # ---- identity: 再生 vs p042 の同名の変種 (chem.score_key の list、25 本)
    allsm = [x for s in df.smiles for x in s.split(';') if x and x != 'CCO']
    km.update(keymap([x for x in allsm if x not in km], workers))

    def klist(s):
        return [km.get(x) for x in str(s).split(';') if x and x != 'CCO'][:25]
    idn = {}
    for v in ('A+p4', 'A+p4+q1q2', 'A+p4+pc'):
        a = df[df.variant == v].set_index('molecule_id').smiles
        b = ref[ref.variant == v].set_index('molecule_id').smiles.reindex(a.index)
        same = [klist(x) == klist(y) for x, y in zip(a, b)]
        bad = [m for m, ok in zip(a.index, same) if not ok]
        idn[v] = dict(n=len(same), n_same=int(sum(same)), frac=float(np.mean(same)), examples=bad[:5])
    # ---- 診断 (採点の外): 分子ごとの lib_max・GL/ICE の有無・adduct・merge の分岐
    add = te.groupby('molecule_id').adduct.agg(lambda x: '|'.join(sorted(set(map(str, x)))))
    diag = []
    for m in mids:
        p = snap['PC'].get(m) or {}
        g = snap['GL_SCORES'].get(m, {}) or {}
        rel = ((p['fz_top'] if p.get('fz_top') is not None else p['pc_fz'][0]) - p['best_pool_fz']
               if p.get('pc') and np.isfinite(p['best_pool_fz']) else (1e9 if p.get('pc') else np.nan))
        S = p.get('S'); tp = float(p.get('top_pop') or 0.0)
        diag.append(dict(molecule_id=m, adducts=add.get(m, ''), lib_max=float(snap['BASE'][m][2]),
                         has_gl=any(v is not None for v in g.values()), ice_dict=bool(snap['ICE_SCORES'].get(m)),
                         n_pc=len(p.get('pc') or []), rel=rel,
                         promoted=bool(p.get('pc') and BASE[m][2] < LIB_TAU and
                                       ((S is not None and float(S) > 6.0 and tp >= 5.0) or rel > 250.0)),
                         merged=bool(p.get('pc') and BASE[m][2] < LIB_TAU), aggressive=bool(p.get('pc') and rel > REL_TH)))
    pd.DataFrame(diag).to_parquet(os.path.join(od, 'p046_diag.parquet'), index=False)
    df.to_parquet(os.path.join(od, 'p046_variants.parquet'), index=False)
    M = dict(panel=panel, work=work, n_mol=len(mids), smiles_source=src_n, unresolved=unresolved, identity=idn, variants=meta,
             secs=round(time.time() - t0, 1))
    json.dump(M, open(os.path.join(od, 'p046_replay_meta.json'), 'w'), indent=1, default=str)
    print(f'[p046 replay] {panel} done {M["secs"]}s identity', json.dumps(idn), 'src', src_n, flush=True)
    return M


def main():
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__     # runner・cell 19 と同じ主 rdkit
    cells = code_cells()
    only = sys.argv[1:] or list(PANELS)
    for p in only:
        run_panel(p, PANELS[p], cells, workers)


if __name__ == '__main__':
    main()
