"""PROP-147 段 3: R_m の模擬の群を δ の lane `rm` の問い (panel: test・truth・meta) にする (CPU。scripts/p133/t_hx_panel.py の型)。

群の定義は R_m の模擬の器 (scripts/p136/ahmed/fe_v4/simulate_v1ctx.py の P136_SIM_MODE=m、scripts/p136/sim_m_dry.py の呼び方) から写す:
  stage draw (.venv_p136): 5,350 構造を seed 21 で Ctx.draw し直し、保存の群 (sim1x/rows_{0..5}_meta.parquet、17,907 群) と
    (sid, regime, qlib, qidx, ppm, target) が全部一致すること・c1 の戻す行の数と写しの数 (c1_readd・c1_copy) が一致することを assert。
    c1 の戻す行 (Ctx._c1_readd = 問いの library 以外の自分の行から写し R95 を除いた物) を保存する
  stage panel (.venv): 層は H の器の規則 (scripts/p147/b_cnt2.py): regime c1 → C1、c2 は COCONUT に居れば C2a、居なければ PubChem
    (pcreach2 の inpc) に居れば C2b、他は C3 (外す)。regime c3 の群は c2 の群と spectrum・隠し方が同じ (δ には pool から正解を落とす
    模擬が無い) ので重複として外す (全部が c2 の群の写しであることを assert)。e の側 = source holdx_e180 ∨ 問いの library が enveda-180
    (p147-rule の addenda)。隠し方は hx と同じ語彙: C2 = hide 'h' (構造の全行が UP1)、C1 = hide 'h_c1' (readd_rows だけ戻す)。
    前駆体 m/z は library の行のまま (模擬の ppm のずらしは meta.ppm に記録するだけ。hx・H の lane と同じ)
出力: data/processed/p147/rm/{draws.pkl, panel/{test,truth,meta}.parquet} (git 外)・experiments/evidence/p147-s3/rm_panel.json
  p133 と p147/feat_r の path には書かない (assert)
usage: scripts/run_limited.sh --cores 4 .venv_p136/bin/python scripts/p147/rm_panel.py --stage draw
       scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p147/rm_panel.py --stage panel
"""
import argparse, hashlib, json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
TAB = os.path.join(PR, 'p136/tab_m')
SIM = os.path.join(TAB, 'work/analysis/v1fe/sim1x')
OUT = os.path.join(PR, 'p147/rm'); PANEL = os.path.join(OUT, 'panel')
EV = os.path.join(ROOT, 'experiments/evidence/p147-s3')
for _p in (OUT, PANEL):   # 書き込み先の棚卸し (memory default-inventory-includes-write-targets)
    assert os.path.realpath(_p).startswith(os.path.realpath(os.path.join(PR, 'p147/rm'))), _p
    assert '/p133/' not in _p and '/p147/feat_r' not in _p, _p
SEED = 21


def load_meta():
    M = pd.concat([pd.read_parquet(os.path.join(SIM, f'rows_{i}_meta.parquet')) for i in range(6)], ignore_index=True)
    assert len(M) == 17907 and int(M.has_truth.sum()) == 13255, (len(M), int(M.has_truth.sum()))
    return M


def stage_draw():
    os.environ.update(P136_SIM_MODE='m', P136_SIDS_FILE=TAB + '/sim_m/sids.txt', P136_PPM_NPY=TAB + '/sim_m/ppm_pool.npy',
                      P136_ROW_EXCL=TAB + '/work/row_excl.npy')
    sys.path.insert(0, TAB + '/work/analysis/v1fe/code'); sys.path.insert(1, TAB + '/work/analysis/fe_v4')
    src = os.path.join(ROOT, 'scripts/p136/ahmed/fe_v4/simulate_v1ctx.py'); dst = TAB + '/work/analysis/fe_v4/simulate_v1ctx.py'
    assert open(src, 'rb').read() == open(dst, 'rb').read(), '模擬の器の写しが repo の版と違う'
    M = load_meta()
    os.chdir(TAB)
    import importlib.util
    spec = importlib.util.spec_from_file_location('sim', dst)
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    from casmi.library import Library
    from casmi.pool import Pool
    from casmi.engine import EngineCfg
    L = Library('work'); P = Pool('work')
    ctx = S.Ctx(L, P); ctx.scfg = EngineCfg(generate=True).search
    sids = np.array([int(x) for x in open(os.environ['P136_SIDS_FILE']).read().split()])
    assert len(sids) == 5350 and set(M.sid) <= set(sids.tolist())
    lim = int(os.environ.get('LIMIT', '0'))
    if lim:
        sids = np.sort(np.random.default_rng(0).choice(sids, lim, replace=False))
    G = {(int(r.sid), r.regime, int(r.qlib)): r for r in M.itertuples()}
    assert len(G) == len(M), '(sid, regime, qlib) が一意でない'
    # 模擬は候補 0 件の draw を群にしない (simulate_v1ctx.main) → drawlog の「draw の数・群の数」と sid ごとに照合
    DL = {}
    for i in range(6):
        for ln in open(os.path.join(SIM, f'rows_{i}_drawlog.txt')):
            a_, b_, c_ = map(int, ln.split()); assert a_ not in DL; DL[a_] = (b_, c_)
    assert len(DL) == 5350
    out = {}; nbad = 0; t0 = time.time(); seen = 0; nskip = 0
    for i, sid in enumerate(sids):
        qs = ctx.draw(int(sid), SEED, ['c1', 'c2', 'c3'])
        assert len(qs) == DL[int(sid)][0], ('draw の数が drawlog と違う', sid, len(qs), DL[int(sid)])
        assert sum((q['sid'], q['regime'], q['qlib']) in G for q in qs) == DL[int(sid)][1], ('群の数が drawlog と違う', sid)
        for q in qs:
            k = (q['sid'], q['regime'], q['qlib'])
            if k not in G:                             # 候補 0 件で群にならなかった draw
                nskip += 1
                continue
            r = G[k]; seen += 1
            ok = np.array_equal(np.asarray(r.qidx, np.int64), q['qidx']) and r.ppm == q['ppm'] and r.target == q['target']
            if q['regime'] == 'c1':
                ok &= (len(q['readd']) == r.c1_readd) and (q['n_copy'] == r.c1_copy)
                a = ctx.args(q); ex = a['exclude']; own = ctx.spec_idx(int(sid))
                assert (~ex[own]).sum() == len(q['readd']) and ex[q['qidx']].all()
            nbad += int(not ok)
            out[k] = dict(qidx=q['qidx'], readd=np.asarray(q.get('readd', []), np.int64), n_copy=int(q.get('n_copy', -1)),
                          own=ctx.spec_idx(int(sid)))
        if i % 500 == 0:
            print('[p147 rm draw]', i, f'{time.time() - t0:.0f}s', flush=True)
    exp = int(M.sid.isin(sids).sum())
    print('[p147 rm draw]', dict(sids=len(sids), draws=seen, expected=exp, mismatch=nbad, skipped_no_cand=nskip), flush=True)
    assert seen == exp and nbad == 0, ('保存の群と draw し直しが一致しない', seen, exp, nbad)
    if not lim:
        os.makedirs(OUT, exist_ok=True)
        pickle.dump(out, open(os.path.join(OUT, 'draws.pkl'), 'wb'))


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]


def stage_panel():
    sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
    import casmi.roles as CR
    from casmi import metric
    import ev1_panel as EP
    assert metric.rdkit_version_ok() and CR.ROLES_VERSION == 'roles_v2'
    M = load_meta()
    R = pd.read_parquet(os.path.join(PR, 'p147/b_cnt/pcreach2_m.parquet'))
    assert (R.sid.values == M.sid.values).all() and (R.regime.values == M.regime.values).all() and (R.target.values == M.target.values).all()
    M['inpc'] = R.inpc.values
    D = pickle.load(open(os.path.join(OUT, 'draws.pkl'), 'rb'))
    assert len(D) == len(M)
    st = pd.read_parquet(os.path.join(PR, 'p136/work_s/train_structs.parquet'), columns=['sid', 'key'])
    sid2key = dict(zip(st.sid, st.key)); M['key'] = M.sid.map(sid2key)
    assert M.key.notna().all()
    q = pd.read_parquet(os.path.join(TAB, 'sim_m/queries.parquet')).set_index('key')
    M['source'] = M.key.map(q.source); assert M.source.notna().all()
    rs = pd.read_parquet(os.path.join(PR, 'splits/roles_v2/structs.parquet'), columns=['key', 'in_coco', 'smiles_orig', 'group_id']).drop_duplicates('key').set_index('key')
    coco = M.key.map(rs.in_coco).fillna(False).astype(bool)
    pc = M.groupby('key').inpc.max(); inpc = M.key.map(pc)
    M['layer'] = np.where(M.regime == 'c1', 'C1', np.where(coco, 'C2a', np.where(inpc == 1, 'C2b', 'C3')))
    rep = dict(n_groups=int(len(M)), n_has_truth=int(M.has_truth.sum()), layer_all=M.layer.value_counts().to_dict())
    # c3 の群は c2 の群の写し (同じ sid・qlib・qidx・ppm)
    M['qk'] = [tuple(int(v) for v in x) for x in M.qidx]
    c2 = set(zip(M.sid[M.regime == 'c2'], M.qlib[M.regime == 'c2'], M.qk[M.regime == 'c2'], M.ppm[M.regime == 'c2']))
    c3 = M[M.regime == 'c3']
    assert all(k in c2 for k in zip(c3.sid, c3.qlib, c3.qk, c3.ppm)), 'c3 の群に c2 の写しでない物がある'
    rep['c3_dropped_as_c2_dup'] = int(len(c3))
    P = M[(M.regime != 'c3') & (M.layer != 'C3')].reset_index(drop=True)
    rep['c2_C3_dropped'] = int(((M.regime == 'c2') & (M.layer == 'C3')).sum())
    sp = pd.read_parquet(os.path.join(str(CR.RV), 'spectra.parquet'), columns=['row', 'library', 'excl', 'group_id'])
    assert (sp.row.values == np.arange(len(sp))).all()
    sm = pd.read_parquet(os.path.join(TAB, 'work/spec_meta.parquet'), columns=['sid', 'lib'])
    assert len(sm) == len(sp), 'tab_m の library の行と roles の行の数が違う'
    lib_name = sp.library.values; ex = sp.excl.values; Lsid = sm.sid.values; Llib = sm.lib.values
    ct = pd.crosstab(Llib, lib_name).astype(bool); assert (ct.sum(1) == 1).all()
    code2lib = {int(c): ct.columns[ct.loc[c].values][0] for c in ct.index}
    P['library'] = P.qlib.map(code2lib)
    P['e_side'] = (P.source == 'holdx_e180') | (P.library == 'enveda-180')
    key_rows = pd.DataFrame(dict(key=pd.Series(Lsid).map(sid2key).values, row=np.arange(len(Lsid)))).groupby('key').row.apply(np.array).to_dict()
    mids, readd, copyn, srows = [], [], [], []
    for r in P.itertuples():
        d = D[(int(r.sid), r.regime, int(r.qlib))]
        assert np.array_equal(d['qidx'], np.asarray(r.qidx, np.int64))
        own = np.asarray(d['own'], np.int64); kr = np.sort(key_rows[r.key])
        assert set(own.tolist()) <= set(kr.tolist()) and (ex[kr] == 'struct').all(), (r.sid, '構造の行が excl の struct でない')
        assert (ex[d['qidx']] == 'struct').all()
        rr = np.sort(d['readd']) if r.regime == 'c1' else np.zeros(0, np.int64)
        if r.regime == 'c1':
            assert len(rr) and set(rr.tolist()) <= set(own.tolist()) and not (set(rr.tolist()) & set(d['qidx'].tolist())), r.sid
            assert not np.isin(lib_name[rr], [r.library]).any()
        mids.append(f'Rm_{r.regime}_{r.sid}_{r.qlib}'); readd.append(rr.tolist()); copyn.append(d['n_copy']); srows.append(kr.tolist())
    P['molecule_id'] = mids; P['readd_rows'] = readd; P['n_copy'] = copyn; P['struct_rows'] = srows
    assert P.molecule_id.is_unique
    P['hide'] = np.where(P.regime == 'c1', 'h_c1', 'h'); P['side'] = 'struct'
    P['kind'] = 'rm' + P.layer.str.lower() + np.where(P.e_side, 'e', 'n')
    P['group_id'] = P.key.map(rs.group_id)
    pk = pd.DataFrame([(m, int(v)) for m, rr in zip(P.molecule_id, P.qidx) for v in rr], columns=['molecule_id', 'row'])
    df = EP.read_rows(pk.row.values)
    t = pk.merge(df[EP.COLS], left_on='row', right_index=True, how='left').rename(columns={'row': 'spectrum_id'})
    assert t.ms2_mzs.notna().all() and (t.ms2_mzs.map(len) > 0).all()
    t['spectrum_id'] = t.spectrum_id.astype('uint32')
    smi = rs.smiles_orig.reindex(P.key).values
    k2 = {s: metric.metric_key(s) for s in set(smi)}
    bad = [(m, k2[s], k) for m, s, k in zip(P.molecule_id, smi, P.key) if k2[s] != k]
    assert not bad, bad[:5]
    truth = pd.DataFrame(dict(molecule_id=P.molecule_id, smiles=smi, key=P.key.astype(str)))
    meta = P[['molecule_id', 'group_id', 'key', 'kind', 'side', 'layer', 'hide', 'library', 'source', 'readd_rows', 'struct_rows',
              'sid', 'qlib', 'regime', 'ppm', 'target', 'shard', 'gid', 'e_side', 'n_copy', 'has_truth', 'truth_gen']].copy()
    meta['ctx'] = np.nan; meta['copy_rows'] = [[] for _ in range(len(meta))]
    os.makedirs(PANEL, exist_ok=True)
    t.to_parquet(os.path.join(PANEL, 'test.parquet'), index=False)
    truth.to_parquet(os.path.join(PANEL, 'truth.parquet'), index=False)
    meta.to_parquet(os.path.join(PANEL, 'meta.parquet'), index=False)
    nq = t.groupby('molecule_id').size()
    rep.update(n_q=int(len(P)), n_spec=int(len(t)), n_struct=int(P.key.nunique()),
               by_layer_side=pd.crosstab(P.layer, P.e_side).rename(columns={False: 'n', True: 'e'}).to_dict(),
               spec_per_q=dict(q50=float(nq.median()), max=int(nq.max())), frac_mh=float((t.adduct == '[M+H]+').mean()),
               tims=float(t.instrument_type.astype(str).str.contains('tims', case=False).mean()),
               neg_only_q=float(t.groupby('molecule_id').ionization_mode.apply(lambda s: (s.astype(str) != 'positive').all()).mean()),
               c1_readd_q50=float(np.median([len(x) for x in readd if len(x)])),
               sha={f: sha(os.path.join(PANEL, f)) for f in ('test.parquet', 'truth.parquet', 'meta.parquet')},
               src_sha=dict(pcreach2_m=sha(os.path.join(PR, 'p147/b_cnt/pcreach2_m.parquet')), draws=sha(os.path.join(OUT, 'draws.pkl'))))
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'rm_panel.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print('[p147 rm panel]', json.dumps(rep, ensure_ascii=False, default=str), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['draw', 'panel'])
    a = ap.parse_args()
    stage_draw() if a.stage == 'draw' else stage_panel()
