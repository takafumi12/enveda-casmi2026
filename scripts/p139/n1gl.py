"""PROP-139 段 1 (.venv_fwd、GPU 1 枚): 提出 NB (casmi26-p137-src) の cell 24 の N1 の塊 (公開の N1A_MCE の逐語 + PROP-097 の後始末) を
逐語で取り出し (sha256 を記録、scripts/p097_gl.py の型)、δ の C の表と同じ候補の集合 (p134/smi/<lane>.parquet の SMILES の文字列) に回して、
[M+H]+ の無い陽イオンの分子 (N1p) の付け替えた proxy の GLACIER の raw の点を作る。

lane (値の前に固定):
  ev1                 : EV1 (主の腕 I の採点)
  h・h_c1             : C の学習の問い (記述の腕 R)
  mm2a_0〜2・mb32・e180_400・e180_rest1172 : 守り 3 つ (記述)
  ev1_sim・h_sim      : 模擬の N1p (I-sim・R-aug、記述)。MH ∧ [M+NH4]+ か [M-H2O+H]+ を持つ陽イオンの分子から [M+H]+ の行だけを抜き、
                        分子の id を 'sim:<mid>' にする (塊の H1 との衝突の除外に掛からないように)
NB から変えるのはパスと予算だけ (N1_WORK・ice_site・n1_gl_raw.json・N1_BUDGET → 40,000 s)。IS_RERUN=True (合成の n1x の検査は段 3 の smoke)。
塊の H1 の確かめ (GL_SCORES に点が 1 つ以上) には lane の実の H1 の点 (p134/glice/<lane>/creuse/gl_out.json) を渡す。
出力: data/processed/p139/n1gl/<lane>/{n1_gl_raw.json, exec.log, meta.json} と data/processed/p139/n1gl/<lane>.parquet (molecule_id, smiles, gl_px)、
      experiments/evidence/p139-n1gl/<lane>.json (数え)
--stage plan : GPU を使わず数えるだけ (lane ごとの N1p・模擬の対象・候補の数・proxy の本数) → experiments/evidence/p139-n1gl/plan.json
--stage run  : GPU
usage: scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p139/n1gl.py --stage plan
       CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p139/n1gl.py --stage run [--lane ev1 ...]
"""
import argparse, contextlib, copy, hashlib, io, json, math, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.dirname(HERE); ROOT = os.path.dirname(SC)
sys.path.insert(0, SC); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
NB = os.path.join(PR, 'kaggle_push/casmi26-p137-src/casmi26-p137.ipynb')
NB_CELL = 24
OUT = os.path.join(PR, 'p139/n1gl')
EV = os.path.join(ROOT, 'experiments/evidence/p139-n1gl')
BEGIN, END = '# [PROP-097 N1 塊 開始]', '# [PROP-097 N1 塊 終了]'
PROXY = {'[M+NH4]+', '[M-H2O+H]+'}
TE = {'ev1': 'p134/panels/ev1/test.parquet', 'h': 'p096/panels/h/test.parquet', 'h_c1': 'p096/panels/h/test.parquet',
      'mm2a_0': 'p111/judge/comp/mm2a_0/test.parquet', 'mm2a_1': 'p111/judge/comp/mm2a_1/test.parquet',
      'mm2a_2': 'p111/judge/comp/mm2a_2/test.parquet', 'mb32': 'p111/judge/comp/mb32/test.parquet',
      'e180_400': 'p033/panels/e180_400/test.parquet', 'e180_rest1172': 'p134/panels/e180_rest1172/test.parquet'}
SIM = {'ev1_sim': 'ev1', 'h_sim': 'h'}
ORDER = ['ev1', 'ev1_sim', 'h', 'h_c1', 'h_sim', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172']
T0 = time.time()


def log(*a):
    print(f'[p139 n1gl {time.time() - T0:.0f}s]', *a, flush=True)


def nb_block():
    nb = json.load(open(NB))
    s = ''.join(nb['cells'][NB_CELL]['source'])
    assert s.count(BEGIN) == 1 and s.count(END) == 1, 'cell 24 に N1 の塊が 1 つでない'
    blk = s[s.index(BEGIN):s.index(END) + len(END)]
    sha = hashlib.sha256(blk.encode('utf-8')).hexdigest()
    for old in ("'/kaggle/working/n1_work'", "'/kaggle/working/ice_site'", "'/kaggle/working/n1_work/n1_gl_raw.json'",
                "N1_BUDGET = 1200.0 if IS_RERUN else 600.0"):
        assert blk.count(old) == 1, old
    return blk, sha


def mol_type(T):
    """= p139/gate0_count.mol_type (.venv_fwd でも import できるように写す、式は同じ)"""
    pos = T.ionization_mode.astype(str).str.lower().str.startswith('pos')
    g = T.assign(pos=pos, mh=pos & (T.adduct == '[M+H]+'), px=pos & T.adduct.isin(PROXY)).groupby('molecule_id')
    a = g.agg(pos=('pos', 'any'), mh=('mh', 'any'), px=('px', 'any'))
    return pd.Series(np.where(a.mh, 'MH', np.where(a.px, 'N1p', np.where(a.pos, 'N1x', 'NEG'))), index=a.index)


def lane_inputs(lane):
    """(te, cands, 対象の分子の id の集合, 数え)。cands = {mid: [SMILES]} は p134/smi の文字列そのまま (C の表の GL の突き合わせと同じ)"""
    base = SIM.get(lane, lane)
    te = pd.read_parquet(os.path.join(PR, TE[base])); te['molecule_id'] = te.molecule_id.astype(str)
    S = pd.read_parquet(os.path.join(PR, 'p134/smi', f'{base}.parquet'), columns=['molecule_id', 'smiles'])
    S['molecule_id'] = S.molecule_id.astype(str)
    have = set(S.molecule_id)
    mt = mol_type(te[te.molecule_id.isin(have)])
    if lane in SIM:
        pos = te.ionization_mode.astype(str).str.lower().str.startswith('pos')
        pxm = set(te.molecule_id[pos & te.adduct.isin(PROXY)])
        tgt = sorted(set(mt.index[mt == 'MH']) & pxm)
        te = te[te.molecule_id.isin(tgt) & ~(pos & (te.adduct == '[M+H]+'))].copy()
        te['molecule_id'] = 'sim:' + te.molecule_id
        S = S[S.molecule_id.isin(tgt)].copy(); S['molecule_id'] = 'sim:' + S.molecule_id
        tgt = ['sim:' + m for m in tgt]
    else:
        tgt = sorted(mt.index[mt == 'N1p'])
        te = te[te.molecule_id.isin(tgt)].copy(); S = S[S.molecule_id.isin(tgt)]
    cands = {m: list(dict.fromkeys(g.smiles)) for m, g in S.groupby('molecule_id', sort=False)}
    pos = te.ionization_mode.astype(str).str.lower().str.startswith('pos')
    n_px = int((pos & te.adduct.isin(PROXY)).sum())
    st = dict(lane=lane, n_mol_lane=len(have), n_target=len(tgt), n_cand_rows=int(sum(map(len, cands.values()))),
              n_cand_median=float(np.median([len(v) for v in cands.values()])) if cands else 0.0, n_proxy_spectra=n_px,
              mtype_counts={k: int(v) for k, v in mt.value_counts().items()})
    return te, cands, set(tgt), st


def stage_plan(lanes):
    os.makedirs(EV, exist_ok=True)
    blk, sha = nb_block()
    rep = dict(prop='PROP-139', id='p139-n1gl', nb=os.path.relpath(NB, PR), cell=NB_CELL, block_sha256=sha, block_chars=len(blk), lanes={})
    for ln in lanes:
        _, _, _, st = lane_inputs(ln)
        rep['lanes'][ln] = st
        log(json.dumps(st, ensure_ascii=False))
    tot = sum(v['n_cand_rows'] for v in rep['lanes'].values())
    px = sum(v['n_proxy_spectra'] for v in rep['lanes'].values())
    rep['gpu_estimate'] = dict(pred=int(tot * 1.8 * 1.5), secs_at_77ps=round(tot * 1.8 * 1.5 / 77), proxy_spectra=px,
                               note='予測の数 ≈ 候補 × proxy の本数の平均 (~1.8) × merged CE の区分 (~1.5)、77 予測/s (p097-b3)。起動ごとに +1〜2 分 [計]')
    json.dump(rep, open(os.path.join(EV, 'plan.json'), 'w'), indent=1, ensure_ascii=False)
    log('plan', json.dumps(rep['gpu_estimate'], ensure_ascii=False))


def stage_run(lanes):
    import p114_spec as SP
    import p120_glice as G
    blk0, sha = nb_block()
    gpkg, ipkg, site, wheels = G.pkgs(SP.spec('e180_400'))
    sys.path.append(ipkg); sys.path.append(gpkg)
    import fuse as ice_fuse
    os.makedirs(EV, exist_ok=True)
    for lane in lanes:
        od = os.path.join(OUT, lane); raw = os.path.join(od, 'n1_gl_raw.json'); pq = os.path.join(OUT, f'{lane}.parquet')
        if os.path.exists(pq):
            log(lane, '既にある → 飛ばす'); continue
        os.makedirs(od, exist_ok=True)
        t0 = time.time()
        te, cands, tgt, st = lane_inputs(lane)
        assert len(cands) >= 0.95 * len(tgt), ('候補の無い対象の分子が多い', len(cands), len(tgt))
        if not tgt:                      # mb32 は N1p 0 (GPU を回さず空の表と数えだけ)
            json.dump(dict(st, note='対象 0'), open(os.path.join(EV, f'{lane}.json'), 'w'), indent=1, ensure_ascii=False)
            pd.DataFrame(dict(molecule_id=pd.Series(dtype=str), smiles=pd.Series(dtype=str), gl_px=pd.Series(dtype=float))).to_parquet(pq, index=False)
            log(lane, '対象 0'); continue
        h1 = json.load(open(os.path.join(PR, 'p134/glice', SIM.get(lane, lane), 'creuse/gl_out.json')))
        assert any(any(v is not None for v in (d or {}).values()) for d in h1.values()), 'H1 の点が空'
        assert not (set(h1) & tgt), '対象の分子に H1 の点がある'
        blk = (blk0.replace("'/kaggle/working/n1_work/n1_gl_raw.json'", repr(raw))
                   .replace("'/kaggle/working/n1_work'", repr(os.path.join(od, 'n1_work')))
                   .replace("'/kaggle/working/ice_site'", repr(site))
                   .replace("N1_BUDGET = 1200.0 if IS_RERUN else 600.0", "N1_BUDGET = 40000.0"))
        ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, sys=sys, time=time, T0=time.time(), hashlib=hashlib, subprocess=subprocess,
                  math=math, te=te.copy(), cands=cands, GL_SCORES=copy.deepcopy(h1), ICE_SCORES={}, IS_RERUN=True,
                  ice_fuse=ice_fuse, GL_PKG=gpkg, ICE_PKG=ipkg, sha256=lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(blk, f'p139-n1-{lane}', 'exec'), ns)
        L = buf.getvalue(); open(os.path.join(od, 'exec.log'), 'w').write(L)
        print(L[-2500:], flush=True)
        d = json.load(open(raw))
        assert d['health'].startswith('N1 OK'), ('塊が失敗', d['health'])
        assert (ns.get('N1_DRV') or {}).get('status') == 'ok', ('driver が ok でない (予算切れ等)', (ns.get('N1_DRV') or {}).get('status'))
        sel = set(d['mids'])
        rows = []
        half = []
        for m, sc in d['raw'].items():
            fin = [v for v in sc.values() if v is not None]
            if 0 < len(fin) < len(sc):
                half.append(m)
            for c, v in sc.items():
                rows.append((m, c, v))
        P = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'gl_px'])
        meta = dict(st, block_sha256=sha, health=d['health'], n1_selected=len(sel), scored=len(d['raw']),
                    target_not_selected=sorted(tgt - sel)[:20], n_target_not_selected=len(tgt - sel), selected_not_target=len(sel - tgt),
                    half_scored_mol=len(half), cand_rows_scored=int(P.gl_px.notna().sum()), cand_rows=len(P), stats=d['stats'],
                    driver={k: v for k, v in (ns.get('N1_DRV') or {}).items() if k in ('status', 'n_spec_covered', 'n_spec_merged', 'n_pred', 'n_pred_fail', 'seconds')},
                    secs=round(time.time() - t0, 1))
        json.dump(meta, open(os.path.join(od, 'meta.json'), 'w'), indent=1, default=str)
        json.dump(meta, open(os.path.join(EV, f'{lane}.json'), 'w'), indent=1, ensure_ascii=False, default=str)
        log(lane, json.dumps({k: v for k, v in meta.items() if k not in ('stats', 'target_not_selected')}, ensure_ascii=False, default=str))
        assert len(d['raw']) >= 1 or not tgt, ('点の付いた分子が 0 (配線切れと区別できない)', lane)
        P.to_parquet(pq + '.tmp', index=False); os.replace(pq + '.tmp', pq)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['plan', 'run'])
    ap.add_argument('--lane', action='append')
    a = ap.parse_args()
    ln = a.lane or ORDER
    assert set(ln) <= set(ORDER), ln
    dict(plan=stage_plan, run=stage_run)[a.stage](ln)
