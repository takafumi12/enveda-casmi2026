"""PROP-120 段 1b の GL/ICE の足し (GPU、.venv_fwd): A の集合 (A_a_inB) の候補で点の無いものに、NB と同じ gl_fuse.run_gl
([M+H]+ の spectrum だけ) と fuse.run_ice で点を付ける (p119_add の型)。候補の SMILES は p120_smi の表 (data/processed/p120/smi/<lane>.parquet)。
  9 lane: 点 = v5 の保存 (kw・kw_add の gl_work/gl_out.json・ice_work/ice_out.json) + p119/add/<lane>{,_r2,_r3}。保存の点に有限の値がある分子
          (v5 で GL・ICE の付いた分子 = NB の範囲) の、集合の候補で key (v3 の chem.score_key = a_out の key と同じ関数) が保存に無いものだけを足す。identity control = 点のある分子を
          10 分子混ぜて付け直し、p119_add.control の線 (中央値 < 1e-4 かつ |差| > 1e-3 の割合 ≤ 5%) を越えたら exit 4
  h・h_c1: 保存が無いので全候補。spectrum は p096/panels/h/test.parquet (train の問いの行)。GL は [M+H]+ の spectrum のある分子だけ、
          ICE は run_ice が扱える分子 (positive の [M+H]+・[M+Na]+) だけに付く (NB と同じ規則)。chunk (400 分子) ごとに書き、済みは飛ばす
出力: data/processed/p120/glice/<lane>[/<chunk>]/{gl_out,ice_out,control}.json (gl_out・ice_out は {mid: {smiles: score}} の足しだけ)
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p120_glice.py --lanes mb32,...
"""
import argparse, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p114_spec as SP  # noqa: E402
from p119_add import control, saved, _fin  # noqa: E402

OUT = os.path.join(SP.PR, 'p120/glice')
CHUNK = 400
# 保存の無い lane (全候補に付ける) と spectrum の出どころ。J-c1np は J-np の spectrum (p117_feat の j_c1 と同じ)
H_TE = {'h': 'p096/panels/h/test.parquet', 'h_c1': 'p096/panels/h/test.parquet', 'j_c1np': 'p096/panels/j_np/test.parquet',
        'j_c1x': 'p096/panels/j_alt/test.parquet',   # PROP-123: J-c1x は J-alt の spectrum (p117_feat の j_c1x と同じ)
        # PROP-130 段 1: J (c2) 3 set (集合に正解の分子だけ、redirect p130_redirect.env で p130 へ)
        'j_alt': 'p096/panels/j_alt/test.parquet', 'j_e180': 'p096/panels/j_e180/test.parquet', 'j_np': 'p096/panels/j_np/test.parquet'}
# PROP-134: env P120G_HTE_EXTRA='lane=<PR からの相対 path>,...' で H 型の lane (点は chunk、全候補) と spectrum を足す (既定は無し = 今のまま)
H_TE.update(dict(x.split('=', 1) for x in os.environ.get('P120G_HTE_EXTRA', '').split(',') if '=' in x))


def pkgs(sp):
    kr = os.path.dirname(sp['kw'])
    gpkg = os.path.join(kr, 'input/casmi26-p103-assets/casmi26-glacier')
    ipkg = os.path.join(kr, 'input/casmi26-p103-assets/casmi26-iceberg')
    site = os.path.join(sp['kw'], 'ice_site')
    wheels = os.path.join(ipkg, 'wheels')
    for p in (gpkg, ipkg, site, wheels):
        assert os.path.exists(p), p
    return gpkg, ipkg, site, wheels


def lane_saved(lane):
    sp = SP.spec(lane)
    GL, ICE = saved(sp, 'gl_work/gl_out.json'), saved(sp, 'ice_work/ice_out.json')
    app_gl = {m for m, d in GL.items() if any(_fin(v) for v in (d or {}).values())}
    app_ice = {m for m, d in ICE.items() if any(_fin(v) for v in (d or {}).values())}
    for sfx in ('', '_r2', '_r3'):
        for D, nm in ((GL, 'gl_out.json'), (ICE, 'ice_out.json')):
            f = os.path.join(SP.PR, 'p119/add', lane + sfx, nm)
            if os.path.exists(f):
                for m, d in json.load(open(f)).items():
                    tg = D.setdefault(str(m), {})
                    for c, v in (d or {}).items():
                        if tg.get(c) is None and v is not None:
                            tg[c] = v
    return sp, GL, ICE, app_gl, app_ice


def run(gl_fuse, ice_fuse, te, ng, ni, od, P):
    gpkg, ipkg, site, wheels = P
    out_gl, out_ice = {}, {}
    if ng:
        items = ice_fuse.build_ice_input(te[te.molecule_id.isin(set(ng))], ng)
        items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]
        items = [it for it in items if it['spectra']]
        if items:
            out_gl = gl_fuse.run_gl(gpkg, items, workdir=os.path.join(od, 'gl_work'), device='cuda', budget_s=1e6, site=site, wheels=wheels)
    if ni:
        items = [it for it in ice_fuse.build_ice_input(te[te.molecule_id.isin(set(ni))], ni) if it['spectra']]
        if items:
            out_ice = ice_fuse.run_ice(ipkg, items, workdir=os.path.join(od, 'ice_work'), device='cuda', budget_s=1e6, site=site)
    return out_gl, out_ice


def do_lane(lane, R, n_control):
    import pandas as pd
    od = os.path.join(OUT, lane)
    if os.path.exists(os.path.join(od, 'control.json')):
        print('[p120 glice] 済み', lane, flush=True); return
    os.makedirs(od, exist_ok=True)
    chem, ice_fuse, gl_fuse = R._mods()
    mk = chem.score_key          # a_out の key と同じ関数 (p117_feat が v3 の chem.score_key で付けた、_mods が memo 済み)
    sp, GL, ICE, app_gl, app_ice = lane_saved(lane)
    A = pd.read_parquet(os.path.join(SP.PR, 'p120/smi', f'{lane}.parquet'))
    A = A[A.smiles.notna()]
    kg = {m: {mk(s) for s, v in d.items() if _fin(v)} for m, d in GL.items()}
    ki = {m: {mk(s) for s, v in d.items() if _fin(v)} for m, d in ICE.items()}
    ng, ni = {}, {}
    for m, k, s in zip(A.molecule_id.values, A.key.values, A.smiles.values):
        m = str(m)
        if m in app_gl and k not in kg.get(m, ()):
            ng.setdefault(m, []).append(s)
        if m in app_ice and k not in ki.get(m, ()):
            ni.setdefault(m, []).append(s)
    rep = dict(lane=lane, need_gl_mol=len(ng), need_gl_cand=sum(map(len, ng.values())), need_ice_mol=len(ni), need_ice_cand=sum(map(len, ni.values())))
    print('[p120 glice]', json.dumps(rep), flush=True)
    cg = [m for m in sorted(app_gl) if sum(_fin(v) for v in GL[m].values()) >= 5][:n_control]
    ci = [m for m in sorted(app_ice) if sum(_fin(v) for v in ICE[m].values()) >= 5][:n_control]
    rg = {m: list(v) for m, v in ng.items()}
    for m in cg:
        rg[m] = sorted(set(rg.get(m, [])) | {c for c, v in GL[m].items() if _fin(v)})
    ri = {m: list(v) for m, v in ni.items()}
    for m in ci:
        ri[m] = sorted(set(ri.get(m, [])) | {c for c, v in ICE[m].items() if _fin(v)})
    te = pd.read_parquet(os.path.join(sp['comp'], 'test.parquet'))
    te['molecule_id'] = te.molecule_id.astype(str)
    out_gl, out_ice = run(gl_fuse, ice_fuse, te, rg, ri, od, pkgs(sp))
    ctl = {}
    if cg:
        ctl['gl'] = control(GL, out_gl, cg)
    if ci:
        ctl['ice'] = control(ICE, out_ice, ci)
    gl_add = {m: {s: out_gl[m][s] for s in cs if (out_gl.get(m) or {}).get(s) is not None} for m, cs in ng.items()}
    ice_add = {m: {s: out_ice[m][s] for s in cs if (out_ice.get(m) or {}).get(s) is not None} for m, cs in ni.items()}
    rep.update(scored_gl=sum(map(len, gl_add.values())), scored_ice=sum(map(len, ice_add.values())),
               control={k: {kk: vv for kk, vv in v.items() if kk not in ('control', 'blocked_old')} | dict(n_mol=len(v['control'])) for k, v in ctl.items()})
    print('[p120 glice]', json.dumps(rep), flush=True)
    bad = {k: dict(median_abs=v['median_abs'], frac_off=v['frac_off']) for k, v in ctl.items() if not v['identity_ok']}
    if bad:
        json.dump(dict(rep, control_full=ctl, stop=bad), open(os.path.join(od, 'control_stop.json'), 'w'), indent=1)
        print('[p120 glice] STOP: identity control', json.dumps(bad), flush=True)
        raise SystemExit(4)
    json.dump(gl_add, open(os.path.join(od, 'gl_out.json'), 'w'))
    json.dump(ice_add, open(os.path.join(od, 'ice_out.json'), 'w'))
    json.dump(dict(rep, control_full=ctl), open(os.path.join(od, 'control.json'), 'w'), indent=1)


def do_h(lane, R):
    import pandas as pd
    _, ice_fuse, gl_fuse = R._mods()
    P = pkgs(SP.spec('e180_400'))
    A = pd.read_parquet(SP.rp(f'p120/smi/{lane}.parquet'))           # PROP-123: redirect (既定は恒等)
    A = A[A.smiles.notna()]
    te = pd.read_parquet(os.path.join(SP.PR, H_TE[lane]))
    te['molecule_id'] = te.molecule_id.astype(str)
    cands = {}
    for m, s in zip(A.molecule_id.values, A.smiles.values):
        cands.setdefault(str(m), []).append(s)
    mids = sorted(cands)
    sk, sn = map(int, os.environ.get('P120G_SHARD', '0/1').split('/'))   # PROP-130: chunk を k/n に分けて別の GPU で (既定は全部)
    for ci, i in enumerate(range(0, len(mids), CHUNK)):
        if ci % sn != sk:
            continue
        od = os.path.join(SP.rp(f'p120/glice/{lane}'), f'c{ci:02d}')   # 既定は OUT/lane と同じ
        if os.path.exists(os.path.join(od, 'control.json')):
            print('[p120 glice] 済み', lane, ci, flush=True); continue
        os.makedirs(od, exist_ok=True)
        sub = {m: cands[m] for m in mids[i:i + CHUNK]}
        out_gl, out_ice = run(gl_fuse, ice_fuse, te, sub, sub, od, P)
        gl_add = {m: {s: v for s, v in (out_gl.get(m) or {}).items() if v is not None} for m in sub}
        ice_add = {m: {s: v for s, v in (out_ice.get(m) or {}).items() if v is not None} for m in sub}
        rep = dict(lane=lane, chunk=ci, mols=len(sub), cand=sum(map(len, sub.values())),
                   gl_mol=sum(1 for d in gl_add.values() if d), gl_cand=sum(map(len, gl_add.values())),
                   ice_mol=sum(1 for d in ice_add.values() if d), ice_cand=sum(map(len, ice_add.values())))
        print('[p120 glice]', json.dumps(rep), flush=True)
        assert rep['gl_cand'] + rep['ice_cand'] > 0, f'{lane} c{ci}: GL も ICE も 0 件 (配線切れ)'
        json.dump(gl_add, open(os.path.join(od, 'gl_out.json'), 'w'))
        json.dump(ice_add, open(os.path.join(od, 'ice_out.json'), 'w'))
        json.dump(rep, open(os.path.join(od, 'control.json'), 'w'), indent=1)


def main():
    import p071_replay as R
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', required=True)
    ap.add_argument('--n-control', type=int, default=10)
    a = ap.parse_args()
    for lane in a.lanes.split(','):
        if lane in H_TE:
            do_h(lane, R)
        else:
            do_lane(lane, R, a.n_control)
    print('[p120 glice] DONE', flush=True)


if __name__ == '__main__':
    main()
