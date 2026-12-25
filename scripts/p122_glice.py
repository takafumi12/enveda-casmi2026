"""PROP-122 段 1a の GL/ICE (GPU、.venv_fwd): h_c1′ の A の集合 (p122/smi/h_c1) の候補に GL・ICE の点を付ける。
問いの spectrum は旧 h_c1 と同じ (p096/panels/h/test.parquet) なので、旧 h_c1 の点 (p120/glice/h_c1/c00) を保存として流用し、
key (v3 の chem.score_key、a_out の key と同じ関数) が旧の候補の表 (p120/smi/h_c1) に無い候補だけを新しく付ける (p120_glice.do_lane の型)。
GL は旧で GL の付いた分子だけ、ICE は旧で ICE の付いた分子だけ (付けられない分子は新しい候補でも付かない、NB と同じ規則)。
identity control = 保存の点のある分子を 10 分子混ぜて付け直し、p119_add.control の線を越えたら exit 4 (ICE・GL の batch の揺れ、R2 (f))。
出力: data/processed/p122/glice/h_c1/c00/{gl_out,ice_out,control}.json (旧の点 ∪ 足し、h_c1′ の分子だけ、p120_feat が chunk として読む)
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p122_glice.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p114_spec as SP  # noqa: E402
from p119_add import control, _fin  # noqa: E402
from p120_glice import run, pkgs, H_TE  # noqa: E402

# PROP-123: env で保存の点・旧と新の候補の表・出力を差し替える (既定は PROP-122 のまま)
OLD = os.path.join(SP.PR, os.environ.get('P122G_OLD', 'p120/glice/h_c1/c00'))
OD = os.path.join(SP.PR, os.environ.get('P122G_OD', 'p122/glice/h_c1/c00'))
OLD_SMI = os.environ.get('P122G_OLDSMI', 'p120/smi/h_c1.parquet')
NEW_SMI = os.environ.get('P122G_NEWSMI', 'p122/smi/h_c1.parquet')
N_CONTROL = 10


def main():
    import pandas as pd
    import p071_replay as R
    if os.path.exists(os.path.join(OD, 'control.json')):
        print('[p122 glice] 済み', flush=True); return
    os.makedirs(OD, exist_ok=True)
    chem, ice_fuse, gl_fuse = R._mods()
    mk = chem.score_key
    GL = json.load(open(os.path.join(OLD, 'gl_out.json'))); ICE = json.load(open(os.path.join(OLD, 'ice_out.json')))
    app_gl = {m for m, d in GL.items() if any(_fin(v) for v in d.values())}
    app_ice = {m for m, d in ICE.items() if any(_fin(v) for v in d.values())}
    old = pd.read_parquet(os.path.join(SP.PR, OLD_SMI))
    old_keys = {(str(m), k) for m, k in zip(old.molecule_id, old.key)}
    A = pd.read_parquet(os.path.join(SP.PR, NEW_SMI))
    A = A[A.smiles.notna()]
    A['molecule_id'] = A.molecule_id.astype(str)
    mids = set(A.molecule_id)
    assert mids <= {str(m) for m in old.molecule_id}, 'h_c1′ の分子が旧 h_c1 に無い'
    new = A[[(m, k) not in old_keys for m, k in zip(A.molecule_id, A.key)]]
    ng = {m: g.smiles.tolist() for m, g in new.groupby('molecule_id') if m in app_gl}
    ni = {m: g.smiles.tolist() for m, g in new.groupby('molecule_id') if m in app_ice}
    rep = dict(mols=len(mids), cand=int(len(A)), new_cand=int(len(new)), new_mol=int(new.molecule_id.nunique()),
               need_gl_mol=len(ng), need_gl_cand=sum(map(len, ng.values())), need_ice_mol=len(ni), need_ice_cand=sum(map(len, ni.values())))
    print('[p122 glice]', json.dumps(rep), flush=True)
    cg = [m for m in sorted(app_gl & mids) if sum(_fin(v) for v in GL[m].values()) >= 5][:N_CONTROL]
    ci = [m for m in sorted(app_ice & mids) if sum(_fin(v) for v in ICE[m].values()) >= 5][:N_CONTROL]
    rg = {m: list(v) for m, v in ng.items()}
    for m in cg:
        rg[m] = sorted(set(rg.get(m, [])) | {c for c, v in GL[m].items() if _fin(v)})
    ri = {m: list(v) for m, v in ni.items()}
    for m in ci:
        ri[m] = sorted(set(ri.get(m, [])) | {c for c, v in ICE[m].items() if _fin(v)})
    te = pd.read_parquet(os.path.join(SP.PR, H_TE['h_c1']))
    te['molecule_id'] = te.molecule_id.astype(str)
    out_gl, out_ice = run(gl_fuse, ice_fuse, te, rg, ri, OD, pkgs(SP.spec('e180_400')))
    ctl = dict(gl=control(GL, out_gl, cg), ice=control(ICE, out_ice, ci))
    gl_add = {m: {s: out_gl[m][s] for s in cs if (out_gl.get(m) or {}).get(s) is not None} for m, cs in ng.items()}
    ice_add = {m: {s: out_ice[m][s] for s in cs if (out_ice.get(m) or {}).get(s) is not None} for m, cs in ni.items()}
    rep.update(scored_gl=sum(map(len, gl_add.values())), scored_ice=sum(map(len, ice_add.values())),
               control={k: {kk: vv for kk, vv in v.items() if kk not in ('control', 'blocked_old')} | dict(n_mol=len(v['control'])) for k, v in ctl.items()})
    print('[p122 glice]', json.dumps(rep), flush=True)
    bad = {k: dict(median_abs=v['median_abs'], frac_off=v['frac_off']) for k, v in ctl.items() if not v['identity_ok']}
    if bad:
        json.dump(dict(rep, control_full=ctl, stop=bad), open(os.path.join(OD, 'control_stop.json'), 'w'), indent=1)
        print('[p122 glice] STOP: identity control', json.dumps(bad), flush=True)
        raise SystemExit(4)
    assert rep['need_gl_cand'] + rep['need_ice_cand'] == 0 or rep['scored_gl'] + rep['scored_ice'] > 0, '新しい候補に GL も ICE も 0 件 (配線切れ)'
    # 旧の点 ∪ 足し (h_c1′ の分子だけ)。旧の点の候補が集合に居なくても p120_feat の突き合わせ (metric key) で外れるだけ
    mg = {m: dict(GL.get(m) or {}) | gl_add.get(m, {}) for m in mids if m in GL or m in gl_add}
    mi = {m: dict(ICE.get(m) or {}) | ice_add.get(m, {}) for m in mids if m in ICE or m in ice_add}
    json.dump(mg, open(os.path.join(OD, 'gl_out.json'), 'w'))
    json.dump(mi, open(os.path.join(OD, 'ice_out.json'), 'w'))
    json.dump(dict(rep, lane='h_c1p', chunk=0, source='旧 p120/glice/h_c1/c00 の点 + 新しい候補の足し'), open(os.path.join(OD, 'control.json'), 'w'), indent=1)
    print('[p122 glice] DONE', flush=True)


if __name__ == '__main__':
    main()
