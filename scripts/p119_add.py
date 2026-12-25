"""PROP-119 段 1a の GL/ICE/GL2 の足し (GPU、.venv_fwd): 腕の再生で点の無かった候補 (p119_alpha の meta.json の need、全腕の和) に、
NB と同じ gl_fuse.run_gl ([M+H]+ の spectrum) と ice_fuse.run_ice で点を付ける (p114_gl2add・p071_replay stage gpu の型)。
  GL : need の gl12 (c12 の PC の並べ替え) ∪ gl (c19) ∪ gl2 (XF) の候補を 1 回の run_gl で。gl_out = 保存の GL に有限の点がある分子の
       gl12 ∪ gl、gl2_out = 保存の GL2 に有限の点がある分子の gl2 (GL2 は NB でも同じ run_gl・同じ spectrum)
  ICE: need の ice12 ∪ ice の候補 (保存の ICE に有限の点がある分子だけ = v5 で ICE の付いた分子の範囲を広げない)
identity control: 点が既にある分子を GL・GL2・ICE それぞれ 10 分子混ぜて付け直し、保存の値との差を比べる。
  止める線 (p119-rule の amend 2、11-01): 配線の恒等 = control の候補の |差| の中央値 < 1e-4 かつ |差| > 1e-3 の割合 ≤ 5% (model ごと)。
  越えたら exit 4 (出力も control.json も書かず control_stop.json だけ)。差の最大・入れ替わりの組 (旧の線 = 保存の差 ≥ max_abs) は
  batch の組の揺れとして記録だけ: GLACIER の点は同じ入力なら再現する (差 0) が、同じ run に入る他の候補・分子 (batch の組) で
  一部の候補が最大 ~0.1 動く (mb32 の mb_ALOKGBOHBCZWBY で確認)。NB の run にも同じ揺れがあり、再生の器の誤りではない
出力: data/processed/p119/add/<lane>/{gl_out,gl2_out,ice_out,control}.json
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p119_add.py --lane e180_400 \\
         --meta data/processed/p119/replay/e180_400/need/meta.json
"""
import argparse, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p114_spec as SP  # noqa: E402
from p105_gl2add import flip_pairs, flips  # noqa: E402

OUT = os.path.join(SP.PR, os.environ.get('P119_OUT', 'p119'), 'add')   # PROP-121: P119_OUT=p121 で出力先を替える
TOL_MED, TOL_OFF, MAX_FRAC_OFF = 1e-4, 1e-3, 0.05   # 配線の恒等の線 (amend 2)


def _fin(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def saved(sp, rel):
    S = {k: dict(v) for k, v in json.load(open(os.path.join(sp['kw'], rel))).items()}
    for ka in sp['kw_add']:
        for m, d in json.load(open(os.path.join(ka, rel))).items():
            tg = S.setdefault(m, {})
            for c, v in (d or {}).items():
                if tg.get(c) is None and v is not None:
                    tg[c] = v
    return S


def control(SAVED, out, ctrl):
    C = []
    for m in ctrl:
        cs = [c for c in SAVED[m] if _fin(SAVED[m][c]) and _fin((out.get(m) or {}).get(c))]
        if len(cs) < 2:
            continue
        s0, s1 = [SAVED[m][c] for c in cs], [out[m][c] for c in cs]
        C.append(dict(molecule_id=m, n=len(cs), max_abs=max(abs(x - y) for x, y in zip(s0, s1)), flips=flips(s0, s1),
                      absd=[abs(x - y) for x, y in zip(s0, s1)],
                      pairs=[dict(c_i=cs[i], c_j=cs[j], saved_gap=g) for i, j, g in flip_pairs(s0, s1)]))
    assert len(C) >= 3, f'control の分子が足りない {len(C)}'
    cmax = max(c['max_abs'] for c in C)
    # 旧の線 (記録だけ): 保存の差 ≥ max_abs の組の入れ替わり = batch の組の揺れ
    blocked_old = [dict(molecule_id=c['molecule_id'], **p) for c in C for p in c['pairs'] if p['saved_gap'] >= cmax]
    ds = sorted(d for c in C for d in c['absd'])
    med = ds[len(ds) // 2]
    frac_off = sum(d > TOL_OFF for d in ds) / len(ds)
    ok = med < TOL_MED and frac_off <= MAX_FRAC_OFF
    for c in C:
        c.pop('absd')
    return dict(control=C, max_abs=cmax, flips=sum(c['flips'] for c in C), n_cand=len(ds), median_abs=med, frac_off=frac_off,
                identity_ok=ok, blocked_old=blocked_old)


def main():
    import pandas as pd
    import p071_replay as R
    ap = argparse.ArgumentParser()
    ap.add_argument('--lane', required=True)
    ap.add_argument('--meta', action='append', required=True)
    ap.add_argument('--n-control', type=int, default=10)
    ap.add_argument('--out-tag', default='')
    a = ap.parse_args()
    sp = SP.spec(a.lane)
    od = os.path.join(OUT, a.lane + (('_' + a.out_tag) if a.out_tag else ''))
    os.makedirs(od, exist_ok=True)
    assert not os.path.exists(os.path.join(od, 'control.json')), od
    _, ice_fuse, gl_fuse = R._mods()
    GL, GL2, ICE = saved(sp, 'gl_work/gl_out.json'), saved(sp, 'gl_work2/gl_out.json'), saved(sp, 'ice_work/ice_out.json')
    kr = os.path.dirname(sp['kw'])
    gpkg = os.path.join(kr, 'input/casmi26-p103-assets/casmi26-glacier')
    ipkg = os.path.join(kr, 'input/casmi26-p103-assets/casmi26-iceberg')
    site = os.path.join(sp['kw'], 'ice_site')
    wheels = os.path.join(ipkg, 'wheels')
    for p in (gpkg, ipkg, site, wheels):
        assert os.path.exists(p), p
    need = {k: {} for k in ('gl12', 'gl', 'gl2', 'ice12', 'ice')}
    bneed = {k: {} for k in need}   # base の欠け (v5 でも点が無かった候補) は足さない: 足すと base の値が変わる
    for p in a.meta:
        for x in json.load(open(p))['metas']:
            tg = bneed if x['arm'] == 'base' else need
            for k in need:
                for m, cs in ((x.get('need') or {}).get(k) or {}).items():
                    tg[k].setdefault(m, set()).update(cs)
    assert any(x['arm'] == 'base' for p in a.meta for x in json.load(open(p))['metas']), 'meta に base の腕が無い'
    excl = {}
    for dk, ks in (('GL', ('gl12', 'gl')), ('GL2', ('gl2',)), ('ICE', ('ice12', 'ice'))):
        for k in ks:
            for m, cs in bneed[k].items():
                excl.setdefault(dk, {}).setdefault(m, set()).update(cs)
    n_excl = 0
    for dk, ks in (('GL', ('gl12', 'gl')), ('GL2', ('gl2',)), ('ICE', ('ice12', 'ice'))):
        for k in ks:
            for m in list(need[k]):
                e = (excl.get(dk) or {}).get(m, set())
                n_excl += len(need[k][m] & e)
                need[k][m] = need[k][m] - e
    has = lambda D, m: any(_fin(v) for v in (D.get(m) or {}).values())
    ng = {}   # GL の run の候補
    for k, D in (('gl12', GL), ('gl', GL), ('gl2', GL2)):
        for m, cs in need[k].items():
            if has(D, m):
                ng.setdefault(m, set()).update(c for c in cs if (D.get(m) or {}).get(c) is None)
    ni = {}
    for k in ('ice12', 'ice'):
        for m, cs in need[k].items():
            if has(ICE, m):
                ni.setdefault(m, set()).update(c for c in cs if ICE[m].get(c) is None)
    ng = {m: sorted(v) for m, v in ng.items() if v}
    ni = {m: sorted(v) for m, v in ni.items() if v}
    rep = dict(lane=a.lane, need_gl_mol=len(ng), need_gl_cand=sum(map(len, ng.values())), need_ice_mol=len(ni), need_ice_cand=sum(map(len, ni.values())),
               need_raw={k: sum(map(len, v.values())) for k, v in need.items()}, n_excluded_base_missing=n_excl)
    print('[p119 add]', json.dumps(rep), flush=True)
    if not (ng or ni):   # 足す候補が無い (前の round で埋まった)。need の生の数は rep に残す
        json.dump(dict(rep, note='足す候補 0'), open(os.path.join(od, 'control.json'), 'w'), indent=1)
        print('[p119 add] 足す候補 0 — DONE', flush=True)
        return
    te = pd.read_parquet(os.path.join(sp['comp'], 'test.parquet'))
    te['molecule_id'] = te.molecule_id.astype(str)
    ctl = {}
    out_gl = {}
    if ng:
        cg = [m for m in sorted(GL) if sum(_fin(v) for v in GL[m].values()) >= 5][:a.n_control]
        cg2 = [m for m in sorted(GL2) if sum(_fin(v) for v in GL2[m].values()) >= 5][:a.n_control]
        req = {m: list(v) for m, v in ng.items()}
        for m in cg:
            req[m] = sorted(set(req.get(m, [])) | set(GL[m]))
        for m in cg2:
            req[m] = sorted(set(req.get(m, [])) | set(GL2[m]))
        tt = te[te.molecule_id.isin(set(req))]
        items = ice_fuse.build_ice_input(tt, req)
        items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]
        items = [it for it in items if it['spectra']]
        out_gl = gl_fuse.run_gl(gpkg, items, workdir=os.path.join(od, 'gl_work'), device='cuda', budget_s=1e6, site=site, wheels=wheels)
        ctl['gl'] = control(GL, out_gl, cg)
        ctl['gl2'] = control(GL2, out_gl, cg2)
    out_ice = {}
    if ni:
        ci = [m for m in sorted(ICE) if sum(_fin(v) for v in ICE[m].values()) >= 5][:a.n_control]
        req = {m: list(v) for m, v in ni.items()}
        for m in ci:
            req[m] = sorted(set(req.get(m, [])) | set(ICE[m]))
        tt = te[te.molecule_id.isin(set(req))]
        items = [it for it in ice_fuse.build_ice_input(tt, req) if it['spectra']]
        out_ice = ice_fuse.run_ice(ipkg, items, workdir=os.path.join(od, 'ice_work'), device='cuda', budget_s=1e6, site=site)
        ctl['ice'] = control(ICE, out_ice, ci)
    gl_add, gl2_add, ice_add = {}, {}, {}
    for k, D, tgt in (('gl12', GL, gl_add), ('gl', GL, gl_add), ('gl2', GL2, gl2_add)):
        for m, cs in need[k].items():
            if has(D, m):
                for c in cs:
                    v = (out_gl.get(m) or {}).get(c)
                    if D[m].get(c) is None and v is not None:
                        tgt.setdefault(m, {})[c] = v
    for k in ('ice12', 'ice'):
        for m, cs in need[k].items():
            if has(ICE, m):
                for c in cs:
                    v = (out_ice.get(m) or {}).get(c)
                    if ICE[m].get(c) is None and v is not None:
                        ice_add.setdefault(m, {})[c] = v
    rep.update(scored_gl=sum(map(len, gl_add.values())), scored_gl2=sum(map(len, gl2_add.values())), scored_ice=sum(map(len, ice_add.values())),
               control={k: {kk: vv for kk, vv in v.items() if kk != 'control'} | dict(n_mol=len(v['control'])) for k, v in ctl.items()})
    print('[p119 add]', json.dumps({k: v for k, v in rep.items() if k != 'control'}),
          json.dumps({k: dict(max_abs=v['max_abs'], flips=v['flips'], median_abs=v['median_abs'], frac_off=round(v['frac_off'], 4),
                              n_cand=v['n_cand'], ok=v['identity_ok'], blocked_old=len(v['blocked_old'])) for k, v in ctl.items()}), flush=True)
    bad = {k: dict(median_abs=v['median_abs'], frac_off=v['frac_off']) for k, v in ctl.items() if not v['identity_ok']}
    if bad:
        json.dump(dict(rep, control_full=ctl, stop=bad), open(os.path.join(od, 'control_stop.json'), 'w'), indent=1)
        print(f'[p119 add] STOP: identity control で配線の恒等が崩れた (中央値 ≥ {TOL_MED} か |差| > {TOL_OFF} の割合 > {MAX_FRAC_OFF}) {json.dumps(bad)}', flush=True)
        raise SystemExit(4)
    for nm, d in (('gl_out.json', gl_add), ('gl2_out.json', gl2_add), ('ice_out.json', ice_add)):
        if d:
            json.dump(d, open(os.path.join(od, nm), 'w'))
    json.dump(dict(rep, control_full=ctl), open(os.path.join(od, 'control.json'), 'w'), indent=1)   # 済みの印 (chain が見る) は最後に
    print('[p119 add] DONE', flush=True)


if __name__ == '__main__':
    main()
