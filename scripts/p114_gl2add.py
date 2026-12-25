"""PROP-114 段 2b の add (GPU、.venv_fwd): 腕の再生で XF の GL2 (2 回目の GL、top10) の点が無い候補に、NB と同じ gl_fuse.run_gl で点を付ける
(§3.4 の 6、p105_gl2add の型)。入力 = p114_replay の meta.json の metas[*].need.gl2 (全腕の和)。
保存物 (SAVED) = spec の GL2 (v5 = p112/runs/9c/<lane> の gl_work2/gl_out.json、MM2-A = p111/judge/runs/base ∪ new)。
GL_PKG・ice_site・wheels = その spec の run の kroot (v5 の資産 casmi26-p103-assets)。
identity control: 点が既にある分子を 10 混ぜて付け直し、保存の値との差の最大と順位の入れ替わりを記録 (p105-rule-amend と同じ: 保存の差 < control の
max_abs の入れ替わりは GPU の揺れとして許し、それ以上の差の組が 1 組でも入れ替われば exit 4、gl2_out.json は書かない)。
出力: data/processed/p114/add/<spec>/{gl2_out.json, control.json}
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p114_gl2add.py --spec e180_400 \\
         --meta data/processed/p114/replay/e180_400/map/meta.json [--meta ...]
"""
import argparse, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p114_spec as SP  # noqa: E402
from p105_gl2add import flip_pairs, flips  # noqa: E402


def saved_gl2(sp):
    S = {k: dict(v) for k, v in json.load(open(os.path.join(sp['kw'], 'gl_work2/gl_out.json'))).items()}
    for ka in sp['kw_add']:
        for m, d in json.load(open(os.path.join(ka, 'gl_work2/gl_out.json'))).items():
            tg = S.setdefault(m, {})
            for c, v in (d or {}).items():
                if tg.get(c) is None and v is not None:
                    tg[c] = v
    return S


def main():
    import pandas as pd
    import p071_replay as R
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--meta', action='append', required=True)
    ap.add_argument('--n-control', type=int, default=10)
    a = ap.parse_args()
    sp = SP.spec(a.spec)
    out_d = os.path.join(SP.OUT, 'add', a.spec)
    os.makedirs(out_d, exist_ok=True)
    assert not os.path.exists(os.path.join(out_d, 'gl2_out.json')), out_d
    _, ice_fuse, gl_fuse = R._mods()
    SAVED = saved_gl2(sp)
    kr = os.path.dirname(sp['kw'])
    pkg = os.path.join(kr, 'input/casmi26-p103-assets/casmi26-glacier')
    site = os.path.join(sp['kw'], 'ice_site')
    wheels = os.path.join(kr, 'input/casmi26-p103-assets/casmi26-iceberg/wheels')
    for p in (pkg, site, wheels):
        assert os.path.exists(p), p
    need = {}
    for p in a.meta:
        for x in json.load(open(p))['metas']:
            for m, cs in ((x.get('need') or {}).get('gl2') or {}).items():
                need.setdefault(m, set()).update(c for c in cs if (SAVED.get(m) or {}).get(c) is None)
    need = {m: sorted(v) for m, v in need.items() if v}
    assert need, '足す候補が 0 (配線か、add が要らない)'
    # control: 保存の点がある分子 (腕の欠けを足す分子と重なってよい — その分子は保存の候補と足す候補を一緒に付け直す)
    ctrl = [m for m, d in sorted(SAVED.items()) if sum(v is not None and math.isfinite(v) for v in d.values()) >= 5][:a.n_control]
    assert len(ctrl) >= 3, f'control の分子が足りない {len(ctrl)}'
    te = pd.read_parquet(os.path.join(sp['comp'], 'test.parquet'))
    te['molecule_id'] = te.molecule_id.astype(str)
    req = dict(need); req.update({m: sorted(set(SAVED[m]) | set(need.get(m, []))) for m in ctrl})
    te = te[te.molecule_id.isin(set(req))]
    items = ice_fuse.build_ice_input(te, req)
    items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]
    items = [it for it in items if it['spectra']]
    got_m = {it['mid'] for it in items}
    assert set(ctrl) <= got_m, 'control の分子に [M+H]+ が無い'
    out = gl_fuse.run_gl(pkg, items, workdir=os.path.join(out_d, 'gl_work'), device='cuda', budget_s=1e6, site=site, wheels=wheels)
    C = []
    for m in ctrl:
        cs = [c for c in SAVED[m] if SAVED[m][c] is not None and math.isfinite(SAVED[m][c]) and (out.get(m) or {}).get(c) is not None]
        s0, s1 = [SAVED[m][c] for c in cs], [out[m][c] for c in cs]
        C.append(dict(molecule_id=m, n=len(cs), max_abs=max(abs(x - y) for x, y in zip(s0, s1)), flips=flips(s0, s1),
                      pairs=[dict(c_i=cs[i], c_j=cs[j], saved_gap=g) for i, j, g in flip_pairs(s0, s1)]))
    cmax = max(c['max_abs'] for c in C)
    allowed = [dict(molecule_id=c['molecule_id'], **p) for c in C for p in c['pairs'] if p['saved_gap'] < cmax]
    blocked = [dict(molecule_id=c['molecule_id'], **p) for c in C for p in c['pairs'] if p['saved_gap'] >= cmax]
    add = {m: {c: (out.get(m) or {}).get(c) for c in cs} for m, cs in need.items()}
    rep = dict(spec=a.spec, pkg=pkg, need_mol=len(need), need_cand=sum(len(v) for v in need.values()), items_mol=len(got_m & set(need)),
               scored=sum(v is not None for d in add.values() for v in d.values()), no_mh_mol=sorted(set(need) - got_m), control=C,
               control_max_abs=cmax, control_flips=sum(c['flips'] for c in C), control_cand=sum(c['n'] for c in C),
               amend='p105-rule-amend の型', allowed_flips=len(allowed), blocked_flips=len(blocked), allowed=allowed, blocked=blocked)
    json.dump(rep, open(os.path.join(out_d, 'control.json'), 'w'), indent=1)
    print('[p114 gl2add]', json.dumps({k: v for k, v in rep.items() if k not in ('control', 'allowed', 'blocked', 'no_mh_mol')}), flush=True)
    if blocked:
        print(f'[p114 gl2add] STOP: identity control で保存の差 ≥ max_abs の組が {len(blocked)} 組入れ替わる', blocked, flush=True)
        raise SystemExit(4)
    json.dump(add, open(os.path.join(out_d, 'gl2_out.json'), 'w'))
    print('[p114 gl2add] DONE', flush=True)


if __name__ == '__main__':
    main()
