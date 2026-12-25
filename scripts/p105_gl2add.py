"""PROP-105 の add (GPU、.venv_fwd): 再生の腕で 2 回目の GL (cell 26 の GL2) の点が無い候補に、NB と同じ gl_fuse.run_gl で点を付ける。
規則 experiments/evidence/p105-rule/rules.json の add。入力 = p105_replay_{d,p}.py の need.json (全腕の和)。
identity control: 点が既にある分子を ~10 (候補 ~100 本) 混ぜて付け直し、保存の値との差の最大と分子の中の順位の一致を記録。
  1 組でも順位が入れ替われば exit 4 (gl2_out.json は書かない)。
  p105-rule-amend (amend.json、10-27): 入れ替わった組の保存の値の差 |s_i − s_j| が同じ run の control の max_abs 未満なら許す (GPU の数値の揺れ)、
  max_abs 以上の差の組が 1 組でも入れ替われば止める。許した組は control.json の allowed に記録。
  線 D: GL_PKG・ice_site・wheels = capture の root の kroot (δ′4 の資産 casmi26-p103-assets)、保存物 = capture の cell 26 の GL2_SCORES
  線 P: p070_gate0.ASSET の casmi26-glacier・PANELS の ice_site (p071 stage gpu と同じ)、保存物 = p062/g01 の gl_out.json
出力: <out>/{gl2_out.json, control.json}
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p105_gl2add.py \\
         --line D --panel e180_400 --need data/processed/p105/replay_d/e180_400_r0/need.json --out data/processed/p105/add/d_e180_400
"""
import argparse, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)


def flip_pairs(a, b):
    """同じ候補の 2 組の点で、順が逆になる組 (i, j, 保存の差) の list (保存の側の同点は数えない)"""
    out = []
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            if a[i] != a[j] and (a[i] - a[j]) * (b[i] - b[j]) <= 0:
                out.append((i, j, abs(a[i] - a[j])))
    return out


def flips(a, b):
    return len(flip_pairs(a, b))


def main():
    import pandas as pd
    import p071_replay as R
    ap = argparse.ArgumentParser()
    ap.add_argument('--line', choices=['D', 'P'], required=True)
    ap.add_argument('--panel', required=True)
    ap.add_argument('--need', action='append', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--root', default=os.path.join(MAIN, 'processed/p104/t0'))
    ap.add_argument('--comp', default='')
    ap.add_argument('--n-control', type=int, default=10)
    a = ap.parse_args()
    _, ice_fuse, gl_fuse = R._mods()
    os.makedirs(a.out, exist_ok=True)
    assert not os.path.exists(os.path.join(a.out, 'gl2_out.json')), a.out
    if a.line == 'D':
        import p104_replay as P
        P.T0 = a.root
        SAVED = {k: dict(v) for k, v in (P.cap(a.panel, 26).get('GL2_SCORES') or {}).items()}
        kr = os.path.join(a.root, a.panel, 'kroot/kaggle')
        pkg = os.path.join(kr, 'input/casmi26-p103-assets/casmi26-glacier')
        site = os.path.join(kr, 'working/ice_site')
        wheels = os.path.join(kr, 'input/casmi26-p103-assets/casmi26-iceberg/wheels')
    else:
        import p070_gate0 as G
        SAVED = json.load(open(os.path.join(MAIN, 'processed/p062/g01', a.panel, 'gl_work/gl_out.json')))
        pkg = os.path.join(G.ASSET, 'casmi26-glacier')
        site = os.path.join(ROOT, G.PANELS[a.panel], G.WK, 'ice_site')
        wheels = os.path.join(G.ASSET, 'casmi26-iceberg', 'wheels')
    for p in (pkg, site, wheels):
        assert os.path.exists(p), p
    need = {}
    for p in a.need:
        for arm, d in json.load(open(p)).items():
            for m, cs in d.items():
                need.setdefault(m, set()).update(c for c in cs if c not in (SAVED.get(m) or {}))
    need = {m: sorted(v) for m, v in need.items() if v}
    assert need, '足す候補が 0 (配線か、add が要らない)'
    ctrl = [m for m, d in sorted(SAVED.items()) if m not in need and sum(v is not None and math.isfinite(v) for v in d.values()) >= 5][:a.n_control]
    assert len(ctrl) >= 3, f'control の分子が足りない {len(ctrl)}'
    comp = a.comp or os.path.join(MAIN, 'processed/p033/panels', a.panel)
    te = pd.read_parquet(os.path.join(comp, 'test.parquet'))
    te['molecule_id'] = te.molecule_id.astype(str)
    req = dict(need); req.update({m: sorted(SAVED[m]) for m in ctrl})
    te = te[te.molecule_id.isin(set(req))]
    items = ice_fuse.build_ice_input(te, req)
    items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]
    items = [it for it in items if it['spectra']]
    got_m = {it['mid'] for it in items}
    assert set(ctrl) <= got_m, 'control の分子に [M+H]+ が無い'
    out = gl_fuse.run_gl(pkg, items, workdir=os.path.join(a.out, 'gl_work'), device='cuda', budget_s=1e6, site=site, wheels=wheels)
    C = []
    for m in ctrl:
        cs = [c for c in SAVED[m] if SAVED[m][c] is not None and math.isfinite(SAVED[m][c]) and (out.get(m) or {}).get(c) is not None]
        s0, s1 = [SAVED[m][c] for c in cs], [out[m][c] for c in cs]
        C.append(dict(molecule_id=m, n=len(cs), max_abs=max(abs(x - y) for x, y in zip(s0, s1)), flips=flips(s0, s1),
                      pairs=[dict(c_i=cs[i], c_j=cs[j], saved_gap=g) for i, j, g in flip_pairs(s0, s1)]))
    cmax = max(c['max_abs'] for c in C)
    allowed = [dict(molecule_id=c['molecule_id'], **p) for c in C for p in c['pairs'] if p['saved_gap'] < cmax]
    blocked = [dict(molecule_id=c['molecule_id'], **p) for c in C for p in c['pairs'] if p['saved_gap'] >= cmax]
    n_need = sum(len(v) for v in need.values())
    add = {m: {c: (out.get(m) or {}).get(c) for c in cs} for m, cs in need.items()}
    n_sc = sum(v is not None for d in add.values() for v in d.values())
    rep = dict(line=a.line, panel=a.panel, pkg=pkg, need_mol=len(need), need_cand=n_need, items_mol=len(items) - len(ctrl),
               scored=n_sc, no_mh_mol=sorted(set(need) - got_m), control=C,
               control_max_abs=cmax, control_flips=sum(c['flips'] for c in C), control_cand=sum(c['n'] for c in C),
               amend='p105-rule-amend', allowed_flips=len(allowed), blocked_flips=len(blocked), allowed=allowed, blocked=blocked)
    json.dump(rep, open(os.path.join(a.out, 'control.json'), 'w'), indent=1)
    print('[p105 gl2add]', json.dumps({k: v for k, v in rep.items() if k not in ('control', 'allowed', 'blocked')}), flush=True)
    if allowed:
        print(f'[p105 gl2add] ALLOW (p105-rule-amend): {a.panel} で保存の差 < max_abs {cmax:.5f} の入れ替わり {len(allowed)} 組', allowed, flush=True)
    if blocked:
        print(f'[p105 gl2add] STOP: identity control で保存の差 ≥ max_abs の組が {len(blocked)} 組入れ替わる', blocked, flush=True)
        raise SystemExit(4)
    json.dump(add, open(os.path.join(a.out, 'gl2_out.json'), 'w'))
    print('[p105 gl2add] DONE', flush=True)


if __name__ == '__main__':
    main()
