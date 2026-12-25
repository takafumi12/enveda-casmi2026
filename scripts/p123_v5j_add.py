"""PROP-123 段 0c (v5_J−): BASE を e1_J− に差した再生で点の無かった GL/ICE/GL2 の候補に、p119_add (GPU、.venv_fwd) で点を付ける wrapper。
  need = v5jm_<ln> の再生の base の腕の need (c19 の ice・gl と XF の gl2) − v5j_<ln> の再生の need (v5 でも点が無かった候補は足さない = p119_add の規則)
  p119_add.OUT を data/processed/p123/v5j/add/v5jm_<ln>/r<k> に差し替えて呼ぶ (p119 の dir には書かない)。p119_add の identity control
  (配線の恒等: control の候補の |差| の中央値 < 1e-4 かつ |差| > 1e-3 の割合 ≤ 5%) が崩れたら exit 4 のまま止める
  足した点を r<k>/kwadd/{gl_work/gl_out.json, gl_work2/gl_out.json, ice_work/ice_out.json} に置く → p123_v5j_spec が v5jm_<ln> の kw_add に足す
  足す候補が 0 なら kwadd を作らず r<k>/converged に印 (chain は次の round を回さない)
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p123_v5j_add.py \
         --lane j_c1np --round 1 --meta5 <v5j の meta.json> --metam <v5jm の meta.json>
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p123_v5j_spec as VS  # noqa: E402  (p114_spec の差し替え、先に)
import p119_add as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lane', required=True)
    ap.add_argument('--round', type=int, required=True)
    ap.add_argument('--meta5', required=True)
    ap.add_argument('--metam', required=True)
    a = ap.parse_args()
    name = 'v5jm_' + a.lane
    rd = os.path.join(VS.V5J, 'add', name, f'r{a.round}')
    os.makedirs(rd, exist_ok=True)
    m5 = [x for x in json.load(open(a.meta5))['metas'] if x['arm'] == 'base'][0]
    mm = [x for x in json.load(open(a.metam))['metas'] if x['arm'] == 'base'][0]
    nm = os.path.join(rd, 'need_meta.json')
    json.dump(dict(metas=[dict(arm='base', need=m5['need']), dict(arm='jminus', need=mm['need'])]), open(nm, 'w'))
    A.OUT = rd
    sys.argv = [sys.argv[0], '--lane', name, '--meta', nm]
    A.main()
    od = os.path.join(rd, name)
    rep = json.load(open(os.path.join(od, 'control.json')))
    n = sum(rep.get(k, 0) for k in ('scored_gl', 'scored_gl2', 'scored_ice'))
    if n == 0:
        open(os.path.join(rd, 'converged'), 'w').write(json.dumps({k: v for k, v in rep.items() if k != 'control_full'}, default=str))
        print(f'[p123 v5j add] {name} r{a.round}: 足した点 0 → converged', flush=True)
        return
    kw = os.path.join(rd, 'kwadd')
    for src, dst in (('gl_out.json', 'gl_work/gl_out.json'), ('gl2_out.json', 'gl_work2/gl_out.json'), ('ice_out.json', 'ice_work/ice_out.json')):
        os.makedirs(os.path.dirname(os.path.join(kw, dst)), exist_ok=True)
        p = os.path.join(od, src)
        json.dump(json.load(open(p)) if os.path.exists(p) else {}, open(os.path.join(kw, dst), 'w'))
    print(f'[p123 v5j add] {name} r{a.round}: 足した点 {n} → {kw}', flush=True)


if __name__ == '__main__':
    main()
