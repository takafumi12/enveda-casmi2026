"""PROP-067 offline smoke (提出物そのもの): push する NB から PREP・cell 15 の置き換え行・HEALTH を取り出して手元で exec する。**.venv_fwd、GPU**。

1. NB のセルが p067_nbcells の文字列と一致し、cell 15 の GL_PKG の行が置き換わっていること
2. PREP を exec (find は手元の Dataset の置き場を探す、/kaggle/working は一時 dir に) → 写した package の ckpt/glacier.pt が FT の sha256
3. 写した package (既定の ckpt = FT) で E180 400 の GL を回し、評価の F25_s1 の点 (gl_runner --ckpt で付けた点) と一致 (= 本番の点 = 判定の点)
4. HEALTH を exec → HEALTH_OK。故障注入 3 種 (重みの sha256 違い・GL_PKG が公式のまま・GL の点 0 分子) で必ず止まる
5. FT の ckpt の hparams の key と型が攻めの glacier.pt と同じ (Kaggle の torch.load(weights_only=True) で読める形)
出力: experiments/evidence/p067-nb/smoke.json
実行: CUDA_VISIBLE_DEVICES=<空き> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p067_smoke.py
"""
import glob, json, os, shutil, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p067_nbcells import PREP, C15_NEW, C15_OLD, HEALTH, FT_SHA

AS = os.path.join(ROOT, 'data/processed/kaggle_assets')
GL_SRC = os.path.join(AS, 'casmi26-p026-b420-assets/casmi26-glacier')
ICE_PKG = os.path.join(AS, 'casmi26-p026-b420-assets/casmi26-iceberg')
FT_DS = os.path.join(AS, 'casmi26-p067-glacier-ft')
NB = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p067-src/casmi26-p067.ipynb')
SITE = os.path.join(ROOT, 'data/processed/p059/local/e180_400/kroot/kaggle/working/ice_site')
EV = os.path.join(ROOT, 'experiments/evidence/p067-nb')


def local_find(pattern):
    roots = {'casmi26-glacier/**/gl_runner.py': os.path.join(GL_SRC, 'gl_runner.py'),
             'casmi26-p067-glacier-ft/**/glacier_ft.pt': os.path.join(FT_DS, 'glacier_ft.pt')}
    p = roots.get(pattern)
    if p is None or not os.path.exists(p):
        raise FileNotFoundError(pattern)
    return p


def main():
    import torch
    assert os.environ.get('CUDA_VISIBLE_DEVICES') not in (None, '', '0')
    rep = {}
    cells = [''.join(c['source']) for c in json.load(open(NB))['cells'] if c['cell_type'] == 'code']
    rep['nb_has_prep'] = sum(c == PREP for c in cells) == 1
    rep['nb_has_health'] = sum(c == HEALTH for c in cells) == 1
    rep['nb_c15_replaced'] = sum(C15_NEW in c for c in cells) == 1 and not any(C15_OLD in c for c in cells)
    i_prep = cells.index(PREP)
    rep['order_prep_c15_health'] = (C15_NEW in cells[i_prep + 1]) and cells[i_prep + 2] == HEALTH
    assert all(rep.values()), rep
    tmp = tempfile.mkdtemp(prefix='p067_smoke_')
    prep = PREP.replace('/kaggle/working', tmp)
    health = HEALTH.replace('/kaggle/working', tmp)
    sys.path.insert(0, GL_SRC)
    import gl_fuse
    ns = dict(os=os, json=json, find=local_find)
    exec(compile(prep, 'p067_prep', 'exec'), ns)
    pkg = ns['P67_GL_PKG']
    rep['pkg'] = pkg
    rep['pkg_ckpt_sha_ok'] = ns['_sha67'](os.path.join(pkg, 'ckpt/glacier.pt')) == FT_SHA
    # 3. 写した package の既定の ckpt で GL を回し、評価の F25_s1 の点と比べる
    items = json.load(open(os.path.join(ROOT, 'data/processed/p067/eval/items_e180_400.json')))
    t0 = time.time()
    res = gl_fuse.run_gl(pkg, items, workdir=os.path.join(tmp, 'gl_work'), device='cuda', budget_s=4000, site=SITE,
                         wheels=os.path.join(ICE_PKG, 'wheels'), python=sys.executable, log=None)
    ref = json.load(open(os.path.join(ROOT, 'data/processed/p067/gl/F25_s1/e180_400/gl_out.json')))
    off = json.load(open(os.path.join(ROOT, 'data/processed/p067/gl/O/e180_400/gl_out.json')))
    d = [abs(res[m][s] - ref[m][s]) for m in ref for s in ref[m] if ref[m][s] is not None and (res.get(m) or {}).get(s) is not None]
    do = [abs(res[m][s] - off[m][s]) for m in off for s in off[m] if off[m][s] is not None and (res.get(m) or {}).get(s) is not None]
    rep['gl_vs_eval_F25_s1'] = dict(n=len(d), max_abs=max(d), n_ref=sum(v is not None for m in ref.values() for v in m.values()))
    rep['gl_vs_official_max_abs'] = max(do)
    rep['gl_sec'] = round(time.time() - t0, 1)
    assert rep['gl_vs_eval_F25_s1']['n'] == rep['gl_vs_eval_F25_s1']['n_ref'] and max(d) < 1e-6, rep
    assert max(do) > 1e-3, '公式の点と同じ = 差し替えが効いていない'
    # 4. HEALTH と故障注入
    h_ns = dict(ns, GL_PKG=pkg, GL_SCORES=res, gl_items=items, CLAW_GL_HEALTH=None)
    exec(compile(health, 'p067_health', 'exec'), h_ns)
    rep['health_ok'] = True
    faults = {}
    for name, patch in (('gl_pkg_official', dict(GL_PKG=GL_SRC)), ('gl_scores_empty', dict(GL_SCORES={})),
                        ('gl_items_empty', dict(gl_items=[]))):
        try:
            exec(compile(health, f'p067_health_{name}', 'exec'), dict(h_ns, **patch))
            faults[name] = 'NOT CAUGHT'
        except AssertionError as e:
            faults[name] = f'caught: {e}'
    bad = os.path.join(tmp, 'bad_ft')
    os.makedirs(bad)
    shutil.copy(os.path.join(FT_DS, 'glacier_ft.pt'), os.path.join(bad, 'glacier_ft.pt'))
    with open(os.path.join(bad, 'glacier_ft.pt'), 'ab') as f:
        f.write(b'0')
    try:
        exec(compile(prep, 'p067_prep_bad', 'exec'),
             dict(os=os, json=json, find=lambda p: os.path.join(bad, 'glacier_ft.pt') if 'p067' in p else local_find(p)))
        faults['ckpt_sha_mismatch'] = 'NOT CAUGHT'
    except AssertionError as e:
        faults['ckpt_sha_mismatch'] = f'caught: {e}'
    try:
        exec(compile(prep, 'p067_prep_missing', 'exec'),
             dict(os=os, json=json, find=lambda p: (_ for _ in ()).throw(FileNotFoundError(p)) if 'p067' in p else local_find(p)))
        faults['dataset_missing'] = 'NOT CAUGHT'
    except FileNotFoundError as e:
        faults['dataset_missing'] = f'caught: FileNotFoundError {e}'
    rep['faults'] = faults
    assert all(v.startswith('caught') for v in faults.values()), faults
    # 5. hparams の key と型
    a = torch.load(os.path.join(FT_DS, 'glacier_ft.pt'), map_location='cpu', weights_only=True)
    b = torch.load(os.path.join(GL_SRC, 'ckpt/glacier.pt'), map_location='cpu', weights_only=True)
    ha = {k: type(v).__name__ for k, v in a['hyper_parameters'].items()}
    hb = {k: type(v).__name__ for k, v in b['hyper_parameters'].items()}
    rep['hparams_same_keys_types'] = ha == hb
    rep['hparams_diff'] = {k: [ha.get(k), hb.get(k)] for k in set(ha) | set(hb) if ha.get(k) != hb.get(k)}
    rep['top_keys'] = sorted(a.keys())
    shutil.rmtree(tmp)
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'smoke.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    assert rep['hparams_same_keys_types'], rep['hparams_diff']


if __name__ == '__main__':
    main()
