"""v4h = v4g (v4b backbone: FPNet A engine bank + ranker_v4b + v3.6 PubChem gate; ICEBERG post-ranker isomer rerank of
the base list AND the PubChem-only list) + GLACIER as a THIRD re-scoring term (ms-pred GLACIER, MassSpecGym checkpoint;
dataset casmi26-glacier: gl_runner.py subprocess on the SAME runner input as ICEBERG, reusing the casmi26-iceberg wheel
site). Base lists: z(ranker) + 0.5 z(ice) + 0.5 z(gl); PubChem-only list: z(pc_fz) + 0.5 z(ice) + 0.5 z(gl) (the gate
keeps the original pc_fz[0], as v4g); same slots (same-formula groups in the top 60 / top 25). Any GLACIER failure ->
v4g behaviour (ICE only). Evidence (A1 full panels, lam 0.5): syn +0.0060 [+0.0013,+0.0109], nplib-subset +0.0013,
np +0.0114. Kernel casmi26-v4h-inference (kaggle/nb_v4h); the only differences from the v4g notebook are the GLACIER
additions (printed as a diff by this script, which also checks that the unmodified build reproduces nb_v4g exactly).

  python work/analysis/fe_v4/build_v4h.py --fams derivation,frag2,analog_struct,model_views,fragnet \
      --ranker work/analysis/v1fe/ranker_v4b.pkl
"""
import os, sys, json, shutil, difflib, tempfile, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
import build_v4e as E4

GL_DS = 'ahmedberatozer/casmi26-glacier'
V4G_NB = os.path.join(R, 'kaggle', 'nb_v4g', 'casmi26-v4g-inference.ipynb')
V4G_KM = os.path.join(R, 'kaggle', 'nb_v4g', 'kernel-metadata.json')
HEADER = '# CASMI26 v4h = v4g + GLACIER third re-scoring term: z(ranker) + 0.5 z(ICEBERG) + 0.5 z(GLACIER) (casmi26-glacier)\n'

# (old, new) exact substitutions in build_v4e.ICE, each asserted to occur once
SUBS = [
    ("""except Exception as e:
    print('ICE FAILED -> ranker order kept:', repr(e))
for m in list(BASE):
    smis, keys, lib_max, scs, forms = BASE[m]
    ice = ICE_SCORES.get(str(m), {}) if ICE_SCORES else {}
""", """except Exception as e:
    print('ICE FAILED -> ranker order kept:', repr(e))
# v4h: GLACIER third re-scoring term (casmi26-glacier) on the SAME runner input; any GLACIER failure -> v4g (ICE only)
GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), 0.5, 2400
try:
    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))
    sys.path.append(GL_PKG)
    import gl_fuse
    gc.collect(); torch.cuda.empty_cache()   # ICE ran in its own (finished) process; free the notebook's cached GPU memory
    GL_SCORES = gl_fuse.run_gl(GL_PKG, items, workdir='/kaggle/working/gl_work', device='cuda', budget_s=GL_BUDGET,
                               site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'))
    meta_f = '/kaggle/working/gl_work/gl_out.json.meta.json'
    print('GL meta', open(meta_f).read()[:1500] if os.path.exists(meta_f) else 'missing')
except Exception as e:
    GL_SCORES = {}
    print('GL FAILED -> v4g behaviour (ICE only):', repr(e))
def gl_of(m):
    g = GL_SCORES.get(str(m), {}) if isinstance(GL_SCORES, dict) else {}
    return g if isinstance(g, dict) and any(v is not None for v in g.values()) else {}
def gl_rerank(order0, smis, keys, scs, forms, ice, gl, top_n, tag=''):
    # z(scs) + ICE_LAM z(ice) + GL_LAM z(gl) in the same slots; no GL scores / any failure -> order0 (= v4g order)
    if not gl:
        return order0
    try:
        o = gl_fuse.rerank_multi(smis, keys, scs, forms, [ice, gl], [ICE_LAM, GL_LAM], top_n=top_n)
    except Exception as e:
        print('gl rerank failed', tag, repr(e)); return order0
    for k, v in (('molecules', 1), ('changed_vs_ice_top25', int(o[:25] != order0[:25])), ('changed_vs_ice_top1', int(o[:1] != order0[:1]))):
        gl_stats[tag + k] = gl_stats.get(tag + k, 0) + v
    return o
for m in list(BASE):
    smis, keys, lib_max, scs, forms = BASE[m]
    ice = ICE_SCORES.get(str(m), {}) if ICE_SCORES else {}
    gl = gl_of(m)
"""),
    ("""            order = ice_fuse.rerank(smis, keys, scs, forms, ice, lam=ICE_LAM, top_n=TOPN)
""", """            order = ice_fuse.rerank(smis, keys, scs, forms, ice, lam=ICE_LAM, top_n=TOPN)
            order = gl_rerank(order, smis, keys, scs, forms, ice, gl, TOPN)
"""),
    # (review 09-28: no GL-only branch — GLACIER is applied ONLY where ICE scored the molecule, the only setting with
    #  panel evidence; the PubChem-list condition stays v4g's `and ice`)
    ("""            o = ice_fuse.rerank(p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, lam=ICE_LAM, top_n=25)
""", """            o = ice_fuse.rerank(p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, lam=ICE_LAM, top_n=25)
            o = gl_rerank(o, p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, gl, 25, 'pc_')
"""),
    ("""print('ICE rerank stats', ice_stats, f'{time.time()-T0:.0f}s')
""", """print('ICE rerank stats', ice_stats, f'{time.time()-T0:.0f}s')
print('GL rerank stats', gl_stats, f'{time.time()-T0:.0f}s')
"""),
]


def read_cells(nb_f):
    nb = json.load(open(nb_f, encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells']], nb


def build(kernel, fams, ranker, root=None):
    """build_v4e.main exactly as the v4g build (--engine A --pc_ice --no_dataset); root redirects kaggle/ for checks."""
    old_r = E4.R
    try:
        if root:
            E4.R = root
        sys.argv = ['build_v4e.py', '--fams', fams, '--ranker', ranker, '--engine', 'A', '--pc_ice', '--no_dataset',
                    '--kernel', kernel]
        E4.main()
        return os.path.join(E4.R, 'kaggle', 'nb_' + kernel.replace('casmi26-', '').replace('-inference', ''))
    finally:
        E4.R = old_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fams', default='derivation,frag2,analog_struct,model_views,fragnet')
    ap.add_argument('--ranker', default='work/analysis/v1fe/ranker_v4b.pkl')
    ap.add_argument('--kernel', default='casmi26-v4h-inference')
    a = ap.parse_args()
    # 1. the unmodified builder reproduces the deployed v4g notebook exactly (so every diff below is a v4h addition)
    tmp = tempfile.mkdtemp(prefix='v4h_check_')
    try:
        d = build('casmi26-v4g-inference', a.fams, a.ranker, root=tmp)
        c_chk, _ = read_cells(os.path.join(d, 'casmi26-v4g-inference.ipynb'))
        km_chk = json.load(open(os.path.join(d, 'kernel-metadata.json')))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    c_v4g, nb_v4g = read_cells(V4G_NB)
    assert c_chk == c_v4g, 'build_v4e (--engine A --pc_ice) no longer reproduces kaggle/nb_v4g'
    assert km_chk['dataset_sources'] == json.load(open(V4G_KM))['dataset_sources']
    print('[build_v4h] unmodified build == kaggle/nb_v4g notebook (all cells) and dataset_sources')
    # 2. v4h = v4g ICE cell + GLACIER additions
    ice = E4.ICE
    for old, new in SUBS:
        assert ice.count(old) == 1, old
        ice = ice.replace(old, new)
    compile(ice, 'ice_v4h', 'exec')
    E4.ICE = ice
    nbd = build(a.kernel, a.fams, a.ranker)
    km_f = os.path.join(nbd, 'kernel-metadata.json'); km = json.load(open(km_f))
    km['dataset_sources'] = json.load(open(V4G_KM))['dataset_sources'] + [GL_DS]
    json.dump(km, open(km_f, 'w'), indent=1)
    nb_f = os.path.join(nbd, f'{a.kernel}.ipynb'); nb = json.load(open(nb_f, encoding='utf-8'))
    nb['cells'][0]['source'] = [HEADER] + nb['cells'][0]['source']
    json.dump(nb, open(nb_f, 'w', encoding='utf-8'), indent=1)
    # 3. diff vs v4g
    c_v4h, _ = read_cells(nb_f)
    assert len(c_v4h) == len(c_v4g)
    changed = [i for i, (x, y) in enumerate(zip(c_v4g, c_v4h)) if x != y]
    assert changed == [0, 5], changed
    for i in changed:
        for line in difflib.unified_diff(c_v4g[i].split('\n'), c_v4h[i].split('\n'), f'v4g cell {i}', f'v4h cell {i}', lineterm='', n=1):
            print(line)
    removed = [l for i in changed for l in difflib.ndiff(c_v4g[i].split('\n'), c_v4h[i].split('\n')) if l.startswith('- ')]
    print(f'[build_v4h] notebook {nb_f}\n  cells changed vs v4g: {changed}; v4g lines removed/modified: {len(removed)}')
    for l in removed:
        print('   ', l)
    print('  kernel', km['id'], '| gpu', km['enable_gpu'], '| internet', km['enable_internet'], '| private', km['is_private'])
    print('  dataset_sources', km['dataset_sources'])


if __name__ == '__main__':
    main()
