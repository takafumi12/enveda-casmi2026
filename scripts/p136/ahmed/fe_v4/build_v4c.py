"""v4c = v4b (v3.6 backbone + families + sim1x ranker) + LEARNED PubChem merge (P2) instead of the fixed v3.6 gate.

P2 (work/analysis/pubchem_merge/p2_learn.py): world classifier g = P(truth not in the pool | lib_max, base-list scores,
PubChem-list f.z, rel = top PubChem f.z - best pool f.z, window sizes), within-list truth probabilities
softmax(base score / tb) and softmax(PubChem f.z / tp); every key scored (1 - g') p_base + g' p_pc with
g' = sigmoid(logit(g) + SHIFT); top 25. Files p2/world_clf.txt + p2/p2_config.json are added to casmi26-v4b-models.

  python work/analysis/fe_v4/build_v4c.py --fams ... --ranker ... --p2 work/analysis/pubchem_merge/p2 --shift -2
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
import build_v4v1 as V
import build_v4 as B

RUN = V.RUN.replace("""    smis, keys, lib_max = [], [], 0.0
    if len(nms):""", """    smis, keys, lib_max, scs, n_cand, n_gen = [], [], 0.0, [], 0, 0
    if len(nms):""").replace("""            lib_max = float(info.get('lib_max', 0.0))
            if len(C.pid):""", """            lib_max = float(info.get('lib_max', 0.0))
            n_cand = int(len(C.pid)); n_gen = int(np.asarray(C.is_gen).sum())
            if len(C.pid):""").replace("""                    seen.add(k); smis.append(C.smiles[i]); keys.append(k)""", """                    seen.add(k); smis.append(C.smiles[i]); keys.append(k); scs.append(float(score[i]))""").replace(
    """    BASE[mid] = (smis, keys, lib_max)""", """    BASE[mid] = (smis, keys, lib_max, scs, n_cand, n_gen)""")
assert RUN.count('scs.append') == 1 and 'n_gen)' in RUN

MERGE = r'''# LEARNED PubChem merge (P2): world classifier + probabilistic merge of the base and PubChem-only lists
P2 = json.load(open(os.path.join(V4MOD, 'p2', 'p2_config.json')))
WCLF = lgb.Booster(model_file=os.path.join(V4MOD, 'p2', 'world_clf.txt'))
SHIFT = P2_SHIFT
def _sm(x, t):
    x = np.asarray(x, np.float64)
    if len(x) == 0:
        return x
    e = np.exp((x - x.max()) / t); return e / e.sum()
def p2_features(lib_max, scs, n_cand, n_gen, p):
    s = np.asarray(scs, float); pz = np.asarray(p['pc_fz'], float)
    bpf = p['best_pool_fz'] if np.isfinite(p['best_pool_fz']) else -2000.0
    f = dict(lib_max=lib_max, b1=s[0] if len(s) else -10.0, b12=s[0] - s[1] if len(s) > 1 else 5.0,
             b15=s[0] - s[min(4, len(s) - 1)] if len(s) else 0.0, bsm1=_sm(s, 1.0)[0] if len(s) else 0.0,
             p1=pz[0] if len(pz) else -2000.0, p12=pz[0] - pz[1] if len(pz) > 1 else 0.0)
    f['rel'] = f['p1'] - bpf
    f.update(n_cand=np.log1p(n_cand), n_gen=n_gen, n_window=np.log1p(p.get('n_window', 0)), n_pc=len(p['pc_keys']))
    return np.array([[f[k] for k in P2['features']]], np.float64)
rows, stats = [], dict(p2=0, no_pc=0, pc_top1=0)
for mid in te.molecule_id.unique():
    smis, keys, lib_max, scs, n_cand, n_gen = BASE.get(mid, ([], [], 0.0, [], 0, 0))
    p = PC.get(mid)
    if p is None or not p['pc']:
        stats['no_pc'] += 1; final = smis
    else:
        g = float(WCLF.predict(p2_features(lib_max, scs, n_cand, n_gen, p))[0])
        g = min(max(g, 1e-6), 1 - 1e-6)
        gp = 1.0 / (1.0 + np.exp(-(np.log(g / (1 - g)) + SHIFT)))
        sc, smi = {}, {}
        for k_, s_, pr in zip(keys, smis, _sm(scs, P2['tb'])):
            sc[k_] = sc.get(k_, 0.0) + (1 - gp) * pr; smi.setdefault(k_, s_)
        for k_, s_, pr in zip(p['pc_keys'], p['pc'], _sm(p['pc_fz'], P2['tp'])):
            sc[k_] = sc.get(k_, 0.0) + gp * pr; smi.setdefault(k_, s_)
        order = sorted(sc, key=lambda k_: -sc[k_])[:25]
        final = [smi[k_] for k_ in order]
        stats['p2'] += 1; stats['pc_top1'] += int(bool(order) and order[0] in set(p['pc_keys']) and order[0] not in set(keys))
    if not final: final = ['CCO']
    rows.append((mid, ';'.join(final[:25])))
print('P2 merge stats', stats, 'shift', SHIFT)
sub = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
sub = samp[['molecule_id']].merge(sub, on='molecule_id', how='left')
sub['smiles'] = sub['smiles'].fillna('CCO')
assert len(sub) == len(samp) and sub.molecule_id.is_unique and sub.smiles.notna().all()
assert sub.smiles.map(lambda s: len(s.split(';'))).max() <= 25
sub.to_csv('submission.csv', index=False)
json.dump(dict(secs=round(time.time() - T0), merge=stats, shift=SHIFT, n_errors=n_err, families=MAN['families'],
               gpu=torch.cuda.get_device_name(0) if dev == 'cuda' else None), open('run_manifest.json', 'w'), indent=1)
print('done', sub.shape, f'{time.time()-T0:.0f}s')
sub.head()
'''


def pubchem_cell_p2():
    core = open(os.path.join(R, 'work/analysis/final_sub/probe_core2.py'), encoding='utf-8').read()
    runner = open(os.path.join(R, 'work/analysis/pubchem_merge/pc_runner_p2.py'), encoding='utf-8').read()
    return B.C_PUBCHEM_HEAD + 'CORE = ' + repr(core) + '\nRUNNER = ' + repr(runner) + B.C_PUBCHEM_TAIL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fams', required=True); ap.add_argument('--ranker', required=True)
    ap.add_argument('--p2', default=os.path.join(R, 'work/analysis/pubchem_merge/p2')); ap.add_argument('--shift', type=float, default=-2.0)
    ap.add_argument('--ds_dir', default=''); ap.add_argument('--link', action='store_true'); ap.add_argument('--no_notebook', action='store_true')
    a = ap.parse_args()
    V.cells = lambda: [V.SETUP.replace("# CASMI26 v4 (v4b)", "# CASMI26 v4c = v4b + learned PubChem merge (P2)"),
                       pubchem_cell_p2(), V.WORK, V.ENGINE, RUN, MERGE.replace('P2_SHIFT', repr(float(a.shift)))]
    argv = ['build_v4v1.py', '--fams', a.fams, '--ranker', a.ranker] + (['--ds_dir', a.ds_dir] if a.ds_dir else []) + \
           (['--link'] if a.link else []) + (['--no_notebook'] if a.no_notebook else [])
    sys.argv = argv
    V.main()
    # add the P2 files to the dataset + MANIFEST
    ds = os.path.abspath(a.ds_dir) if a.ds_dir else V.DS
    man = json.load(open(os.path.join(ds, 'MANIFEST.json')))
    V.DS = ds
    for f in ('world_clf.txt', 'p2_config.json'):
        V.put(os.path.join(a.p2, f), f'p2/{f}', man['files'], False)
    man['p2'] = dict(shift=a.shift, config=json.load(open(os.path.join(a.p2, 'p2_config.json'))))
    json.dump(man, open(os.path.join(ds, 'MANIFEST.json'), 'w'), indent=1, default=str)
    print('[build_v4c] P2 files added; shift', a.shift)


if __name__ == '__main__':
    main()
