"""v4j = v4i (v4h + PubChem pass-1 N1 5000) with a re-tiered PubChem gate (PREREG_GATE.txt, work/analysis/fwd/pcgate/gate2):
    rel > REL_TOP -> PubChem at slots 1,3,5,7,9 ; REL_AGG < rel <= REL_TOP -> 2,4,6,8,10 ; else gentle 4,8,12,16,20
(rel = pc_fz[0] - best_pool_fz, lib_max < 0.9 exactly as before). Only cell 0 (constants) and cell 6 (gate) change.

  python work/analysis/fe_v4/build_v4j.py --rel_top 300 --rel_agg 0 [--kernel casmi26-v4j-inference]
"""
import os, json, argparse, difflib
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))


def put(nb, i, src):
    lines = src.split('\n'); nb['cells'][i]['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rel_top', type=float, required=True); ap.add_argument('--rel_agg', type=float, required=True)
    ap.add_argument('--kernel', default='casmi26-v4j-inference'); ap.add_argument('--base', default='nb_v4i/casmi26-v4i-inference')
    a = ap.parse_args()
    K = os.path.join(R, 'kaggle')
    nb = json.load(open(os.path.join(K, a.base + '.ipynb'), encoding='utf-8'))
    ref = json.load(open(os.path.join(K, a.base + '.ipynb'), encoding='utf-8'))
    c0 = ''.join(nb['cells'][0]['source'])
    old0 = 'SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]'
    assert c0.count(old0) == 1
    c0 = c0.replace(old0, old0 + f'\nREL_TOP, REL_AGG, SLOTS_TOP = {a.rel_top}, {a.rel_agg}, [1, 3, 5, 7, 9]   # v4j re-tiered gate')
    c0 = (f'# CASMI26 v4j = v4i + re-tiered PubChem gate (rel>{a.rel_top:g}: slots 1,3,5,7,9; rel>{a.rel_agg:g}: 2,4,6,8,10; '
          f'else 4,8,12,16,20)\n') + c0
    put(nb, 0, c0)
    c6 = ''.join(nb['cells'][6]['source'])
    old6 = """        slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE
        stats['aggressive' if rel > REL_TH else 'gentle'] += 1
"""
    new6 = """        if rel > REL_TOP:
            slots, tier = SLOTS_TOP, 'top'
        elif rel > REL_AGG:
            slots, tier = SLOTS_AGG, 'aggressive'
        else:
            slots, tier = SLOTS_GENTLE, 'gentle'
        stats[tier] = stats.get(tier, 0) + 1
"""
    assert c6.count(old6) == 1
    c6 = c6.replace(old6, new6).replace('dict(untouched=0, gentle=0, aggressive=0, no_pc=0)',
                                        'dict(untouched=0, top=0, gentle=0, aggressive=0, no_pc=0)')
    put(nb, 6, c6)
    for c in nb['cells']:
        compile(''.join(c['source']), 'cell', 'exec')
    out = os.path.join(K, 'nb_' + a.kernel.replace('casmi26-', '').replace('-inference', ''))
    os.makedirs(out, exist_ok=True)
    json.dump(nb, open(os.path.join(out, f'{a.kernel}.ipynb'), 'w', encoding='utf-8'), indent=1)
    km = json.load(open(os.path.join(K, os.path.dirname(a.base), 'kernel-metadata.json')))
    km.update(id=f'ahmedberatozer/{a.kernel}', title=a.kernel, code_file=f'{a.kernel}.ipynb')
    json.dump(km, open(os.path.join(out, 'kernel-metadata.json'), 'w'), indent=1)
    for i, (x, y) in enumerate(zip(ref['cells'], nb['cells'])):
        sx, sy = ''.join(x['source']), ''.join(y['source'])
        if sx != sy:
            print(f'--- cell {i}')
            for l in difflib.unified_diff(sx.split('\n'), sy.split('\n'), lineterm='', n=0):
                if l[:1] in '+-' and l[:3] not in ('+++', '---'):
                    print('  ' + l[:160])
    print('[build_v4j]', out, km['id'])


if __name__ == '__main__':
    main()
