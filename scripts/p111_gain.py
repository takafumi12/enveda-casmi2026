"""PROP-111 §7 の記述: δ′ と新の ranker の特徴の gain の比 (4 booster の和を正規化)、§1.2 の予言 (3) の検査。出力 experiments/evidence/p111-judge/gain.json"""
import pickle, sys, numpy as np, collections
M='/path/to/enveda/data/processed/'
paths={'base':M+'kaggle_assets/casmi26-p103-own/p103_p2nodv_s11.pkl','new':M+'p111/judge/own_new/p103_p2nodv_s11.pkl'}
def fam(n):
    for p in ('fz','fp_','model_views','agree_','gen_','el_','xs_'):
        if n.startswith(p) or p in n: return 'FP系'
    if n.startswith('lib') or 'lib' in n: return 'library系'
    if 'frag' in n: return 'frag系'
    if 'pop' in n or 'cid' in n or 'pubchem' in n: return '知名度系'
    if 'rank' in n: return 'rank系'
    return 'その他'
out={}
for k,p in paths.items():
    o=pickle.load(open(p,'rb'))
    if isinstance(o,dict): print(k, list(o.keys())[:10])
    bs=o['boosters'] if isinstance(o,dict) and 'boosters' in o else o
    names=o.get('features') if isinstance(o,dict) else None
    g=None
    for b in bs:
        import lightgbm as lgb; bb=b if hasattr(b,'feature_importance') else lgb.Booster(model_str=b)
        gi=bb.feature_importance('gain'); names=names or bb.feature_name()
        g=gi if g is None else g+gi
    g=g/g.sum(); out[k]=dict(zip(names,g))
fb=collections.defaultdict(float); fn=collections.defaultdict(float)
for n in out['base']: fb[fam(n)]+=out['base'][n]; fn[fam(n)]+=out['new'].get(n,0)
for f in fb: print(f, round(fb[f],3), round(fn[f],3))
top=sorted(out['new'], key=lambda n:-abs(out['new'][n]-out['base'][n]))[:12]
for n in top: print(n, fam(n), round(out['base'][n],4), round(out['new'][n],4))
import json
json.dump(dict(family={f: dict(base=round(fb[f], 4), new=round(fn[f], 4)) for f in fb},
               top_change={n: dict(family=fam(n), base=round(out['base'][n], 4), new=round(out['new'][n], 4)) for n in top},
               note='fam の分け方は名前の部分一致 (粗い)。gain の比は 4 booster の和を 1 に正規化'),
          open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'experiments/evidence/p111-judge/gain.json'), 'w'), indent=1, ensure_ascii=False)
