"""PROP-092 起案の数え上げ (p092-prep) ①: ranker_v4b の 4 booster の特徴重要度 (gain・split) と、fe_D に依存する特徴の割合。
fe_D に依存する特徴 = fe_v4/fams/model_views.py で D (model 2) を入力に取る 7 本 (fzD_* 3 本 + A・B・D の順位を束ねる 4 本)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p092_prep_imp.py --out experiments/evidence/p092-prep/imp.json
"""
import argparse, json, os, pickle
import numpy as np
import lightgbm as lgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.join(os.path.dirname(ROOT), 'enveda') if os.path.basename(os.path.dirname(ROOT)) != 'kaneko_work_space' else ROOT
V4MOD = '/path/to/enveda/data/processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models'
D_FEATS = ['model_views__fzD_gap', 'model_views__fzD_rank', 'model_views__fzD_z',
           'model_views__rank_spread', 'model_views__rank_worst', 'model_views__fzABD_gap', 'model_views__fzABD_rank']

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
RK = pickle.load(open(os.path.join(V4MOD, 'ranker_v4b.pkl'), 'rb'))
feats = list(RK['features'])
assert len(feats) == 160, len(feats)
miss = [f for f in D_FEATS if f not in feats]
assert not miss, miss
B = [lgb.Booster(model_str=s) for s in RK['boosters']]
gain = np.mean([b.feature_importance('gain') for b in B], 0)
split = np.mean([b.feature_importance('split') for b in B], 0)
assert gain.sum() > 0 and split.sum() > 0
g = gain / gain.sum(); s = split / split.sum()
order = np.argsort(-g)
rank_of = {feats[i]: r + 1 for r, i in enumerate(order)}
# 欠損の扱い: 各 booster の木で D 特徴の split の missing_type / default_left を数える
mt = {f: {} for f in D_FEATS}
for b in B:
    dump = b.dump_model()
    names = dump['feature_names']
    def walk(n):
        if 'split_feature' in n:
            f = names[n['split_feature']]
            if f in mt:
                k = f"{n.get('missing_type')}|default_left={n.get('default_left')}"
                mt[f][k] = mt[f].get(k, 0) + 1
            walk(n['left_child']); walk(n['right_child'])
    for t in dump['tree_info']:
        walk(t['tree_structure'])
out = dict(
    n_features=len(feats), n_boosters=len(B), keys=list(RK.keys()),
    params={k: v for k, v in (RK.get('params') or {}).items()} if isinstance(RK.get('params'), dict) else str(RK.get('params'))[:500],
    d_feats={f: dict(gain_share=round(float(g[feats.index(f)]), 5), split_share=round(float(s[feats.index(f)]), 5), gain_rank=rank_of[f],
                     missing_split=mt[f]) for f in D_FEATS},
    d_total_gain_share=round(float(sum(g[feats.index(f)] for f in D_FEATS)), 5),
    d_total_split_share=round(float(sum(s[feats.index(f)] for f in D_FEATS)), 5),
    fzD_only_gain_share=round(float(sum(g[feats.index(f)] for f in D_FEATS[:3])), 5),
    top20=[(feats[i], round(float(g[i]), 5), round(float(s[i]), 5)) for i in order[:20]],
    family_gain_share={},
)
for f, gi in zip(feats, g):
    fam = f.split('__')[0] if '__' in f else 'v1'
    out['family_gain_share'][fam] = round(out['family_gain_share'].get(fam, 0) + float(gi), 5)
json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)
print(json.dumps({k: out[k] for k in ('d_total_gain_share', 'd_total_split_share', 'fzD_only_gain_share', 'family_gain_share')}, ensure_ascii=False))
for f, v in out['d_feats'].items():
    print(f, v)
print('top20'); [print(' ', t) for t in out['top20']]
