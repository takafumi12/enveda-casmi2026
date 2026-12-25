"""PROP-035 段 2: 自前の popularity (pubchem_pop/pop.npy) を公開 dmitriigluzdov の pc_lsid + pc_lpmid (Ahmed の tier の行順、診断の比較にだけ使う)
と突き合わせる。tier から 20,000 行を一様抽出 → その SMILES を自前の PopLookup で引き、引けた割合・Spearman・差の分布を出す。
加えて可視 test の E2 候補 (手元 rd2026 の上位 40) で引けた割合 (0 件 = PubChem に無い候補の率)。
出力: experiments/evidence/p035-s2/pop_check.json
"""
import json, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "src")
from casmi.pubchem import PubChemIndex
from casmi.popularity import PopLookup
from casmi.a_infer import fuse_e2

T = "data/processed/kaggle_assets/casmi26-p026-pctier"
D = "data/external/pub420/ds/casmi26-pubchem-popularity-prior"
off = np.load(f"{T}/pc_off.npy", mmap_mode="r"); smi = np.load(f"{T}/pc_smiles.npy", mmap_mode="r")
ls = np.load(f"{D}/pc_lsid.npy", mmap_mode="r"); lp = np.load(f"{D}/pc_lpmid.npy", mmap_mode="r")
n = len(off) - 1
assert len(ls) == n, (len(ls), n)
rows = np.sort(np.random.default_rng(0).choice(n, 20000, replace=False))
pl = PopLookup(PubChemIndex("data/processed/pubchem_idx"), np.load("data/processed/pubchem_pop/pop.npy", mmap_mode="r"))
ours, pub = [], []
for r in rows:
    s = bytes(smi[off[r]:off[r + 1]]).decode()
    ours.append(pl.get(s)); pub.append(float(ls[r]) + float(lp[r]))
ours, pub = np.array(ours), np.array(pub, float)
ok = np.isfinite(ours)
d = ours[ok] - pub[ok]
e2 = json.load(open("data/processed/p035/e2_local/rd2026/eng_lists.json"))
pl2 = PopLookup(pl.pcx, pl.pop)
cands = [s for v in e2.values() for s in fuse_e2(v["smiles"], [], "c1", depth=40)]
v2 = pl2.many(cands)
out = {"tier_sample": 20000, "found_frac": float(ok.mean()), "spearman": float(spearmanr(ours[ok], pub[ok]).correlation),
       "diff_q": {q: float(np.quantile(d, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}, "abs_diff_le_0.1_frac": float((np.abs(d) <= 0.1).mean()),
       "ours_q": {q: float(np.quantile(ours[ok], q)) for q in (0.5, 0.9, 0.99)}, "pub_q": {q: float(np.quantile(pub[ok], q)) for q in (0.5, 0.9, 0.99)},
       "e2_visible_cands": len(cands), "e2_found_frac": float(np.isfinite(v2).mean()),
       "e2_mols_with_any_missing": float(np.mean([np.isnan(pl2.many(fuse_e2(v["smiles"], [], "c1", depth=40))).any() for v in list(e2.values())[:100]]))}
json.dump(out, open("experiments/evidence/p035-s2/pop_check.json", "w"), indent=1)
print(out)
