"""[PROP-103 段 1] pool の群 (O7・O3O8) の差分の行が、panel の分子の engine 2 の質量窓に入るかを数える (入らなければ engine 2 の list は
同じで d = 0 と決まる、再走は要らない)。窓 = engine の pool_window と同じ: target = 分子の spectra の neutral_mass (pv.neutral_mass) の中央値、
±PPM_WIN 10 ppm (候補 0 件なら ±PPM_FALLBACK 30 ppm)。保守側に全分子 ±30 ppm で数える。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s1_touch.py --diff <npz: keys, mass> --tag o7
出力: experiments/evidence/p103-s1/touch_<tag>.json
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(os.path.realpath(ROOT / 'data'))
ENG = MAIN / 'processed/p096/nbtest/p097_commit/kroot/kaggle/working/eng'
PANELS = {'e180_400': MAIN / 'processed/p033/panels/e180_400/test.parquet',
          'mb116': MAIN / 'processed/p033/panels/mb116/test.parquet',
          'jnp_c1': MAIN / 'processed/p093/diag/jnp_c1/comp/test.parquet'}


def targets(pq):
    sys.path.insert(0, str(ENG))
    import pv
    t = pd.read_parquet(pq)
    out = {}
    for mid, sub in t.groupby('molecule_id'):
        nms = pv.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.astype(str).values)
        nms = nms[np.isfinite(nms)]
        if len(nms):
            out[str(mid)] = float(np.median(nms))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--diff', required=True)
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    z = np.load(a.diff, allow_pickle=True)
    keys, mass = list(z['keys']), z['mass'].astype(float)
    assert len(keys) == len(mass) > 0
    res = {}
    for p, pq in PANELS.items():
        assert pq.exists(), pq
        T = targets(pq)
        assert len(T) > 0
        hits = {}
        for mid, t in T.items():
            h = [keys[i] for i in np.where(np.abs(mass - t) <= t * 30e-6)[0]]
            if h:
                hits[mid] = h
        res[p] = dict(n_mol=len(T), n_mol_touched_30ppm=len(hits), hits=hits)
    out = dict(tag=a.tag, n_diff_rows=len(keys), panels=res)
    ev = ROOT / 'experiments/evidence/p103-s1'
    ev.mkdir(parents=True, exist_ok=True)
    full = MAIN / 'processed/p103/touch'
    full.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(full / f'touch_{a.tag}_full.json', 'w'), ensure_ascii=False, indent=1)   # 分子 id を含む (git 外、leak 検査)
    for r in res.values():
        r['n_hit_keys'] = sum(len(v) for v in r['hits'].values()); r.pop('hits')
    out['hits_full'] = f'data/processed/p103/touch/touch_{a.tag}_full.json'
    json.dump(out, open(ev / f'touch_{a.tag}.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({p: (r['n_mol'], r['n_mol_touched_30ppm']) for p, r in res.items()}))


if __name__ == '__main__':
    main()
