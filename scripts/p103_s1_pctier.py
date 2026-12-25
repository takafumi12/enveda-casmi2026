"""[PROP-103 段 1 O1・O2] 枠 (probe_core2 の PubChem 経路) が読む Ahmed の pubchem-tier (作るコード無し) と dmitrii の知名度 (pctier の行順) を、
自前の pubchem_idx (scripts/p006_build_pubchem.py、PubChem CID-SMILES から) と自前の知名度 (scripts/p035_build_pop.py、CID-SID・CID-PMID から)
に替える入力を作る。

枠の読み方 (probe_core2.py の init_worker と v17 の pop): PC_DIR の pc_mass.npy (float64、昇順)・pc_off.npy (int64、行数 + 1)・pc_smiles.npy (uint8)、
CASMI_POP_DIR の pc_lsid.npy + pc_lpmid.npy (行ごとの和だけを使う)。自前の pubchem_idx は同じ 3 配列の形 (mass・off・smiles) なので
symlink で名前を合わせる。自前の pop.npy = log1p(ΣSID) + log1p(ΣPMID) (pubchem_idx の行順) を pc_lsid に、pc_lpmid を 0 にする (和は同じ定義)。
出力: data/processed/p103/o12/{pctier,pop}/ (git 外) と experiments/evidence/p103-s1/o12_pctier.json (行数・質量の範囲・panel の窓の大きさの比較)
usage: scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p103_s1_pctier.py
"""
import json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(os.path.realpath(ROOT / 'data'))
IDX = MAIN / 'processed/pubchem_idx'
POP = MAIN / 'processed/pubchem_pop/pop.npy'
AHM = MAIN / 'processed/kaggle_assets/casmi26-p026-pctier'
DMI = MAIN / 'processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior'
OUT = MAIN / 'processed/p103/o12'
EV = ROOT / 'experiments/evidence/p103-s1'
PANELS = {'e180_400': MAIN / 'processed/p033/panels/e180_400/test.parquet',
          'mb116': MAIN / 'processed/p033/panels/mb116/test.parquet',
          'jnp_c1': MAIN / 'processed/p093/diag/jnp_c1/comp/test.parquet'}


def link(src, dst):
    src = Path(os.path.realpath(src))
    assert src.exists(), src
    if dst.is_symlink() or dst.exists():
        assert os.path.realpath(dst) == str(src), (dst, os.path.realpath(dst), src)
        return
    dst.symlink_to(src)


def main():
    sys.path.insert(0, str(ROOT / 'scripts'))
    from p103_s1_touch import targets   # engine と同じ target (pv.neutral_mass の中央値)
    assert (IDX / 'DONE').exists()
    m = np.load(IDX / 'mass.npy', mmap_mode='r'); o = np.load(IDX / 'off.npy', mmap_mode='r'); s = np.load(IDX / 'smiles.npy', mmap_mode='r')
    n = len(m)
    assert m.dtype == np.float64 and o.dtype == np.int64 and s.dtype == np.uint8, (m.dtype, o.dtype, s.dtype)
    assert len(o) == n + 1 and int(o[0]) == 0 and int(o[-1]) == len(s), (len(o), n, int(o[-1]), len(s))
    assert bool(np.all(np.diff(m) >= 0)), 'pubchem_idx の mass が昇順でない'
    pop = np.load(POP, mmap_mode='r')
    assert len(pop) == n and np.isfinite(pop).all() and float(pop.min()) > 0, (len(pop), n)
    (OUT / 'pctier').mkdir(parents=True, exist_ok=True); (OUT / 'pop').mkdir(parents=True, exist_ok=True)
    link(IDX / 'mass.npy', OUT / 'pctier/pc_mass.npy')
    link(IDX / 'off.npy', OUT / 'pctier/pc_off.npy')
    link(IDX / 'smiles.npy', OUT / 'pctier/pc_smiles.npy')
    link(POP, OUT / 'pop/pc_lsid.npy')
    z = OUT / 'pop/pc_lpmid.npy'
    if not z.exists():
        np.save(z, np.zeros(n, pop.dtype))
    assert len(np.load(z, mmap_mode='r')) == n
    am = np.load(AHM / 'pc_mass.npy', mmap_mode='r')
    dl = np.load(DMI / 'pc_lsid.npy', mmap_mode='r')
    assert len(dl) == len(am)
    # panel の窓 (±10 ppm、枠と同じ target = spectra の neutral_mass の中央値) の行数を両方の store で
    win = {}
    for p, pq in PANELS.items():
        tg = np.array(list(targets(pq).values()))
        assert len(tg) > 0
        own = np.searchsorted(m, tg * (1 + 1e-5), 'right') - np.searchsorted(m, tg * (1 - 1e-5), 'left')
        ahm = np.searchsorted(am, tg * (1 + 1e-5), 'right') - np.searchsorted(am, tg * (1 - 1e-5), 'left')
        win[p] = dict(n_mol=int(len(tg)), own_median=float(np.median(own)), ahmed_median=float(np.median(ahm)),
                      ratio_median=float(np.median(own / np.maximum(ahm, 1))), own_zero=int((own == 0).sum()), ahmed_zero=int((ahm == 0).sum()))
    out = dict(own=dict(n_rows=int(n), mass_min=float(m[0]), mass_max=float(m[-1]), pop_mean=float(np.asarray(pop[::97], np.float64).mean()),
                        meta=json.load(open(IDX / 'meta.json'))),
               ahmed=dict(n_rows=int(len(am)), mass_min=float(am[0]), mass_max=float(am[-1]),
                          pop_mean=float((np.asarray(dl[::97], np.float64) + np.asarray(np.load(DMI / 'pc_lpmid.npy', mmap_mode='r')[::97], np.float64)).mean())),
               window_10ppm=win, out=str(OUT))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(EV / 'o12_pctier.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(dict(own=out['own']['n_rows'], ahmed=out['ahmed']['n_rows'], win={k: (v['own_median'], v['ahmed_median']) for k, v in win.items()}),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
