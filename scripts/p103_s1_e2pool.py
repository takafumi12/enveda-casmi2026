"""PROP-103 段 1 O3O8: engine 2 の pool の COCONUT bank・BIO・PCL を自前の builder の出力に替えて engine 2 を回し直す (.venv_fwd、GPU)。

型は scripts/p103_s1_e2ag.py (O1O2 の合意の表の作り直し)。枠の 25 本は base と同じ q (= 再生の base_ag の枠)。変えるのは kroot/input の 3 つだけ:
  coconut-casmi26-candidates        → data/processed/p103/o3/c10/coconut-casmi26-candidates (build_coconut.py を COCONUT 10-2026 に、train の key を除く)
  casmi-chebi-lmsd-structures (BIO) → data/processed/p103/o7/c10_coco (ChEBI・LMSD の原典から、除く key は上の bank)
  PCL Dataset                       → data/processed/p103/o8/c10/casmi26-pubchemlite-cc0-candidate-fingerprints (cosmicbe の CSV − 上の bank の key)
base = data/processed/p103/e2ag/q (base_ag の engine 2、窓だけの list = p084 の保存物)。
健全性: engine のログの BIO・PCL の新しい構造の数 = pooldiff (experiments/evidence/p103-s1/pooldiff_o38.json) の add_arm と一致、skipped なし。
出力: data/processed/p103/e2pool/o38/e2k25/<panel>/{eng_lists.json, p086_agree.json, p085_inj.pkl, meta.json, p103_check.json}
usage:
  CUDA_VISIBLE_DEVICES=<gpu> CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \
      scripts/p103_s1_e2pool.py --panel mb116 --panel e180_400
"""
from __future__ import annotations

import argparse, json, os, re, sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p086_e2 as P86  # noqa: E402
import p103_s1_e2ag as AG  # noqa: E402

P5 = P86.P5
OUT = os.path.join(MAIN, 'processed/p103/e2pool/o38')
P103 = os.path.join(MAIN, 'processed/p103')
ARM_DIRS = {'coconut-casmi26-candidates': os.path.join(P103, 'o3/c10/coconut-casmi26-candidates'),
            'casmi-chebi-lmsd-structures': os.path.join(P103, 'o7/c10_coco'),
            'casmi26-pubchemlite-cc0-candidate-fingerprints': os.path.join(P103, 'o8/c10/casmi26-pubchemlite-cc0-candidate-fingerprints')}
POOLDIFF = os.path.join(ROOT, 'experiments/evidence/p103-s1/pooldiff_o38.json')
_SRC84 = None


def setup(panel: str):
    import importlib
    if P86.P84_SCRIPTS not in sys.path:
        sys.path.insert(0, P86.P84_SCRIPTS)
    Q = importlib.import_module('p084_parts')
    import p035_e2 as E2
    import p071_e2 as E71
    global _SRC84
    if _SRC84 is None:
        _SRC84 = Q.engine_sources()
    _src84 = _SRC84
    E2.sources = lambda: dict(_src84)
    assert E71.BIO['new'][0] == 'casmi-chebi-lmsd-structures' and Q.PCL_DS_NAME in ARM_DIRS
    inp = os.path.join(OUT, 'e2k25', panel, 'kroot', 'input')
    os.makedirs(inp, exist_ok=True)
    P86.links_resolved(inp)                      # 資産の link を実体のパスで (fp models・ranker・模擬の行)
    for nm, src in ARM_DIRS.items():              # 3 つを自前の出力に張り替える (P5.run は既にある link を張り直さない)
        dst, tgt = os.path.join(inp, nm), str(Path(src).resolve())
        assert os.path.isdir(tgt), tgt
        if os.path.islink(dst):
            os.remove(dst)
        os.symlink(tgt, dst)
    for nm, f in (('coconut-casmi26-candidates', 'coco_fp.npy'), ('coconut-casmi26-candidates', 'fp_bits.npy'),
                  ('casmi-chebi-lmsd-structures', 'bio_fp.npy'), (Q.PCL_DS_NAME, 'pubchemlite_fp.npy')):
        assert os.path.exists(os.path.join(inp, nm, f)), (nm, f)
    return Q


def run(panel: str) -> dict:
    setup(panel)
    inj = AG.frame_lists('q', panel)
    P5.RUNNER = P86.RUNNER86
    P5.OUT = OUT

    def _inj(panel_, arm_, comp):
        import pandas as pd
        mids = sorted(set(pd.read_parquet(os.path.join(comp, 'test.parquet')).molecule_id.astype(str)))
        assert sum(m in inj for m in mids) > 0.9 * len(mids), (panel_, len(inj), len(mids))
        return {m: inj.get(m, []) for m in mids}
    P5.inj_lists = _inj
    meta = P5.run('e2k25', panel)
    work = os.path.join(OUT, 'e2k25', panel)
    res = json.load(open(os.path.join(work, 'eng_lists.json')))
    ag = json.load(open(os.path.join(work, 'p086_agree.json')))
    lg = open(os.path.join(work, 'eng_runner.log')).read()
    pdiff = json.load(open(POOLDIFF))
    nb = re.findall(r"\+ ChEBI/LIPID MAPS ([0-9,]+) new structures", lg)
    npc = re.findall(r"\+ PubChemLite CC0 ([0-9,]+) new structures", lg)
    exp = pdiff['add_arm']
    assert 'PubChemLite CC0 skipped' not in lg and len(npc) == 1 and int(npc[0].replace(',', '')) == exp['pubchemlite'], ('PCL', npc, exp)
    assert len(nb) == 1 and int(nb[0].replace(',', '')) == exp['bio'], ('BIO', nb, exp)
    ref = json.load(open(os.path.join(P103, 'e2ag/q/e2k25', panel, 'eng_lists.json')))
    agb = json.load(open(os.path.join(P103, 'e2ag/q/e2k25', panel, 'p086_agree.json')))
    str_changed = sum(res[m]['smiles'] != ref.get(m, {}).get('smiles') for m in res)
    key_changed = sum(res[m]['keys'] != ref.get(m, {}).get('keys') for m in res)
    chk = dict(panel=panel, secs=meta['secs'], n=len(res), n_ref=len(ref), n_agree_mol=len(ag), inj=meta['inj'],
               bio_new=int(nb[0].replace(',', '')), pcl_new=int(npc[0].replace(',', '')),
               list_str_changed_vs_base=str_changed, list_keys_changed_vs_base=key_changed,
               agree_changed_vs_base=sum(ag.get(m) != agb.get(m) for m in set(ag) | set(agb)))
    chk['ok'] = bool(len(res) == len(ref) and len(ag) > 0 and meta['inj']['added'] > 0 and str_changed > 0)
    json.dump(chk, open(os.path.join(work, 'p103_check.json'), 'w'), indent=1)
    print('[p103 e2pool]', json.dumps(chk, ensure_ascii=False), flush=True)
    assert chk['ok'], f'{panel}: engine 2 の list が base と同じ数でない / 合意の表が空 / list が 1 分子も変わらない (配線)'
    return chk


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', choices=['e180_400', 'mb116'], action='append', required=True)
    a = ap.parse_args()
    for p in a.panel:
        if os.path.exists(os.path.join(OUT, 'e2k25', p, 'p103_check.json')):
            print(f'[p103 e2pool] {p}: 済み → 飛ばす', flush=True)
            continue
        run(p)
