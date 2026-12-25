"""[PROP-103 段 1 O7] engine 2 の BIO 候補 (sergiomalv/casmi-chebi-lmsd-structures、作るコード無し) を ChEBI・LMSD の原典 SDF から自前で作る。

手順 (sergiomalv の ATTRIBUTION.md・stats.json の記述を自前のコードに): ChEBI rel. 255 の chebi.sdf.gz → LMSD の structures.sdf の順に
  molblock を RDKit 2026.3.3 で読む → R 基・dummy 原子・同位体の指定がある分子を落とす → 最大の有機 fragment (LargestFragmentChooser
  preferOrganic) → Uncharger → 炭素の無い分子を落とす → canonical SMILES (立体あり) を読み直す → 標準 InChIKey の第 1 block を key、
  中性の monoisotopic mass (CalcExactMolWt)。key の初出 (ChEBI が先) で一意化 → COCONUT bank の key (--coco) にある key を除く。
  FP は engine 2 の 6,930 bit (src/casmi/channels/pubfp.fingerprints_pub、prvsiyan の fp_bits)。
出力: data/processed/p103/o7/<name>/{bio_meta.pkl, bio_mass.npy, bio_fp.npy, stats.json} (engine 2 の形)
identity (--check): sergiomalv 版と key の集合・行の順・共通 key の SMILES・mass、sergiomalv の SMILES に自前の FP 関数を当てた bio_fp の一致
  → experiments/evidence/p103-s1/o7_identity.json
usage: CASMI_MAX_WORKERS=15 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p103_s1_bio.py --name orig_coco --check
"""
import argparse, gzip, json, os, pickle, sys, time, zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
MAIN = Path(os.path.realpath(ROOT / 'data'))
SRC = MAIN / 'external/p103_bio_src'
SERG = MAIN / 'external/sergiomalv_chebi_lmsd'
COCO = MAIN / 'processed/kaggle_assets/casmi26-p071-assets/coconut-casmi26-candidates'
OUT = MAIN / 'processed/p103/o7'
EV = ROOT / 'experiments/evidence/p103-s1'


def iter_records(kind):
    if kind == 'chebi':
        fh = gzip.open(SRC / 'chebi_rel255.sdf.gz', 'rt', encoding='utf-8', errors='replace')
    else:
        fh = zipfile.ZipFile(SRC / 'LMSD.sdf.zip').open('structures.sdf')
        import io
        fh = io.TextIOWrapper(fh, encoding='utf-8', errors='replace')
    buf = []
    for line in fh:
        buf.append(line)
        if line.startswith('$$$$'):
            yield ''.join(buf)
            buf = []


def _prop(block, name):
    tag = f'> <{name}>'
    i = block.find(tag)
    if i < 0:
        return ''
    rest = block[i + len(tag):].lstrip('\n').split('\n', 1)[0]
    return rest.strip()


def std_one(args):
    kind, block = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    RDLogger.DisableLog('rdApp.*')
    sid = _prop(block, 'ChEBI ID') if kind == 'chebi' else _prop(block, 'LM_ID')
    star = _prop(block, 'STAR') if kind == 'chebi' else ''
    mb = block.split('M  END', 1)[0]
    if 'M  END' not in block or len(mb.strip()) == 0:
        return ('empty', sid)
    mol = Chem.MolFromMolBlock(mb + 'M  END\n', sanitize=True)
    if mol is None:
        return ('parse', sid)
    if mol.GetNumAtoms() == 0:
        return ('empty', sid)
    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()) or 'R#' in mb or ' R ' in mb:
        return ('dummy/R-group', sid)
    if any(a.GetIsotope() != 0 for a in mol.GetAtoms()):
        return ('isotope', sid)
    try:
        m2 = rdMolStandardize.LargestFragmentChooser(preferOrganic=True).choose(mol)
        m2 = rdMolStandardize.Uncharger().uncharge(m2)
        Chem.SanitizeMol(m2)
    except Exception:
        return ('standardise', sid)
    if not any(a.GetAtomicNum() == 6 for a in m2.GetAtoms()):
        return ('no carbon', sid)
    smi = Chem.MolToSmiles(m2)
    m3 = Chem.MolFromSmiles(smi)
    if m3 is None:
        return ('reparse', sid)
    ik = Chem.MolToInchiKey(m3)
    if not ik:
        return ('no inchikey', sid)
    return ('ok', sid, star, ik[:14], smi, float(CalcExactMolWt(m3)))


def build(coco_keys, workers):
    rows, drops, n_std = [], {}, {}
    with Pool(workers) as pool:
        for kind in ('chebi', 'lmsd'):
            k = 0
            for r in pool.imap(std_one, ((kind, b) for b in iter_records(kind)), chunksize=256):
                if r[0] != 'ok':
                    drops[r[0]] = drops.get(r[0], 0) + 1
                    continue
                k += 1
                rows.append((kind,) + r[1:])
            n_std[kind] = k
            print(f'[o7] {kind}: 標準化 {k} 件', flush=True)
    seen, uniq = set(), []
    for r in rows:
        if r[3] in seen:
            continue
        seen.add(r[3]); uniq.append(r)
    new = [r for r in uniq if r[3] not in coco_keys]
    assert len(new) > 0
    return new, dict(drops=drops, standardised=n_std, unique=len(uniq), new_vs_coconut=len(new),
                     new_chebi=sum(r[0] == 'chebi' for r in new), new_lmsd=sum(r[0] == 'lmsd' for r in new))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--coco', default=str(COCO / 'coco_meta.pkl'), help='除く key の COCONUT bank の meta (pickle の keys)')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    from casmi.channels.pubfp import fingerprints_pub
    t0 = time.time()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    coco_keys = set(pickle.load(open(a.coco, 'rb'))['keys'])
    assert len(coco_keys) > 100000, len(coco_keys)
    new, st = build(coco_keys, workers)
    fp_bits = np.load(COCO / 'fp_bits.npy')
    assert len(fp_bits) == 6930
    meta = dict(keys=[r[3] for r in new], smiles=[r[4] for r in new],
                source=['ChEBI' if r[0] == 'chebi' else 'LIPID MAPS LMSD' for r in new],
                src_id=[r[1] for r in new], star=[r[2] for r in new])
    mass = np.array([r[5] for r in new], dtype=np.float64)
    fp = fingerprints_pub(meta['smiles'], fp_bits)
    assert fp.shape == (len(new), 867) and fp.any(1).mean() > 0.99, fp.shape
    od = OUT / a.name
    od.mkdir(parents=True, exist_ok=True)
    pickle.dump(meta, open(od / 'bio_meta.pkl', 'wb'))
    np.save(od / 'bio_mass.npy', mass)
    np.save(od / 'bio_fp.npy', fp)
    st.update(coco=a.coco, n_coco_keys=len(coco_keys), sec=round(time.time() - t0, 1))
    json.dump(st, open(od / 'stats.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(st, ensure_ascii=False))
    if a.check:
        sm = pickle.load(open(SERG / 'bio_meta.pkl', 'rb'))
        smass = np.load(SERG / 'bio_mass.npy'); sfp = np.load(SERG / 'bio_fp.npy')
        A, B = meta['keys'], sm['keys']
        sa, sb = set(A), set(B)
        ia = {k: i for i, k in enumerate(A)}
        com = [k for k in B if k in sa]
        jb = {k: i for i, k in enumerate(B)}
        smi_eq = np.mean([meta['smiles'][ia[k]] == sm['smiles'][jb[k]] for k in com])
        mdiff = max(abs(mass[ia[k]] - smass[jb[k]]) for k in com)
        fp_their_smi = fingerprints_pub(list(sm['smiles']), fp_bits)
        order_eq = [k for k in A if k in sb] == [k for k in B if k in sa]
        out = dict(n_mine=len(A), n_theirs=len(B), common=len(com), only_mine=len(sa - sb), only_theirs=len(sb - sa),
                   jaccard=round(len(com) / len(sa | sb), 5), order_equal_on_common=order_eq, smiles_equal_on_common=round(float(smi_eq), 5),
                   mass_maxdiff_common=float(mdiff),
                   fp_fn_identity_rows=round(float((fp_their_smi == sfp).all(1).mean()), 6),
                   only_theirs_by_src={s: sum(1 for k in sb - sa if sm['source'][jb[k]] == s) for s in set(sm['source'])},
                   only_mine_by_src={s: sum(1 for k in sa - sb if meta['source'][ia[k]] == s) for s in set(meta['source'])},
                   stats_mine=st, stats_theirs=json.load(open(SERG / 'stats.json')))
        EV.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(EV / f'o7_identity_{a.name}.json', 'w'), ensure_ascii=False, indent=1)
        print(json.dumps({k: v for k, v in out.items() if not k.startswith('stats')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
