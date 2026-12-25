"""PubChem CID-SMILES + CID-Mass -> mass-sorted candidate table (work/pubchem/pc_{mass,off,smiles,cid}.npy).

Filters: organic (C,H + N,O,P,S,F,Cl,Br,I only), monoisotopic mass 150-1250, single fragment, no isotopes.
Stereo markers are stripped so stereoisomers collapse to one string (the metric ignores stereo).
"""
import os, sys, gzip, time, re, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np

ALLOWED = set('CHNOPSFClBrI'.replace('Cl', '').replace('Br', '')) | {'Cl', 'Br'}
FORMULA_RE = re.compile(r'([A-Z][a-z]?)(\d*)')
ISO_RE = re.compile(r'\[\d+[A-Za-z]')
STEREO_RE = re.compile(r'[@/\\]')


def formula_ok(f):
    pos = 0; has_c = False
    for m in FORMULA_RE.finditer(f):
        if m.start() != pos:
            return False
        pos = m.end()
        el = m.group(1)
        if el not in ALLOWED:
            return False
        if el == 'C':
            has_c = True
    return pos == len(f) and has_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smiles', default='data/external/pubchem/CID-SMILES.gz')
    ap.add_argument('--mass', default='data/external/pubchem/CID-Mass.gz')
    ap.add_argument('--out', default='work/pubchem'); ap.add_argument('--lo', type=float, default=150.0); ap.add_argument('--hi', type=float, default=1250.0)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    fs = gzip.open(a.smiles, 'rt'); fm = gzip.open(a.mass, 'rt')
    masses = []; cids = []; buf = bytearray(); offs = [0]
    n_in = n_keep = 0
    ls = fs.readline()
    for lm in fm:
        n_in += 1
        p = lm.rstrip('\n').split('\t')
        if len(p) < 3:
            continue
        cid = int(p[0]); formula = p[1]
        try:
            mass = float(p[2])
        except ValueError:
            continue
        if not (a.lo <= mass <= a.hi) or not formula_ok(formula):
            continue
        # advance the SMILES stream to this CID (both sorted by CID)
        while ls:
            q = ls.split('\t', 1)
            c2 = int(q[0])
            if c2 >= cid:
                break
            ls = fs.readline()
        if not ls:
            break
        q = ls.rstrip('\n').split('\t', 1)
        if int(q[0]) != cid or len(q) < 2:
            continue
        smi = q[1]
        if '.' in smi or ISO_RE.search(smi):
            continue
        smi = STEREO_RE.sub('', smi)
        masses.append(mass); cids.append(cid)
        b = smi.encode('ascii', 'ignore'); buf += b; offs.append(len(buf))
        n_keep += 1
        if n_keep % 5_000_000 == 0:
            print(f'  {n_in:,} read, {n_keep:,} kept, {len(buf)/1e9:.2f} GB, {time.time()-t0:.0f}s', flush=True)
        if a.limit and n_keep >= a.limit:
            break
    masses = np.array(masses, np.float64); cids = np.array(cids, np.int64); offs = np.array(offs, np.int64)
    buf = np.frombuffer(bytes(buf), dtype=np.uint8)
    o = np.argsort(masses, kind='stable')
    print(f'sorting {len(o):,} rows ... ({time.time()-t0:.0f}s)', flush=True)
    lens = np.diff(offs)
    new_off = np.concatenate([[0], np.cumsum(lens[o])]).astype(np.int64)
    new_buf = np.empty(len(buf), np.uint8)
    pos = 0
    for k, i in enumerate(o):
        s, e = offs[i], offs[i + 1]
        new_buf[pos:pos + e - s] = buf[s:e]; pos += e - s
        if k % 20_000_000 == 0 and k:
            print(f'  rewrite {k:,}', flush=True)
    np.save(f'{a.out}/pc_mass.npy', masses[o]); np.save(f'{a.out}/pc_cid.npy', cids[o])
    np.save(f'{a.out}/pc_off.npy', new_off); np.save(f'{a.out}/pc_smiles.npy', new_buf)
    print(f'done: {n_in:,} read, {n_keep:,} kept, smiles bytes {len(new_buf)/1e9:.2f} GB, {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
