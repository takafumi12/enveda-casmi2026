"""PROP-103 段 3 (δ′4 の提出版): 提出 NB の入力 Dataset 4 本を実体で作る (symlink のまま上げない。同じ fs の file は hardlink)。

δ4 の NB (casmi26-p102s-src、入力 p071-assets・p026-pctier・pcl・p102-own) の 4 本を全て自前の版に替える (設計は PROP-103 §10 s3c):
  casmi26-p103-assets  (p071-assets の替え) = 資産の木 data/processed/p103/s2/assets_v1d/casmi26-p071-assets の実体に、さらに
      v4b res/fragnet の countsA・featB・sets・stageA・stageB ← s2/p102tables_v1/jh/res/fragnet (rec_* は v1d で tables_v1 済み)
      casmi26-pubchem-popularity-prior/pc_lsid ← pubchem_pop/pop.npy・pc_lpmid ← p103/o12/pop/pc_lpmid.npy (O1O2)、MANIFEST・README は自前
      coconut-casmi26-candidates/* ← p103/o3/c10/coconut-casmi26-candidates (O3)
      casmi-chebi-lmsd-structures/bio_* ← p103/o7/c10_coco (O7、ATTRIBUTION.md は残す)
      casmi26-ranker-features/rank_train.npz ← p103/o5/rows/seed0 (O5)
      casmi26-simulated-ranker-rows/{sim_rank_rows_nofp.npz,README.md} ← p103/o6/rows/seed0 (O6)
      casmi26-v4b-models/MANIFEST.json は files の sha256 を新しい木で計算し直した写し
      __pycache__ は MANIFEST_p026 か v4b MANIFEST に載る物だけ (手元の実行で出来た物は入れない)
      Ahmed の重み (fe_A/B/D・fpnet_0・ranker_v4b・v3)・GL/ICE・fp-models-v2・wheel は δ4 と同じく残す (LOADED が読まないことを NB で見る)
  casmi26-p103-pctier  (p026-pctier の替え) pc_{smiles,mass,off}.npy ← pubchem_idx/{smiles,mass,off}.npy (O1O2 と同じ)
  casmi26-p103-pcl     (casmi26-pcl の替え) ← p103/o8/c10/casmi26-pubchemlite-cc0-candidate-fingerprints の 3 本 (O8)
  casmi26-p103-own     (p102-own の替え) Q 全 train 4 本 (p102-own と同じバイト列)・D = s3/dft_full_v1/own_d_full_s11/dft_ema.pt・
      ranker = s3/nodv/rankers/p2nodv_s11.pkl (141 列・derivation 0 を assert)・fragnet/{stageA,stageB} ← s2/p102tables_v1/jh/res/fragnet・
      fragnet/rec_* ← s2/tables_v1/res/fragnet
I4: 置き換えた区分 (v2-pool・知名度・v4b res・COCONUT・BIO・PCL・engine 2 の学習行・pctier) の元の第三者の file と同じ sha256 の file が
    新しい Dataset に無いことを assert (定義の file fp_bits.npy・rec_* が同じバイト列なのは記録して許す)。各 Dataset に MANIFEST.json (sha256・元の path)
出力: data/processed/kaggle_assets/casmi26-p103-{assets,pctier,pcl,own}/、evidence experiments/evidence/p103-s3/assets_s3.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s3_assets.py [--only own]
"""
import argparse, hashlib, json, os, pickle, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
MAIN = (WT / 'data').resolve()
P = MAIN / 'processed'
KA = P / 'kaggle_assets'
A71 = (KA / 'casmi26-p071-assets').resolve()
TREE = P / 'p103/s2/assets_v1d/casmi26-p071-assets'
JH = P / 'p103/s2/p102tables_v1/jh/res/fragnet'
EV = WT / 'experiments/evidence/p103-s3'
OWNER = 'kanekotakafumi'
SAME_OK = ('fp_bits.npy', 'rec_ok.npy', 'rec_aoff.npy', 'rec_atom.npy', 'rec_boff.npy', 'rec_bond.npy')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def put(src, dst):
    src = Path(src).resolve()
    assert src.is_file() and (src.stat().st_size > 0 or src.suffix == '.py'), ('入力が無いか空', src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)
    return str(src)


def meta(dd, title, desc):
    json.dump(dict(title=title, id=f'{OWNER}/{title}', licenses=[dict(name='other')], description=desc),
              open(dd / 'dataset-metadata.json', 'w'), indent=1)


def finish(dd, srcs, forbid, title):
    """MANIFEST.json を書き、I4 (元の第三者の file と同じバイト列が無い) を assert する"""
    files = sorted(str(p.relative_to(dd)) for p in dd.rglob('*') if p.is_file() and p.name not in ('MANIFEST.json', 'dataset-metadata.json'))
    with ThreadPoolExecutor(4) as ex:
        h = dict(zip(files, ex.map(lambda r: sha(dd / r), files)))
    same = sorted(r for r in files if h[r] in forbid)
    # 自前の builder (data/processed/p103 の下) の出力が元と同じバイト列なのは再現 (gate 0-b の完全一致、例 analog_struct/train_*) → 記録して許す
    own = str(P / 'p103') + '/'
    bad = [r for r in same if os.path.basename(r) not in SAME_OK and not str(srcs.get(r, '')).startswith(own)]
    assert not bad, (title, '置き換えた区分に元の第三者の file と同じバイト列が残る', bad)
    assert not any((dd / r).is_symlink() for r in files), (title, 'symlink が残る')
    man = dict(dataset=f'{OWNER}/{title}', prop='PROP-103 stage 3 (delta-prime: own candidate pool pool_v1 and own intermediates)',
               sha256=h, source={r: os.path.relpath(srcs[r], MAIN) if r in srcs else None for r in files},
               same_bytes_as_third_party=same)
    json.dump(man, open(dd / 'MANIFEST.json', 'w'), indent=1)
    return dict(n=len(files), bytes=sum((dd / r).stat().st_size for r in files), same_bytes_as_third_party=same,
                manifest_sha=sha(dd / 'MANIFEST.json'))


def forbid_of(root, prefixes):
    fs = [p for p in Path(root).rglob('*') if p.is_file() and any(str(p.relative_to(root)).startswith(x) for x in prefixes)]
    with ThreadPoolExecutor(4) as ex:
        return set(ex.map(sha, fs))


def build_assets():
    dd = KA / 'casmi26-p103-assets'
    m26 = json.load(open(A71 / 'MANIFEST_p026.json'))['files']
    v4m = json.load(open(TREE / 'casmi26-v4b-models/MANIFEST.json'))
    listed = set(m26) | {'casmi26-v4b-models/' + k for k in v4m['files']}
    over = {}
    for f in ('countsA.npz', 'featB.npz', 'sets.pkl', 'stageA.npz', 'stageB.txt'):
        over[f'casmi26-v4b-models/code/fe_v4/res/fragnet/{f}'] = JH / f
    over['casmi26-pubchem-popularity-prior/pc_lsid.npy'] = P / 'pubchem_pop/pop.npy'
    over['casmi26-pubchem-popularity-prior/pc_lpmid.npy'] = P / 'p103/o12/pop/pc_lpmid.npy'
    for f in ('coco_fp.npy', 'coco_mass.npy', 'coco_meta.pkl', 'fp_bits.npy'):
        over[f'coconut-casmi26-candidates/{f}'] = P / 'p103/o3/c10/coconut-casmi26-candidates' / f
    for f in ('bio_fp.npy', 'bio_mass.npy', 'bio_meta.pkl'):
        over[f'casmi-chebi-lmsd-structures/{f}'] = P / 'p103/o7/c10_coco' / f
    over['casmi26-ranker-features/rank_train.npz'] = P / 'p103/o5/rows/seed0/rank_train.npz'
    for f in ('sim_rank_rows_nofp.npz', 'README.md'):
        over[f'casmi26-simulated-ranker-rows/{f}'] = P / 'p103/o6/rows/seed0' / f
    skip = {'casmi26-v4b-models/MANIFEST.json', 'casmi26-pubchem-popularity-prior/MANIFEST.json',
            'casmi26-pubchem-popularity-prior/README.md', 'dataset-metadata.json'}
    if dd.exists():
        shutil.rmtree(dd)
    srcs, n_pyc_skip = {}, 0
    for root, _, fs in os.walk(TREE, followlinks=True):
        for f in fs:
            rel = os.path.relpath(os.path.join(root, f), TREE)
            if rel in skip:
                continue
            if '__pycache__' in rel.split('/') and rel not in listed:
                n_pyc_skip += 1
                continue
            srcs[rel] = put(over.get(rel, os.path.join(root, f)), dd / rel)
    miss = sorted(set(over) - set(srcs))
    assert not miss, ('置き換え先が木に無い', miss)
    # v4b の MANIFEST の files を新しい木で計算し直す (NB の cell 1 が全部照合する)
    v4m = json.loads(json.dumps(v4m))
    for k in v4m['files']:
        v4m['files'][k] = sha(dd / 'casmi26-v4b-models' / k)
    v4m['p103_note'] = ('PROP-103 stage 3: pool-aligned tables (analog_struct, frag2, fragnet, derivation) rebuilt by us on pool_v1 '
                        'with our own builder; sha256 recomputed. Code files are the MIT-licensed upstream code, unchanged.')
    json.dump(v4m, open(dd / 'casmi26-v4b-models/MANIFEST.json', 'w'), indent=1)
    srcs['casmi26-v4b-models/MANIFEST.json'] = str(TREE / 'casmi26-v4b-models/MANIFEST.json')
    pp = dd / 'casmi26-pubchem-popularity-prior'
    pm = {f: dict(bytes=(pp / f).stat().st_size, sha256=sha(pp / f)) for f in sorted(os.listdir(pp)) if f.endswith('.npy')}
    json.dump(dict(dataset=f'{OWNER}/casmi26-p103-assets', note='PubChem popularity prior rebuilt by us (PROP-103 O1/O2): pc_* aligned to our '
                   'PubChem index (casmi26-p103-pctier), pool_* aligned to our candidate pool pool_v1.', files=pm), open(pp / 'MANIFEST.json', 'w'), indent=1)
    open(pp / 'README.md', 'w').write('# PubChem popularity prior (own build, PROP-103)\n\nlog(1 + PubChem literature / patent counts) per structure, '
                                     'built by our own code from PubChem public data (CC0). pc_*.npy rows align with casmi26-p103-pctier, '
                                     'pool_*.npy rows align with our candidate pool (casmi26-v2-pool directory, pool_v1).\n')
    meta(dd, 'casmi26-p103-assets', 'PROP-103: inference assets with our own candidate pool (pool_v1) and our own rebuilt intermediate tables '
                                    '(pool-aligned feature tables, popularity prior, COCONUT/ChEBI-LIPID MAPS banks, engine-2 ranker rows). '
                                    'Upstream MIT-licensed code and third-party weights are kept unchanged with their notices.')
    forbid = forbid_of(A71, ('casmi26-v2-pool/', 'casmi26-pubchem-popularity-prior/', 'casmi26-v4b-models/code/fe_v4/res/',
                             'coconut-casmi26-candidates/', 'casmi-chebi-lmsd-structures/bio_', 'casmi26-ranker-features/',
                             'casmi26-simulated-ranker-rows/'))
    out = finish(dd, srcs, forbid, 'casmi26-p103-assets')
    out.update(n_pycache_skipped=n_pyc_skip, replaced=sorted(over) + sorted(skip - {'dataset-metadata.json'}))
    return out


def build_pctier():
    dd = KA / 'casmi26-p103-pctier'
    if dd.exists():
        shutil.rmtree(dd)
    dd.mkdir(parents=True)
    srcs = {f'pc_{k}.npy': put(P / 'pubchem_idx' / f'{k}.npy', dd / f'pc_{k}.npy') for k in ('smiles', 'mass', 'off')}
    meta(dd, 'casmi26-p103-pctier', 'PROP-103: PubChem candidate index (SMILES, monoisotopic mass, offsets) built by our own code from PubChem (CC0).')
    return finish(dd, srcs, forbid_of(KA / 'casmi26-p026-pctier', ('pc_',)), 'casmi26-p103-pctier')


def build_pcl():
    dd = KA / 'casmi26-p103-pcl'
    src = P / 'p103/o8/c10/casmi26-pubchemlite-cc0-candidate-fingerprints'
    if dd.exists():
        shutil.rmtree(dd)
    dd.mkdir(parents=True)
    srcs = {f: put(src / f, dd / f) for f in ('pubchemlite_fp.npy', 'pubchemlite_mass.npy', 'pubchemlite_meta.pkl')}
    meta(dd, 'casmi26-p103-pcl', 'PROP-103: PubChemLite (CC0) candidate fingerprints rebuilt by our own code (O8).')
    return finish(dd, srcs, forbid_of(KA / 'casmi26-pcl', ('pubchemlite_',)), 'casmi26-p103-pcl')


def build_own():
    dd = KA / 'casmi26-p103-own'
    if dd.exists():
        shutil.rmtree(dd)
    S3 = P / 'p103/s3'
    rk = pickle.load(open(S3 / 'nodv/rankers/p2nodv_s11.pkl', 'rb'))
    assert len(rk['features']) == 141 and not any(f.startswith('derivation') for f in rk['features']) and len(rk['boosters']) == 4, '[p103 s3] ranker の形'
    src = {f'fp_{k}_all_qfull_s{s}_last.pt': KA / 'casmi26-p102-own' / f'fp_{k}_all_qfull_s{s}_last.pt' for k in ('single', 'merged') for s in (7, 17)}
    src['p103_own_d_full.pt'] = S3 / 'dft_full_v1/own_d_full_s11/dft_ema.pt'
    src['p103_p2nodv_s11.pkl'] = S3 / 'nodv/rankers/p2nodv_s11.pkl'
    for f in ('stageA.npz', 'stageB.txt'):
        src[f'fragnet/{f}'] = JH / f
    for x in ('ok', 'aoff', 'atom', 'boff', 'bond'):
        src[f'fragnet/rec_{x}.npy'] = P / 'p103/s2/tables_v1/res/fragnet' / f'rec_{x}.npy'
    m102 = json.load(open(KA / 'casmi26-p102-own/MANIFEST.json'))['sha256']
    srcs = {r: put(s, dd / r) for r, s in src.items()}
    for r in src:
        if r.startswith('fp_'):
            assert sha(dd / r) == m102[r], ('Q が p102-own と違う', r)
    lic = open(A71 / 'casmi26-v4b-models/LICENSE-NOTICE.txt').read()
    open(dd / 'LICENSE-NOTICE.txt', 'w').write(
        'p103_own_d_full.pt is fine-tuned by us (competition train data only, decoys from our own candidate pool) from the DreaMS '
        'self-supervised checkpoint (Bushuiev et al., Nature Biotechnology 2025; weights MIT / CC-BY-4.0, code MIT). Redistributed under the same terms with this attribution.\n'
        'All other files were trained / built by us from the competition train data and our own candidate pool, with our own code.\n\n' + lic[lic.index('MIT License'):])
    meta(dd, 'casmi26-p103-own', 'PROP-103 stage 3: self-trained engine-1 assets on our own candidate pool (FPNet Q full-train x4, DreaMS fine-tune D, '
                                 'LightGBM ranker without derivation features, fragnet tables). No third-party trained weights.')
    forbid = forbid_of(A71, ('casmi26-v4b-models/',)) | forbid_of(KA / 'casmi26-p102-own', ('p102_', 'fragnet/stage'))
    return finish(dd, srcs, forbid, 'casmi26-p103-own')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='assets,pctier,pcl,own')
    a = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    evp = EV / 'assets_s3.json'
    ev = json.load(open(evp)) if evp.exists() else {}
    for w in a.only.split(','):
        ev[w] = dict(assets=build_assets, pctier=build_pctier, pcl=build_pcl, own=build_own)[w]()
        print(f'[p103 s3 assets] {w}', json.dumps({k: v for k, v in ev[w].items() if k != 'replaced'}, ensure_ascii=False), flush=True)
        json.dump(ev, open(evp, 'w'), indent=1, ensure_ascii=False)
