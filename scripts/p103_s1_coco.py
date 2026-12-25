"""[PROP-103 段 1 O3] engine 2 の COCONUT bank (prvsiyan/coconut-casmi26-candidates、coco_meta/fp/mass 436,389 行) を、
prvsiyan の公開の元のコード (cubres reproduction/legacy-v2/public_source の build_coconut.py、byte 保存) で手元の COCONUT 10-2026 から作る。

手順:
  (1) build_coconut.py の norm (最大 fragment → RemoveHs → 重原子 5〜120・電荷なし・質量 100〜1300 → IK14・SMILES・式・mass) を
      元のファイルから import してそのまま当て、元のコードと同じく np_likeness の降順で並べて IK14 の初出を残す (= coconut_clean)
      元のコードの入力は COCONUT 09-2026 の CSV (手元に無い)。手元は 10-2026 だけ → 版の差は identity の数えに出る
  (1b) train の構造 (data/raw/train.parquet の inchikey14) を除く: build_pool.py の `add = coco[~coco.ik14.isin(set(tr_keys))]` と同じ
      (元の bank は train の key を 1 つも含まない。10-25 の 1 回目の照合で、除かないと自前だけの 25,610 行が全部 train の key だった)
      元のコードの tr_keys は旧 train (struct_fp_meta、275,810 構造) の key、手元は今の train.parquet の key
  (2) FP = engine 2 の 6,930 bit (src/casmi/channels/pubfp.fingerprints_pub、build_pool.py の fp_and_mass と同じ 4 種の連結を fp_bits で選ぶ。
      fp_bits は O4 で自前の規則から再現済み (Jaccard 1.0、evidence p103-s0/fp6930.json) なので元のファイルを写す)
  (3) mass の昇順 (bank の card: sorted ascending)。同じ mass の並びは元のコードが残っていない (export の wrapper は未回収) →
      (mass, IK14) の辞書順に固定し、元の bank の同じ mass の中の並びと比べて記録する
出力: data/processed/p103/o3/<name>/coconut-casmi26-candidates/{coco_meta.pkl, coco_fp.npy, coco_mass.npy, fp_bits.npy}・stats.json
identity (--check): 元の bank と key の集合・共通 key の SMILES・mass・FP・並び、元の SMILES に自前の FP 関数を当てた一致
  → experiments/evidence/p103-s1/o3_identity.json
usage: CASMI_MAX_WORKERS=15 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p103_s1_coco.py --name c10 --check
"""
import argparse, importlib.util, json, os, pickle, shutil, sys, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
MAIN = Path(os.path.realpath(ROOT / 'data'))
PUBSRC = MAIN / 'external/cubres_enveda_casmi/repo/reproduction/legacy-v2/public_source'
CSV = MAIN / 'external/coconut/coconut_csv-10-2026.zip'
ORIG = MAIN / 'processed/kaggle_assets/casmi26-p071-assets/coconut-casmi26-candidates'
OUT = MAIN / 'processed/p103/o3'
EV = ROOT / 'experiments/evidence/p103-s1'
DS = 'coconut-casmi26-candidates'


def load_build_coconut():
    spec = importlib.util.spec_from_file_location('build_coconut', PUBSRC / 'build_coconut.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules['build_coconut'] = mod       # fork の子が pickle で norm を引けるように
    spec.loader.exec_module(mod)
    return mod


def clean(workers):
    bc = load_build_coconut()
    t0 = time.time()
    df = pd.read_csv(CSV, usecols=['canonical_smiles', 'molecular_formula', 'np_likeness'], low_memory=False)
    n_rows = len(df)
    assert n_rows > 500000, n_rows
    args = list(zip(df.canonical_smiles.astype(str), df.np_likeness.fillna(0).astype(float)))
    with get_context('fork').Pool(workers) as p:
        res = p.map(bc.norm, args, chunksize=400)
    res = [r for r in res if r]
    n_norm = len(res)
    out = pd.DataFrame(res, columns=['ik14', 'smiles', 'formula', 'mass', 'np_likeness'])
    out = out.sort_values('np_likeness', ascending=False).drop_duplicates('ik14')   # build_coconut.py と同じ 2 行
    print(f'[o3] COCONUT 10-2026 {n_rows} 行 → norm {n_norm} → IK14 一意 {len(out)} ({time.time() - t0:.0f}s)', flush=True)
    return out.reset_index(drop=True), dict(csv_rows=n_rows, normalized=n_norm, unique_ik14=len(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    from casmi.channels.pubfp import fingerprints_pub
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    t0 = time.time()
    cc, st = clean(workers)
    od = OUT / a.name
    od.mkdir(parents=True, exist_ok=True)
    cc.to_parquet(od / 'coconut_clean.parquet', index=False)
    import pyarrow.parquet as pq, pyarrow.compute as pc
    trk = set(pc.unique(pq.read_table(MAIN / 'raw/train.parquet', columns=['inchikey14']).column('inchikey14')).to_pylist())
    assert len(trk) > 200000, len(trk)
    n0 = len(cc)
    cc = cc[~cc.ik14.isin(trk)].reset_index(drop=True)
    st.update(n_train_keys=len(trk), dropped_train_keys=n0 - len(cc))
    o = np.lexsort((cc.ik14.values.astype(str), cc.mass.values))          # mass、同じ mass は IK14 の辞書順
    cc = cc.iloc[o].reset_index(drop=True)
    bits = np.load(ORIG / 'fp_bits.npy')
    assert len(bits) == 6930
    fp = fingerprints_pub(list(cc.smiles), bits, workers=workers)
    assert fp.shape == (len(cc), 867) and fp.any(1).mean() > 0.99, fp.shape
    mass = cc.mass.values.astype(np.float64)
    assert np.all(np.diff(mass) >= 0) and np.isfinite(mass).all()
    dd = od / DS
    dd.mkdir(parents=True, exist_ok=True)
    meta = dict(keys=np.asarray(cc.ik14.values, dtype=object), smiles=np.asarray(cc.smiles.values, dtype=object), nbits=6930)
    pickle.dump(meta, open(dd / 'coco_meta.pkl', 'wb'), protocol=4)
    np.save(dd / 'coco_fp.npy', fp)
    np.save(dd / 'coco_mass.npy', mass)
    shutil.copyfile(ORIG / 'fp_bits.npy', dd / 'fp_bits.npy')
    st.update(rows=len(cc), mass_range=[float(mass.min()), float(mass.max())], tie_order='(mass, IK14)', sec=round(time.time() - t0, 1),
              source_code=str(PUBSRC / 'build_coconut.py'), csv=str(CSV))
    json.dump(st, open(od / 'stats.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(st, ensure_ascii=False), flush=True)
    if not a.check:
        return
    om = pickle.load(open(ORIG / 'coco_meta.pkl', 'rb'))
    ofp = np.load(ORIG / 'coco_fp.npy'); omass = np.load(ORIG / 'coco_mass.npy')
    A, B = list(map(str, meta['keys'])), list(map(str, om['keys']))
    sa, sb = set(A), set(B)
    ia = {k: i for i, k in enumerate(A)}; jb = {k: i for i, k in enumerate(B)}
    com = [k for k in B if k in sa]
    ca = np.array([ia[k] for k in com]); cb = np.array([jb[k] for k in com])
    smi_eq = np.array([meta['smiles'][i] == om['smiles'][j] for i, j in zip(ca, cb)])
    fp_eq = (fp[ca] == ofp[cb]).all(1)
    mdiff = np.abs(mass[ca] - omass[cb])
    # 元の SMILES に自前の FP 関数を当てた一致 (FP 関数の identity、元の rdkit の版との差を含む)
    fp_their = fingerprints_pub(list(map(str, om['smiles'])), bits, workers=workers)
    fpfn = (fp_their == ofp).all(1)
    # 元の bank の並び: mass の昇順か・同じ mass の中で IK14 の辞書順か (記述)
    om_sorted = bool(np.all(np.diff(omass) >= 0))
    tie = pd.DataFrame({'m': omass, 'k': B})
    grp = tie.groupby('m', sort=False).k.apply(list)
    multi = grp[grp.map(len) > 1]
    tie_lex = float(np.mean([list(v) == sorted(v) for v in multi])) if len(multi) else None
    # train の key との重なり (bank が train 構造を含むか、build_pool は含まない側を足す)
    ex_smi = [(B[j], om['smiles'][j], meta['smiles'][i]) for i, j in zip(ca[~smi_eq][:5], cb[~smi_eq][:5])]
    ex_mass = [(B[j], om['smiles'][j], meta['smiles'][i], float(omass[j]), float(mass[i])) for i, j in zip(ca[mdiff > 1e-6], cb[mdiff > 1e-6])]
    out = dict(n_mine=len(A), n_theirs=len(B), common=len(com), only_mine=len(sa - sb), only_theirs=len(sb - sa),
               jaccard=round(len(com) / len(sa | sb), 5),
               order_equal_on_common=[k for k in A if k in sb] == com,
               smiles_equal_on_common=round(float(smi_eq.mean()), 6), n_smiles_diff=int((~smi_eq).sum()),
               fp_equal_on_common=round(float(fp_eq.mean()), 6), n_fp_diff=int((~fp_eq).sum()),
               fp_diff_given_smiles_equal=int((~fp_eq & smi_eq).sum()),
               mass_maxdiff_common=float(mdiff.max()), n_mass_diff_gt_1e6=int((mdiff > 1e-6).sum()),
               fp_fn_identity_rows=round(float(fpfn.mean()), 6), fp_fn_n_diff=int((~fpfn).sum()),
               theirs_sorted_by_mass=om_sorted, theirs_n_tie_groups=int(len(multi)), theirs_tie_lex_frac=tie_lex,
               in_train_mine=sum(k in trk for k in sa), in_train_theirs=sum(k in trk for k in sb),
               only_theirs_keys=sorted(sb - sa), ex_smiles_diff=ex_smi, ex_mass_diff=ex_mass, stats_mine=st)
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(EV / f'o3_identity_{a.name}.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'stats_mine'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
