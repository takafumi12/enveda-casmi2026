"""PROP-101 の engine 2 の特徴の書き出し (eng_runner.py の写しの前半)。p101_e2.py が engine の dir に置いて subprocess で回す。

eng_runner.py (b421 cell 6) と同じ設定 (fp_bits の差し替え・W_A・SEEDS・N_ANALOG 200) で、casmi_engine.main の
channels と MetFrag までを呼び、ranker に入る特徴 (ranker (b) = ours の 51 列 zlog なし、ranker (a) = pv の 31 列 zlog あり) を
分子ごとに保存する (score_molecules と同じ組み立て)。ranker の学習と採点は p101_e2.py --stage fit (腕ごとに 1 回学び、全 comp に当てる、
レビュー R1)。--dump のときは (b) の照合用に候補・library の類似・類縁・MetFrag も保存する。
usage (engine の dir の中で): python p101_runner.py <test> <train> <outdir> <ours_npz> [--dump]
"""
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
    test, train, outdir, ours_npz = sys.argv[1:5]
    dump = '--dump' in sys.argv[5:]
    import pyarrow.parquet as pq
    import casmi_engine as E
    _orig_find = E.find

    def _find(n):                                  # eng_runner と同じ: prvsiyan の 6,930 bit の fp_bits を使う
        if n == 'fp_bits.npy':
            return os.path.join(os.path.dirname(_orig_find('coco_fp.npy')), 'fp_bits.npy')
        return _orig_find(n)
    E.find = _find
    E.RANK.W_A = (0.35, 0.55); E.RANK.SEEDS = (0, 1); E.CFG.N_ANALOG = 200
    fp_models = sorted(p for p in glob.glob('/kaggle/input/**/fp_*.pt', recursive=True) if 'casmi26-fp-models-v2' in p)
    assert len(fp_models) == 2, fp_models
    blocks = [str(b) for b in np.load(ours_npz, allow_pickle=True)["blocks"]]
    workers = len(os.sched_getaffinity(0))
    T0 = time.time()
    import torch
    import pv_fp
    L = E.load_library(train); E.log(f"library {len(L['prec']):,} spectra")
    E.POOL = E.build_pool(L, workers)
    L["row_p"] = E.POOL["k2i"].reindex(L["ik"]).fillna(-1).values.astype(np.int64)
    del L["ik"], L["smi"]
    I = E.build_index(L)
    E._p93.attach(L, I, train)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    single, merged, _ = pv_fp.load_fp_models(fp_models, dev)
    E.log(f"fp models: {len(single)} single + {len(merged)} merged on {dev}")
    te = pq.read_table(test).to_pandas()
    mols, recs = E.compute_channels(L, I, (single, merged, dev), te)
    print('[p093] SUMMARY', json.dumps(E._p93.summary()), flush=True)
    del L, I
    E.compute_frag(recs, workers)
    assert sum(len(r["cand"]) > 0 for r in recs) >= 240, "候補のある分子が少なすぎる"
    F, D = [], []
    for r in recs:            # score_molecules と同じ組み立て (ours: use_fp=False → zlog=None、pv: blocks ['base'] で zlog あり)
        if not len(r["cand"]):
            continue
        cfp = E.pool_fps(r["cand"])
        Xo = np.hstack([E.BLOCKS[b](dict(r, zlog=None), cfp) for b in blocks]).astype(np.float32)
        Xp = np.hstack([E.BLOCKS[b](r, cfp) for b in ["base"]]).astype(np.float32)
        assert Xo.shape[1] == 51 and Xp.shape[1] == 31, (Xo.shape, Xp.shape)
        F.append(dict(mid=str(r["mid"]), smiles=[E.POOL["smiles"][c] for c in r["cand"]], Xo=Xo, Xp=Xp))
        if dump:              # (b) の照合用: make_ranker3 の build が cache から読む材料と同じもの
            ana = r["ana"] or []
            ids = np.array([p for p, _ in ana], np.int64)
            D.append(dict(mid=str(r["mid"]), cfp=np.packbits(cfp.astype(np.uint8), axis=1), nbits=cfp.shape[1],
                          lib=np.asarray(r["lib"], np.float32), frag=np.asarray(r["frag"], np.float32),
                          afp=np.packbits(E.pool_fps(ids).astype(np.uint8), axis=1) if len(ids) else None,
                          asim=np.array([s for _, s in ana], np.float32)))
    pickle.dump(F, open(os.path.join(outdir, 'feats.pkl'), 'wb'))
    if dump:
        pickle.dump(D, open(os.path.join(outdir, 'rows_dump.pkl'), 'wb'))
    json.dump(dict(secs=round(time.time() - T0), device=dev, workers=workers, n_mol_cand=len(F), blocks=blocks),
              open(os.path.join(outdir, 'runner_meta.json'), 'w'), indent=1)
    print('[p101] done feats', len(F), round(time.time() - T0), flush=True)
