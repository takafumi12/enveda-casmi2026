"""PROP-087 段 0 の切り分け: 2 つのデータディレクトリで、拡散に渡る入力 (X・y・node_mask) が同じかを分子ごとに比べる。

labels の smiles をダミー (原子だけ) にすると生成が崩れた (有効 1 本 vs 35 本)。原子の並び・括弧では説明できなかったので、
拡散に実際に渡る量 (X = 原子の one-hot・y = encoder の FP を落とした条件・node_mask・E) を直接比べる。
usage: CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_duallgd/bin/python scripts/p087_diag_input.py \\
         --a data/processed/p087/run/Q20_true --b data/processed/p087/run/Q20 --out experiments/evidence/p087-s0/diag_input.json
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.realpath(os.path.join(ROOT, 'data'))
EXT = os.path.join(DATA, 'external/duallgd')
REPO = os.path.join(EXT, 'DualLGD')
CKPT = os.path.join(EXT, 'ckpt/checkpoints/duallgd_msg.ckpt')
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'src'))
sys.path.insert(0, HERE)
from p087_identity import load_cfg, batches, _to   # 同じ読み口を使う


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ckpt', default=CKPT)
    a = ap.parse_args()
    import torch
    _orig = torch.load
    def _load(*ar, **kw):
        kw['weights_only'] = False
        ck = _orig(*ar, **kw)
        if isinstance(ck, dict) and 'pytorch-lightning_version' not in ck:
            import pytorch_lightning as pl
            ck['pytorch-lightning_version'] = pl.__version__
        return ck
    torch.load = _load
    import pandas as pd
    da, db = [os.path.join(os.path.realpath(x), 'data/msg') for x in (a.a, a.b)]
    from src.diffusion_model_spec2mol import Spec2MolDenoisingDiffusion
    from src.diffusion.extra_features import ExtraFeatures
    from src.diffusion.extra_features_molecular import ExtraMolecularFeatures
    from src.metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete
    from src.analysis.visualization import MolecularVisualization
    from src.datasets import spec2mol_dataset
    import src.utils as U
    ba, cfg_a, dm_a = batches(da, 'diaga', None)
    bb, cfg_b, dm_b = batches(db, 'diagb', None)
    infos = spec2mol_dataset.Spec2MolDatasetInfos(dm_a, cfg_a)
    dom = ExtraMolecularFeatures(dataset_infos=infos)
    ext = ExtraFeatures(cfg_a.model.extra_features, dataset_info=infos)
    infos.compute_input_output_dims(datamodule=dm_a, extra_features=ext, domain_features=dom)
    model = Spec2MolDenoisingDiffusion.load_from_checkpoint(
        a.ckpt, cfg=cfg_a, dataset_infos=infos, train_metrics=TrainMolecularMetricsDiscrete(infos),
        visualization_tools=MolecularVisualization(cfg_a.dataset.remove_h, dataset_infos=infos),
        extra_features=ext, domain_features=dom, map_location='cpu')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(dev).eval()
    rows = []
    common = [k for k in ba if k in bb]
    with torch.no_grad():
        for k in common:
            out = {}
            for tag, bt in (('a', ba[k]), ('b', bb[k])):
                b = _to(bt, dev)
                o, aux = model.encoder(b)
                g = b['graph']
                y = model.merge_function(o) if model.merge == 'downproject_4096' else None
                X, nm = U.to_dense(g.x, g.edge_index, g.edge_attr, g.batch)
                out[tag] = dict(atoms=sorted(int(i) for i in g.x.argmax(1).cpu().numpy()),
                                n_atoms=int(g.x.shape[0]), n_bonds=int(g.edge_index.shape[1]),
                                y=None if y is None else y.flatten().float().cpu().numpy(),
                                fp=o.flatten().float().cpu().numpy(),
                                node_mask_sum=int(nm.sum()), E_nonzero=int((X.E.argmax(-1) > 0).sum()))
            A, B = out['a'], out['b']
            rows.append(dict(spec=k, atoms_equal=A['atoms'] == B['atoms'], n_atoms=(A['n_atoms'], B['n_atoms']),
                             n_bonds=(A['n_bonds'], B['n_bonds']), node_mask=(A['node_mask_sum'], B['node_mask_sum']),
                             E_nonzero=(A['E_nonzero'], B['E_nonzero']),
                             fp_cos=float(np.dot(A['fp'], B['fp']) / (np.linalg.norm(A['fp']) * np.linalg.norm(B['fp']))),
                             y_cos=None if A['y'] is None else float(np.dot(A['y'], B['y']) / (np.linalg.norm(A['y']) * np.linalg.norm(B['y']))),
                             y_max_abs_diff=None if A['y'] is None else float(np.abs(A['y'] - B['y']).max())))
    summ = dict(a=da, b=db, n=len(rows), merge=model.merge,
                atoms_equal_all=bool(all(r['atoms_equal'] for r in rows)),
                y_cos_min=min((r['y_cos'] for r in rows if r['y_cos'] is not None), default=None),
                fp_cos_min=min(r['fp_cos'] for r in rows),
                bonds=[r['n_bonds'] for r in rows[:5]], E_nonzero=[r['E_nonzero'] for r in rows[:5]])
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(dict(summ, per_spec=rows), open(a.out, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == '__main__':
    main()
