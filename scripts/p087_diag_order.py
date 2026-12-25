"""PROP-087 段 0 の切り分け: 原子の並び順 (node の順) が生成を変えるか — 同じ分子・同じ条件 y・同じ seed で、X の行の並びだけを替える。

背景: labels に正解の構造を入れると当たり (2/23)・妥当、原子だけ (0/23)・崩れ、別の構造 (木) だと 0/23・半分。
入力の計器では原子の種類と数・y・encoder の FP は一致し、違うのは結合と並び順。sample_batch は E を雑音から始めるので
結合は使われないはず。GraphFeaturizer は canonical SMILES の順に原子を並べる → 正解の構造の canonical 順は結合の情報を持つ。
並び順が生成に効くなら、正解の構造を labels に入れる repo の評価経路は「並び順を通じて正解の結合を漏らしている」ことになる。
腕 (1 プロセス・同じ重み・同じ seed):
  orig    : 正解の構造の canonical 順 (repo の評価経路と同じ)
  perm    : 同じ原子を乱数で並べ替え (seed 固定)
  grouped : 元素ごとにまとめた順 (原子だけのダミーと同じ)
usage: CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_duallgd/bin/python scripts/p087_diag_order.py \\
         --dir data/processed/p087/run/Q20_true --out experiments/evidence/p087-s0/diag_order.json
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


def cfg_with_sampling(data_dir, name, steps):
    from hydra import initialize_config_dir, compose
    import src.utils as U
    ov = ['dataset=msg', f'general.name={name}', 'general.wandb=disabled', 'general.gpus=1',
          'model.encoder_hidden_dim=512', 'model.encoder_magma_modulo=2048', '+dataset.magma_modulo=2048',
          'train.eval_batch_size=1', 'train.batch_size=1', 'train.num_workers=0', 'train.progress_bar=false',
          f'dataset.datadir={data_dir}', f'dataset.labels_file={data_dir}/labels.tsv',
          f'dataset.spec_folder={data_dir}/spec_files',
          f'dataset.subform_folder={data_dir}/subformulae/default_subformulae',
          f'dataset.split_file={data_dir}/split.tsv', 'general.eval_sampling_parallel_samples=50']
    if steps:
        ov += ['general.inference_sampling_method=exact_long_range', 'general.inference_sampling_schedule=num_steps',
               f'general.inference_sampling_num_steps={steps}']
    with initialize_config_dir(config_dir=os.path.join(REPO, 'configs'), version_base='1.3'):
        cfg = compose(config_name='config', overrides=ov)
    U._resolve_dataset_paths(cfg)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=25)
    ap.add_argument('--samples', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ckpt', default=CKPT)
    a = ap.parse_args()
    import torch
    _orig = torch.load
    def _load(*ar, **kw):
        kw['weights_only'] = False      # U5: global は unpack.json で確認済み
        ck = _orig(*ar, **kw)
        if isinstance(ck, dict) and 'pytorch-lightning_version' not in ck:
            import pytorch_lightning as pl
            ck['pytorch-lightning_version'] = pl.__version__
        return ck
    torch.load = _load
    import pandas as pd
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    from src.diffusion_model_spec2mol import Spec2MolDenoisingDiffusion
    from src.diffusion.extra_features import ExtraFeatures
    from src.diffusion.extra_features_molecular import ExtraMolecularFeatures
    from src.metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete
    from src.analysis.visualization import MolecularVisualization
    from src.datasets import spec2mol_dataset
    import src.utils as U
    d = os.path.join(os.path.realpath(a.dir), 'data/msg')
    cfg = cfg_with_sampling(d, 'diagorder', a.steps)
    dm = spec2mol_dataset.Spec2MolDataModule(cfg)
    infos = spec2mol_dataset.Spec2MolDatasetInfos(dm, cfg)
    dom = ExtraMolecularFeatures(dataset_infos=infos)
    ext = ExtraFeatures(cfg.model.extra_features, dataset_info=infos)
    infos.compute_input_output_dims(datamodule=dm, extra_features=ext, domain_features=dom)
    model = Spec2MolDenoisingDiffusion.load_from_checkpoint(
        a.ckpt, cfg=cfg, dataset_infos=infos, train_metrics=TrainMolecularMetricsDiscrete(infos),
        visualization_tools=MolecularVisualization(cfg.dataset.remove_h, dataset_infos=infos),
        extra_features=ext, domain_features=dom, map_location='cpu')
    dev = 'cuda'
    model = model.to(dev).eval()
    print('[diag] plan:', model.inference_sampling_plan.describe()[:120], flush=True)
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    lb = pd.read_parquet(os.path.join(d, 'labels_meta.parquet')).set_index('spec')

    def mkey(smi):
        # 採点は .venv の casmi.metric で行う。ここは比較の目安として rdkit の canonical (stereo なし) を使う
        m = Chem.MolFromSmiles(smi) if smi else None
        return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None

    rows = []
    rng = np.random.default_rng(a.seed)
    from src.mist.data.datasets import get_paired_loader_graph
    with torch.no_grad():
        for b in dm.test_dataloader():
            nm = b['names'][0]
            truth = mkey(lb.loc[nm].truth_smiles)
            b = {k: ({k2: (v2.to(dev) if hasattr(v2, 'to') else v2) for k2, v2 in v.items()} if isinstance(v, dict)
                     else (v.to(dev) if hasattr(v, 'to') else v)) for k, v in b.items()}
            out, aux = model.encoder(b)
            g = b['graph']
            g.y = model.merge_function(out)
            n = g.x.shape[0]
            types = g.x.argmax(1).cpu().numpy()
            perms = dict(orig=np.arange(n), perm=rng.permutation(n), grouped=np.argsort(types, kind='stable'))
            rec = dict(spec=nm, n_atoms=int(n))
            for arm, p in perms.items():
                g2 = g.clone()
                g2.x = g.x[torch.as_tensor(p, device=dev)]
                g2.edge_index = torch.zeros((2, 0), dtype=torch.long, device=dev)
                g2.edge_attr = torch.zeros((0, g.edge_attr.shape[1]), device=dev)
                dense, mask = U.to_dense(g2.x, g2.edge_index, g2.edge_attr, g2.batch)
                dense = dense.mask(mask)
                torch.manual_seed(a.seed); np.random.seed(a.seed)
                mols = model._sample_in_parallel_chunks(g2, total_samples=a.samples, dense_data=dense, node_mask=mask)[0]
                keys = [mkey(Chem.MolToSmiles(m)) if m is not None else None for m in mols]
                keys = [k for k in keys if k]
                from collections import Counter
                c = Counter(keys)
                top = [k for k, _ in c.most_common()]
                rec[arm] = dict(n_valid=len(keys), n_unique=len(c), hit1=bool(top and top[0] == truth),
                                hit10=bool(truth in top[:10]))
            rows.append(rec)
            print(nm, {arm: (rec[arm]['n_valid'], rec[arm]['hit1']) for arm in perms}, flush=True)
    summ = {arm: dict(hit1=int(sum(r[arm]['hit1'] for r in rows)), hit10=int(sum(r[arm]['hit10'] for r in rows)),
                      n_valid_median=float(np.median([r[arm]['n_valid'] for r in rows])))
            for arm in ('orig', 'perm', 'grouped')}
    out = dict(dir=d, steps=a.steps, samples=a.samples, n=len(rows), arms=summ,
               note='入力の結合は 3 腕とも外している (E は空)。違いは X の行の並び順だけ')
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(dict(out, per_spec=rows), open(a.out, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
