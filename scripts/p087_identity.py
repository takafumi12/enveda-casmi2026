"""PROP-087 段 0 (0c): 同一性の対照 — repo の前処理と自前の組み立てで、同じ分子の入力と encoder の出力が一致するかを測る。

repo の経路 (MSG preprocessed の labels/spec_files/subformulae) と自前の経路 (p087_build.py で作ったディレクトリ) の
両方について、repo 自身の featurizer (PairedFeaturizer: PeakFormula + GraphFeaturizer) で batch を作り (batch 1)、
  ① subformula の注釈の一致: 部分式の集合・mz の多重集合・強度の最大差
  ② encoder の出力の cosine: 4096 次元の FP の予測 (拡散の条件に使う量、merge='downproject_4096' の入力) と h0
  ③ 重原子の組成の一致 (X の列ごとの数)
を分子ごとに出す。生成 (拡散) は回さないので GPU は数分。
usage: CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_duallgd/bin/python scripts/p087_identity.py \\
         --own data/processed/p087/run/P0_a --limit 200 --out experiments/evidence/p087-s0/identity.json
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.realpath(os.path.join(ROOT, 'data'))
EXT = os.path.join(DATA, 'external/duallgd')
REPO = os.path.join(EXT, 'DualLGD')
MSG = os.path.join(EXT, 'msg_data/msg')
CKPT = os.path.join(EXT, 'ckpt/checkpoints/duallgd_msg.ckpt')
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'src'))


def load_cfg(data_dir, name):
    from hydra import initialize_config_dir, compose
    with initialize_config_dir(config_dir=os.path.join(REPO, 'configs'), version_base='1.3'):
        cfg = compose(config_name='config', overrides=[
            'dataset=msg', f'general.name={name}', 'general.wandb=disabled', 'general.gpus=1',
            'model.encoder_hidden_dim=512', 'model.encoder_magma_modulo=2048', '+dataset.magma_modulo=2048',
            'train.eval_batch_size=1', 'train.batch_size=1', 'train.num_workers=0', 'train.progress_bar=false',
            f'dataset.datadir={data_dir}', f'dataset.labels_file={data_dir}/labels.tsv',
            f'dataset.spec_folder={data_dir}/spec_files',
            f'dataset.subform_folder={data_dir}/subformulae/default_subformulae',
            f'dataset.split_file={data_dir}/split.tsv'])
    import src.utils as U
    U._resolve_dataset_paths(cfg)
    return cfg


def batches(data_dir, name, ids):
    """その data_dir の test split を repo の featurizer で読み、spec 名 → batch の dict にする (batch 1)。"""
    from src.datasets import spec2mol_dataset
    cfg = load_cfg(data_dir, name)
    dm = spec2mol_dataset.Spec2MolDataModule(cfg)
    out = {}
    for b in dm.test_dataloader():
        nm = b.get('names') or []
        assert len(nm) == 1, f'batch 1 でない: {len(nm)}'
        out[nm[0]] = b
    return out, cfg, dm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--own', required=True, help='p087_build.py で作ったディレクトリ (その下の data/msg を使う)')
    ap.add_argument('--repo-dir', default='', help='repo の前処理のディレクトリ (既定: p087_run_repo.py が作った run の data/msg)')
    ap.add_argument('--repo-run', default='', help='p087_run_repo.py の run 名 (repo-dir の代わり)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ckpt', default=CKPT)
    a = ap.parse_args()
    import torch
    # U5: pickle の global は p087-s0/unpack.json で確認済み (torch・omegaconf・collections・src のみ、os/eval/subprocess 無し)
    _orig = torch.load
    def _load(*ar, **kw):
        kw['weights_only'] = False
        ck = _orig(*ar, **kw)
        if isinstance(ck, dict) and 'pytorch-lightning_version' not in ck:
            import pytorch_lightning as pl
            ck['pytorch-lightning_version'] = pl.__version__
        return ck
    torch.load = _load
    own_dir = os.path.join(os.path.realpath(a.own), 'data/msg')
    repo_dir = a.repo_dir or os.path.join(DATA, 'processed/p087/run', a.repo_run, 'data/msg')
    repo_dir = os.path.realpath(repo_dir)
    import pandas as pd
    own_lb = pd.read_parquet(os.path.join(own_dir, 'labels_meta.parquet'))
    ids = list(dict.fromkeys(own_lb.molecule_id))
    if a.limit:
        ids = ids[:a.limit]

    # ① subformula の注釈
    sub = []
    for mid in ids:
        pa = os.path.join(own_dir, 'subformulae/default_subformulae', f'{mid}.json')
        pb = os.path.join(repo_dir, 'subformulae/default_subformulae', f'{mid}.json')
        if not (os.path.exists(pa) and os.path.exists(pb)):
            sub.append(dict(molecule_id=mid, ok=False, reason='json が無い')); continue
        A, B = json.load(open(pa))['output_tbl'], json.load(open(pb))['output_tbl']
        fa, fb = A['formula'], B['formula']
        ia = {f: i for f, i in zip(fa, A['ms2_inten'])}
        ib = {f: i for f, i in zip(fb, B['ms2_inten'])}
        inter = set(ia) & set(ib)
        sub.append(dict(molecule_id=mid, n_own=len(fa), n_repo=len(fb), jaccard=len(inter) / max(1, len(set(ia) | set(ib))),
                        inten_max_abs_diff=max((abs(ia[f] - ib[f]) for f in inter), default=None),
                        mz_set_equal=sorted(round(x, 4) for x in A['mz']) == sorted(round(x, 4) for x in B['mz']), ok=True))

    # ②③ encoder の出力
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert dev == 'cuda', 'GPU が見えない'
    from src.diffusion_model_spec2mol import Spec2MolDenoisingDiffusion
    from src.diffusion.extra_features import ExtraFeatures
    from src.diffusion.extra_features_molecular import ExtraMolecularFeatures
    from src.metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete
    from src.analysis.visualization import MolecularVisualization
    from src.datasets import spec2mol_dataset
    bo, cfg_o, dm_o = batches(own_dir, 'idown', ids)
    br, cfg_r, dm_r = batches(repo_dir, 'idrepo', ids)
    infos = spec2mol_dataset.Spec2MolDatasetInfos(dm_r, cfg_r)
    dom = ExtraMolecularFeatures(dataset_infos=infos)
    ext = ExtraFeatures(cfg_r.model.extra_features, dataset_info=infos)
    infos.compute_input_output_dims(datamodule=dm_r, extra_features=ext, domain_features=dom)
    vis = MolecularVisualization(cfg_r.dataset.remove_h, dataset_infos=infos)
    model = Spec2MolDenoisingDiffusion.load_from_checkpoint(
        a.ckpt, cfg=cfg_r, dataset_infos=infos, train_metrics=TrainMolecularMetricsDiscrete(infos),
        visualization_tools=vis, extra_features=ext, domain_features=dom, map_location='cpu')
    model = model.to(dev).eval()
    rows = []
    with torch.no_grad():
        for mid in ids:
            if mid not in bo or mid not in br:
                rows.append(dict(molecule_id=mid, ok=False, reason='batch が無い')); continue
            o = model.encoder(_to(bo[mid], dev)); r = model.encoder(_to(br[mid], dev))
            fo, fr = o[0].flatten().float(), r[0].flatten().float()
            ho, hr = o[1]['h0'].flatten().float(), r[1]['h0'].flatten().float()
            xo = bo[mid]['graph'].x.sum(0).cpu().numpy(); xr = br[mid]['graph'].x.sum(0).cpu().numpy()
            rows.append(dict(molecule_id=mid, ok=True,
                             cos_fp=float(torch.nn.functional.cosine_similarity(fo, fr, dim=0)),
                             cos_h0=float(torch.nn.functional.cosine_similarity(ho, hr, dim=0)),
                             fp_max_abs_diff=float((fo - fr).abs().max()),
                             atoms_equal=bool(np.array_equal(xo, xr))))
    cos = [r['cos_fp'] for r in rows if r.get('ok')]
    jac = [s['jaccard'] for s in sub if s.get('ok')]
    out = dict(own=own_dir, repo=repo_dir, n=len(ids),
               subformula=dict(n_ok=len(jac), jaccard_min=min(jac, default=None), jaccard_mean=float(np.mean(jac)) if jac else None,
                               n_jaccard_ge_0_99=int(sum(j >= 0.99 for j in jac)),
                               mz_set_equal_frac=float(np.mean([s['mz_set_equal'] for s in sub if s.get('ok')])) if jac else None,
                               inten_max_abs_diff=max((s['inten_max_abs_diff'] or 0) for s in sub if s.get('ok')) if jac else None),
               encoder=dict(n_ok=len(cos), cos_fp_min=min(cos, default=None), cos_fp_mean=float(np.mean(cos)) if cos else None,
                            n_cos_ge_0_999=int(sum(c >= 0.999 for c in cos)),
                            cos_h0_min=min((r['cos_h0'] for r in rows if r.get('ok')), default=None),
                            atoms_equal_all=bool(all(r.get('atoms_equal') for r in rows if r.get('ok')))),
               per_molecule=rows[:10], subformula_sample=sub[:10])
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(dict(out, per_molecule_all=rows, subformula_all=sub), open(a.out, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k not in ('per_molecule', 'subformula_sample')}, ensure_ascii=False))


def _to(batch, dev):
    import torch
    def mv(x):
        return x.to(dev) if hasattr(x, 'to') else x
    out = {}
    for k, v in batch.items():
        if isinstance(v, dict):
            out[k] = {k2: mv(v2) for k2, v2 in v.items()}
        else:
            out[k] = mv(v)
    return out


if __name__ == '__main__':
    main()
