"""PROP-087 段 0 の「repo 自身の評価経路」: DualLGD の spec2mol_main.py を test_only で回し、生成物を gen.jsonl にする。

repo のコードと前処理 (MSG の labels.tsv・spec_files・subformulae・分布の統計ファイル) をそのまま使い、test の split を
指定した分子だけにする。batch は 1 (padding 無し。batch > 1 の padding mask の不具合 arXiv 2606.19624 §6.1.1 を避ける)。
作るもの (実行用のディレクトリは信頼しないデータの外、data/processed/p087/run/<name>):
  data/msg/{labels.tsv, split.tsv, spec_files/, subformulae/default_subformulae/, n_counts.txt, atom_types.txt, edge_types.txt, valencies.txt}
    labels・split は指定の分子だけ (+ train/val を少数。分布の統計は本物のファイルを copy するので生成には影響しない)
    spec_files・subformulae は本物への symlink
出力: <run>/gen.jsonl (分子ごと 1 行、per_form は 1 つ = repo が渡す真の重原子の組成)・meta.json・stdout の log
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 \\
         .venv_duallgd/bin/python scripts/p087_run_repo.py --ids data/processed/p087/sets/P0_order.parquet --limit 3 --name p0smoke
"""
import argparse, json, os, shutil, subprocess, sys, time
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.realpath(os.path.join(ROOT, 'data'))
EXT = os.path.join(DATA, 'external/duallgd')
REPO = os.path.join(EXT, 'DualLGD')
MSG = os.path.join(EXT, 'msg_data/msg')
CKPT = os.path.join(EXT, 'ckpt/checkpoints/duallgd_msg.ckpt')
STATS = ('n_counts.txt', 'atom_types.txt', 'edge_types.txt', 'valencies.txt')


def build_data_dir(dest, ids, n_aux=4):
    lb = pd.read_csv(os.path.join(MSG, 'labels.tsv'), sep='\t', dtype=str)
    sp = pd.read_csv(os.path.join(MSG, 'split.tsv'), sep='\t', dtype=str)
    sp = sp[sp.name != 'name']
    fold = dict(zip(sp.name, sp.split))
    ids = [i for i in ids]
    miss = [i for i in ids if fold.get(i) != 'test']
    assert not miss, f'repo の test split に無い分子: {miss[:5]}'
    aux_tr = [n for n in sp.name[sp.split == 'train'].head(n_aux)]
    aux_va = [n for n in sp.name[sp.split == 'val'].head(n_aux)]
    keep = list(dict.fromkeys(ids + aux_tr + aux_va))
    os.makedirs(os.path.join(dest, 'spec_files'), exist_ok=True)
    os.makedirs(os.path.join(dest, 'subformulae/default_subformulae'), exist_ok=True)
    lb[lb.spec.isin(keep)].to_csv(os.path.join(dest, 'labels.tsv'), sep='\t', index=False)
    pd.DataFrame(dict(name=keep, split=['test'] * len(ids) + ['train'] * len(aux_tr) + ['val'] * len(aux_va))
                 ).to_csv(os.path.join(dest, 'split.tsv'), sep='\t', index=False)
    for s in keep:
        for sub, suf in (('spec_files', '.ms'), ('subformulae/default_subformulae', '.json')):
            src, dst = os.path.join(MSG, sub, s + suf), os.path.join(dest, sub, s + suf)
            assert os.path.exists(src), f'repo の前処理に無い: {src}'
            if not os.path.islink(dst):
                os.symlink(src, dst)
    for f in STATS:
        shutil.copy2(os.path.join(MSG, f), os.path.join(dest, f))
    return keep, len(ids)


def collect_own(run, name, data_dir):
    """自前のディレクトリ (p087_build.py) の結果を、分子ごと (式 (b) は 3 件を form_idx の順) にまとめる。"""
    import pickle
    import pandas as pd
    from rdkit import Chem
    lb = pd.read_parquet(os.path.join(data_dir, 'labels_meta.parquet')).set_index('spec')
    order = [l.split('\t')[0] for l in open(os.path.join(run, f'splits/{name}_test_split.txt'))]
    pdir = os.path.join(run, 'preds')
    files = sorted((int(f.split('_pred_')[1].split('.pkl')[0]), f) for f in os.listdir(pdir) if '_pred_' in f)
    mols = []
    for _, f in files:
        with open(os.path.join(pdir, f), 'rb') as fh:
            mols.extend(pickle.load(fh))
    assert len(mols) == len(order), f'生成物の数 {len(mols)} != test の件数 {len(order)}'
    per = {}
    for spec, ms in zip(order, mols):
        assert spec in lb.index, f'labels に無い spec: {spec}'
        r = lb.loc[spec]
        smis = []
        for m in ms:
            if m is None:
                continue
            try:
                s2 = Chem.MolToSmiles(m)
            except Exception:
                s2 = None
            if s2:
                smis.append(s2)
        per.setdefault(r.molecule_id, []).append((int(r.form_idx), r.formula, smis, len(ms)))
    out = []
    for mid, lst in per.items():
        lst.sort()
        out.append(dict(molecule_id=mid, path='own', n_raw=sum(x[3] for x in lst),
                        per_form=[dict(formula=f, smiles=sm) for _, f, sm, _ in lst]))
    return out


def collect_preds(run, ids, name):
    """preds/<name>_rank_0_pred_<batch>.pkl を batch 番号の順に読み、test の順 (= split の順を seed 42 で shuffle した順) に戻す。"""
    import pickle
    from rdkit import Chem
    order = [l.split('\t')[0] for l in open(os.path.join(run, f'splits/{name}_test_split.txt'))]
    # repo の経路も、原子の語彙の外 (Br・I・Si 等) の分子を自分で落とす (GraphFeaturizer の TYPES)。
    # 落ちた分子は prereg のとおり「外れ」として採点の分母に残す (p087_score の n_missing)。自前の経路と同じ 10 分子。
    extra = sorted(set(order) - set(ids))
    assert not extra, f'test split に指定外の分子がある: {extra[:5]}'
    dropped = sorted(set(ids) - set(order))
    if dropped:
        print(f'[collect] 語彙外などで落ちた分子 {len(dropped)} 件 (外れとして分母に残す): {dropped[:5]}')
    pdir = os.path.join(run, 'preds')
    files = sorted((int(f.split('_pred_')[1].split('.pkl')[0]), f) for f in os.listdir(pdir) if '_pred_' in f)
    mols = []
    for _, f in files:
        with open(os.path.join(pdir, f), 'rb') as fh:
            mols.extend(pickle.load(fh))
    assert len(mols) == len(order), f'生成物の数 {len(mols)} != test の分子 {len(order)}'
    out = []
    for mid, per in zip(order, mols):
        smis = []
        for m in per:
            if m is None:
                continue
            try:
                s = Chem.MolToSmiles(m)
            except Exception:
                s = None
            if s:
                smis.append(s)
        out.append(dict(molecule_id=mid, formula_mode='a', path='repo', n_raw=len(per),
                        per_form=[dict(formula=None, smiles=smis)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--own', default='', help='p087_build.py で作ったディレクトリ (指定すると ids からは作らない)')
    ap.add_argument('--ids', default='', help='molecule_id 列を持つ parquet (P0_order など)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--name', required=True)
    ap.add_argument('--samples', type=int, default=100)
    ap.add_argument('--ckpt', default=CKPT)
    ap.add_argument('--run-root', default=os.path.join(DATA, 'processed/p087/run'))
    ap.add_argument('--method', default='exact_long_range', choices=['exact_long_range', 'ancestral'],
                    help='少 step のときの逆拡散の渡り方 (ELRT か ancestral)')
    ap.add_argument('--steps', type=int, default=0, help='0 = repo の既定 (500 step ancestral)、>0 = ELRT の num_steps')
    ap.add_argument('--parallel', type=int, default=8, help='1 分子あたり同時に生成する本数 (eval_sampling_parallel_samples)')
    ap.add_argument('--skip-run', action='store_true', help='既にある preds から gen.jsonl を作り直すだけ')
    a = ap.parse_args()
    if a.own:
        run = os.path.realpath(a.own)
        data_dir = os.path.join(run, 'data/msg')
        assert os.path.exists(os.path.join(data_dir, 'labels_meta.parquet')), '自前のディレクトリに labels_meta.parquet が無い'
        n_test = sum(1 for _ in open(os.path.join(data_dir, 'split.tsv'))) - 1
        n_test = int((pd.read_csv(os.path.join(data_dir, 'split.tsv'), sep='\t').split == 'test').sum())
        ids = []
    else:
        assert a.ids, '--ids か --own が要る'
        ids = pd.read_parquet(a.ids).molecule_id.tolist()
        if a.limit:
            ids = ids[:a.limit]
        run = os.path.join(a.run_root, a.name)
        os.makedirs(run, exist_ok=True)
        keep, n_test = build_data_dir(os.path.join(run, 'data/msg'), ids)
    env = dict(os.environ, PYTHONPATH=REPO + ':' + os.path.join(REPO, 'src'), WANDB_MODE='disabled', WANDB_DISABLED='true',
               HYDRA_FULL_ERROR='1', TOKENIZERS_PARALLELISM='false')
    cmd = [sys.executable, os.path.join(REPO, 'src/spec2mol_main.py'), 'dataset=msg',
           f'general.name={a.name}', f'general.test_only={a.ckpt}', 'general.wandb=disabled', 'general.gpus=1',
           f'general.test_samples_to_generate={a.samples}', 'general.evaluate_all_checkpoints=False',
           f'general.eval_sampling_parallel_samples={a.parallel}',
           *([f'general.inference_sampling_method={a.method}', 'general.inference_sampling_schedule=num_steps',
              f'general.inference_sampling_num_steps={a.steps}'] if a.steps else []),
           'model.encoder_hidden_dim=512', 'model.encoder_magma_modulo=2048', '+dataset.magma_modulo=2048',
           'train.eval_batch_size=1', 'train.batch_size=1', 'train.num_workers=2', 'train.progress_bar=false',
           f'dataset.datadir={os.path.join(run, "data/msg")}',
           f'dataset.labels_file={os.path.join(run, "data/msg/labels.tsv")}',
           f'dataset.spec_folder={os.path.join(run, "data/msg/spec_files")}',
           f'dataset.subform_folder={os.path.join(run, "data/msg/subformulae/default_subformulae")}',
           f'dataset.split_file={os.path.join(run, "data/msg/split.tsv")}',
           f'hydra.run.dir={run}', 'hydra.output_subdir=hydra']
    meta = dict(name=a.name, own=a.own, n_test=n_test, samples=a.samples, steps=a.steps or 500, method=(a.method if a.steps else 'ancestral-full'), parallel=a.parallel, ckpt=a.ckpt, cmd=cmd, ids_head=ids[:3])
    if not a.skip_run:
        t0 = time.time()
        with open(os.path.join(run, 'repo_run.log'), 'w') as log:
            r = subprocess.run(cmd, cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT)
        meta['returncode'] = r.returncode
        meta['wall_s'] = round(time.time() - t0, 1)
        meta['s_per_mol'] = round(meta['wall_s'] / max(1, n_test), 1)
        assert r.returncode == 0, f'repo の実行が失敗 (log: {run}/repo_run.log)'
    recs = collect_own(run, a.name, os.path.join(run, 'data/msg')) if a.own else collect_preds(run, ids, a.name)
    with open(os.path.join(run, 'gen.jsonl'), 'w') as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    meta['n_gen'] = len(recs)
    if not a.own:
        meta['n_dropped'] = len(ids) - len(recs)
    meta['n_smiles_median'] = float(pd.Series([sum(len(pf['smiles']) for pf in r['per_form']) for r in recs]).median())
    json.dump(meta, open(os.path.join(run, 'meta.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in meta.items() if k != 'cmd'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
