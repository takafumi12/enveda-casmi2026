"""PROP-036 B: FRIGID-base (DLM) を自前で学習し直すときの速さを RTX 3090 1 枚で実測する (学習はしない、step の時間だけ)。

公開 ckpt の config (hidden 896・12 層・14 head、249.5M) と小さい版 (--small: hidden 512・8 層・8 head) を乱数初期化で作り、
FRIGID の Collator (SAFE tokenize + ECFP4 4096 + 式) を通した COCONUT の構造で Lightning の学習 step を回す。
最初の --warm step を捨て、残りの step の 1 秒あたり構造数を出す。Collator (CPU) と GPU を分けて測る。
usage: CUDA_VISIBLE_DEVICES=3 CASMI_MEM_GB=0 HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_CACHE=$PWD/data/external/frigid/hf_cache \
         scripts/run_limited.sh --cores 8 .venv_frigid/bin/python scripts/p036_train_bench.py --out experiments/evidence/p036-trainbench/ [--small]
"""
import argparse, copy, json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FR = os.path.join(ROOT, 'data/external/frigid')
sys.path.insert(0, os.path.join(FR, 'FRIGID/src'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--small', action='store_true')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--warm', type=int, default=10)
    a = ap.parse_args()
    import torch, safe
    from omegaconf import OmegaConf, open_dict
    from dlm.model import DLM
    from dlm.utils.utils_data import Collator
    assert torch.cuda.is_available()
    ck = torch.load(os.path.join(FR, 'ckpt/DLM.ckpt'), map_location='cpu', weights_only=False)
    cfg = copy.deepcopy(ck['hyper_parameters']['config'])
    del ck
    with open_dict(cfg):
        cfg.data.hf_cache_dir = None
        cfg.data.exclude_inchikeys_file = None
        cfg.trainer.devices = 1
        cfg.loader.batch_size = a.batch
        if a.small:
            cfg.model.hidden_size, cfg.model.num_hidden_layers, cfg.model.num_attention_heads = 512, 8, 8
            cfg.model.intermediate_size = 2048
    c = pd.read_parquet(os.path.join(ROOT, 'data/processed/candidate_db/coconut_2026-10.parquet'), columns=['smiles'])
    smi = c.smiles.sample(int(a.batch * a.steps * 1.3), random_state=0).tolist()   # SAFE 化は ~8% 失敗する
    safes = []
    for s in smi:
        try:
            safes.append(safe.encode(s, ignore_stereo=True))
        except Exception:
            pass
    assert len(safes) >= a.batch * a.steps, len(safes)
    col = Collator(cfg)
    t = time.time()
    batches = [col([{'input': x} for x in safes[i * a.batch:(i + 1) * a.batch]]) for i in range(a.steps)]
    t_col = (time.time() - t) / (a.steps * a.batch)
    model = DLM(cfg).cuda()
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    # Trainer なしで training_step を回すための最小の差し替え (log は捨て、lr の読み出し先だけ用意。計算には触れない)
    from types import SimpleNamespace
    model.log = lambda *x, **k: None
    model._trainer = SimpleNamespace(optimizers=[opt])
    model.train()
    times = []
    for i, b in enumerate(batches):
        b = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in b.items()}
        torch.cuda.synchronize(); t = time.time()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model.training_step(b, i)
        loss = loss['loss'] if isinstance(loss, dict) else loss
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); times.append(time.time() - t)
    st = float(np.mean(times[a.warm:]))
    tok = float(np.mean([int(b['attention_mask'].sum()) / a.batch for b in batches]))
    res = dict(config='small' if a.small else 'release', params_M=n_par, batch=a.batch, sec_per_step=st,
               structures_per_s_gpu=a.batch / st, collator_s_per_structure_1core=t_col, mean_tokens=tok,
               loss_last=float(loss.detach()), gpu=torch.cuda.get_device_name(0), max_mem_GB=torch.cuda.max_memory_allocated() / 1e9)
    samples_release = 520000 * 1920
    res['days_release_schedule_1gpu'] = samples_release / res['structures_per_s_gpu'] / 86400
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"bench_{res['config']}.json"), 'w'), indent=1)
    print(json.dumps(res))


if __name__ == '__main__':
    main()
