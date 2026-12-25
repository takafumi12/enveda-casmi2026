"""PROP-140 段 0 (G0-2・G0-3・s の実測): Q の **single の網だけ**の分子ごとの z (merged と対にしない、§2 G0-2「single の z だけ」)。

z = 分子の先頭 16 spectrum (p096_qlogits・p134 qz_up1 と同じ切り) の single の logits の平均 (前処理で空の spectrum は除く。
全部空の分子は 0 で数える)。入力の作りは pubfp.pair_logits の single 側と同じ (prep_peaks・ADDUCT_IX・instr_family・ce_value・mode)。
擬似の専用の印を足した Q_ps の ckpt (装置の埋め込みが 6 行) も読む (実測の問いは 0〜4 しか使わない)。
出力: data/processed/p140/qz/<set>_<name>.npz (molecule_id・z)
assert: 分子の 99% 超で z が全ゼロでない・有限 / molecule_id が問いの分子と一致 / ckpt の nbits = 10,226
usage: [CUDA_VISIBLE_DEVICES=N CASMI_MEM_GB=0] scripts/run_limited.sh --cores 8 .venv_gpu/bin/python scripts/p140/qz_single.py \
         --sets ev1 --ckpt base_s7=data/processed/p134/q_up1/fp_single_all_q_up1_s7_s40000.pt,...
"""
import argparse, hashlib, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi.channels import pubfp  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
OUT = os.path.join(PR, 'p140', 'qz')
NB = 10226
SETS = {'ev1': 'p134/panels/ev1/test.parquet', 'h': 'p096/panels/h/test.parquet'}


def load_single(path, device):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert ck['nbits'] == NB, ck['nbits']
    net = pubfp.build_net(ck['nbits'], ck['d'], ck['layers'])
    n_ins = ck['model']['ins.weight'].shape[0]
    if n_ins != 5:
        net.ins = torch.nn.Embedding(n_ins, ck['d'])
    net.load_state_dict(ck['model'], strict=True)
    return net.to(device).eval(), dict(step=int(ck['step']), n_ins=int(n_ins))


def z_single(te, net, device):
    mids, P, A, I, C, Pm, M, own = [], [], [], [], [], [], [], []
    for gi, (mid, sub) in enumerate(te.groupby('molecule_id', sort=False)):
        mids.append(str(mid))
        for r in sub.iloc[:16].itertuples(index=False):
            a, b = pubfp.prep_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
            if len(a):
                P.append((a, b)); Pm.append(float(r.precursor_mz)); A.append(pubfp.ADDUCT_IX.get(r.adduct, pubfp.ADDUCT_IX['<unk>']))
                I.append(pubfp.instr_family(r.instrument_type)); C.append(pubfp.ce_value(r.collision_energy_ev))
                M.append(1.0 if r.ionization_mode == 'positive' else -1.0); own.append(gi)
    L = pubfp._forward(net, P, Pm, A, I, C, M, device)
    own = np.asarray(own)
    Z = np.zeros((len(mids), NB), np.float32)
    cnt = np.bincount(own, minlength=len(mids)).astype(np.float32)
    np.add.at(Z, own, L)
    Z /= np.maximum(cnt, 1)[:, None]
    return np.asarray(mids), Z, int((cnt == 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', default='ev1'); ap.add_argument('--ckpt', required=True, help='name=path,...')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cpu':
        torch.set_num_threads(int(os.environ.get('CASMI_MAX_WORKERS', 8)))
    os.makedirs(a.out, exist_ok=True)
    rep = {}
    for nm_p in a.ckpt.split(','):
        nm, p = nm_p.split('=')
        net, info = load_single(os.path.join(ROOT, p) if not os.path.isabs(p) else p, dev)
        h = hashlib.sha256(open(os.path.join(ROOT, p) if not os.path.isabs(p) else p, 'rb').read()).hexdigest()[:16]
        for s in a.sets.split(','):
            t0 = time.time()
            te = pd.read_parquet(os.path.join(PR, SETS[s]))
            m, Z, n0 = z_single(te, net, dev)
            nz = np.abs(Z).sum(1) > 0
            assert nz.mean() > 0.99 and np.isfinite(Z).all(), (s, nm, nz.mean())
            assert len(m) == te.molecule_id.nunique()
            np.savez(os.path.join(a.out, f'{s}_{nm}.npz'), molecule_id=m, z=Z)
            rep[f'{s}_{nm}'] = dict(ckpt=p, sha16=h, **info, n=len(m), zero=n0, secs=round(time.time() - t0, 1), device=dev)
            print(json.dumps(rep[f'{s}_{nm}']), flush=True)
    json.dump(rep, open(os.path.join(a.out, f'qz_{"_".join(x.split("=")[0] for x in a.ckpt.split(","))}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
