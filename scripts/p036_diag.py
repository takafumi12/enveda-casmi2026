"""PROP-036 診断: 生成が当たらないのが「配線の切れ」か「本当に当たらない」かを切り分ける (memory null-result-indistinguishable-from-wiring-bug)。

分子ごとに 3 条件で DLM を回す (式はすべて正解の式):
  oracle : 正解構造の ECFP4 4096 (FRIGID の学習時と同じ GetMorganFingerprintAsBitVect) → DLM。DLM 単体の上限 (FP2Mol)。ここで当たらなければ DLM・tokenizer の配線を疑う
  mist   : MIST の予測 FP (b431 と同じ前処理) → DLM
  (記録) : 予測 FP と正解 FP の Tanimoto、on-bit 数
usage: CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_CACHE=$PWD/data/external/frigid/hf_cache \
         scripts/run_limited.sh --cores 4 .venv_frigid/bin/python scripts/p036_diag.py --set <set.parquet> --n 30 --out <json>
"""
import argparse, json, os, random, re, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p036_denovo import FR, ION, set_len, subform_json  # noqa: E402  (sys.path に FRIGID/src も入る)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--out', required=True)
    ap.add_argument('--randomness', type=float, default=0.5)
    ap.add_argument('--attempts', type=int, default=16)
    ap.add_argument('--len', choices=['b431', 'fit'], default='b431')
    ap.add_argument('--inten', choices=['b431', 'real'], default='b431')
    a = ap.parse_args()
    import torch
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog('rdApp.*')
    from dlm.sampler import Sampler
    from mist.models import SpectraEncoderGrowing
    from mist.data.featurizers import PeakFormula
    from mist.data import data as mdata
    from dlm.utils.benchmark_utils import binarize_fingerprint, generate_with_formula_filter
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    dev = 'cuda'
    df = pd.read_parquet(a.set).head(a.n)
    df = df[df.truth_formula.notna()]
    wd = os.path.join(os.path.dirname(a.out), 'diag_io_' + os.path.basename(a.out).replace('.json', '')); sd, fd = os.path.join(wd, 'spec'), os.path.join(wd, 'subform')
    os.makedirs(sd, exist_ok=True); os.makedirs(fd, exist_ok=True)
    for i, r in enumerate(df.itertuples()):
        f = r.truth_formula; key = f'd{i:05d}'; ion = ION.get(str(r.adduct), '[M+H]+')
        sj = subform_json(f, ion, r.mzs, r.ints, a.inten)
        assert sj is not None, f
        json.dump(sj, open(os.path.join(fd, key + '.json'), 'w'))
        with open(os.path.join(sd, key + '.ms'), 'w') as fh:
            fh.write(f'>{key} {float(r.precursor_mz):.5f}\n')
            for mz, it in zip(r.mzs, r.ints):
                fh.write(f'{float(mz):.5f} {float(it):.5f}\n')
    sampler = Sampler(os.path.join(FR, 'ckpt/DLM.ckpt')); sampler.model.eval()
    enc = SpectraEncoderGrowing(hidden_size=640, magma_modulo=2048, peak_attn_layers=2, num_heads=8, spectra_dropout=0.0, output_size=4096,
                                form_embedder='pos-cos', set_pooling='cls', refine_layers=4, pairwise_featurization=True, embed_instrument=False,
                                inten_transform='float', inten_prob=0.0, remove_prob=0.0, cls_type='ms1', spec_features='peakformula',
                                mol_features='fingerprint', top_layers=1, max_peaks=None).to(dev).eval()
    mck = torch.load(os.path.join(FR, 'ckpt/mist_msg.pt'), map_location='cpu', weights_only=False)
    res = enc.load_state_dict({re.sub(r'^model\.', '', k): v for k, v in mck.get('state_dict', mck).items()}, strict=False)
    assert not res.missing_keys
    feat = PeakFormula(subform_folder=fd, augment_data=False, cls_type='ms1', inten_transform='float', magma_modulo=2048, max_peaks=None)
    rows = []
    for i, r in enumerate(df.itertuples()):
        torch.manual_seed(i); np.random.seed(i); random.seed(i)
        tm = Chem.MolFromSmiles(r.truth_smiles)
        tfp = AllChem.GetMorganFingerprintAsBitVect(tm, 2, nBits=4096)
        tarr = np.zeros(4096, np.float32); DataStructs.ConvertToNumpyArray(tfp, tarr)
        tik = Chem.MolToInchiKey(tm).split('-')[0]
        sp2 = mdata.Spectra(spectra_name=f'd{i:05d}', spectra_file=os.path.join(sd, f'd{i:05d}.ms'), spectra_formula=r.truth_formula, instrument='timsTOF')
        b = feat.collate_fn([feat.featurize(sp2)]); b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
        with torch.no_grad():
            fp, _ = enc(b)
        prob = fp.cpu().numpy()[0]
        pfp = binarize_fingerprint(prob, 0.187)
        inter = float((pfp * tarr).sum()); tc = inter / max(1.0, float(pfp.sum() + tarr.sum() - inter))
        row = dict(molecule_id=r.molecule_id, formula=r.truth_formula, true_on=int(tarr.sum()), pred_on=int(pfp.sum()), tc_pred_true=tc,
                   prob_on_mean=float(prob[tarr > 0].mean()), prob_off_mean=float(prob[tarr == 0].mean()))
        for name, cond in (('oracle', tarr), ('mist', pfp)):
            set_len(sampler, r.truth_formula, a.len)
            o = generate_with_formula_filter(sampler=sampler, fingerprint_array=cond, target_formula=r.truth_formula, target_smiles=None,
                                             n_required=10, max_attempts=a.attempts, batch_size=16, softmax_temp=1.0, randomness=a.randomness)
            iks = []
            for s in o[0]:
                m = Chem.MolFromSmiles(s)
                iks.append(Chem.MolToInchiKey(m).split('-')[0] if m else None)
            row[f'{name}_rank'] = (iks.index(tik) + 1) if tik in iks else 0
            row[f'{name}_n'] = len(o[0]); row[f'{name}_valid'] = int(o[3]); row[f'{name}_fmatch'] = int(o[4]); row[f'{name}_gen'] = int(o[2])
            row[f'{name}_top'] = o[0][0] if o[0] else None
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if not k.endswith('_top')}), flush=True)
    d = pd.DataFrame(rows)
    out = dict(set=a.set, n=len(d), inten=a.inten, len=a.len, randomness=a.randomness, attempts=a.attempts, tc_pred_true_mean=float(d.tc_pred_true.mean()),
               oracle_hit1=float((d.oracle_rank == 1).mean()), oracle_hit10=float((d.oracle_rank > 0).mean()),
               mist_hit1=float((d.mist_rank == 1).mean()), mist_hit10=float((d.mist_rank > 0).mean()),
               oracle_fmatch_rate=float(d.oracle_fmatch.sum() / d.oracle_gen.sum()), mist_fmatch_rate=float(d.mist_fmatch.sum() / d.mist_gen.sum()),
               valid_rate=float(d.oracle_valid.sum() / d.oracle_gen.sum()))
    d.to_parquet(a.out.replace('.json', '.parquet'))
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
