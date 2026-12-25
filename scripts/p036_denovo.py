"""PROP-036 A1: 公開 b431 (lszlst/casmi26-b431-denovo v3) の de novo 段 (cell 22) を手元で再現し、集合の分子ごとに生成 list を残す。

b431 から写したもの (変えていない): MIST encoder の構成・mist_msg.pt・peak の subformula 割り当て (_assign)・ion の対応表 (_ION)・
FP の 2 値化閾値 0.187・generate_with_formula_filter (n_required 10・max_attempts 16・batch 16・temp 1.0・randomness 0.5)・
式は上位 3 (p036_sets.py が b431 の頻度表で作ったもの、J の行は除外済み)・spectrum は分子の最初の 1 本。
変えたもの: (1) MIST の state_dict は strict=False で読むが、missing key があれば assert で落とす (b431 は無検査)
(2) 分子ごとに seed を固定 (torch・numpy・random = seed + 分子の通し番号)。(3) 生成 list を式ごとに Tanimoto (予測 FP との) つきで保存。
出力: <out>/gen.jsonl (分子ごと 1 行) と meta.json。採点は .venv の p036_score.py (casmi.metric の key) で行う。
usage: CUDA_VISIBLE_DEVICES=3 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_frigid/bin/python scripts/p036_denovo.py \
         --set data/processed/p036/sets/jalt_nowhere.parquet --out data/processed/p036/gen/jalt_nowhere [--limit N]
"""
import argparse, itertools, json, os, random, re, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FR = os.path.join(ROOT, 'data/external/frigid')
sys.path.insert(0, os.path.join(FR, 'FRIGID/src'))

MASS = {'C': 12.0, 'H': 1.0078250319, 'N': 14.0030740052, 'O': 15.9949146221,
        'P': 30.97376151, 'S': 31.97207069, 'F': 18.99840320, 'Cl': 34.96885271,
        'Br': 78.9183376, 'I': 126.904468, 'Na': 22.98976928, 'K': 38.9637069,
        'Si': 27.9769265, 'B': 11.0093054, 'As': 74.9215965, 'Se': 79.9165218,
        'Fe': 55.9349375, 'Mg': 23.9850417, 'Ca': 39.9625909}
TOK = re.compile(r'([A-Z][a-z]?)(\d*)')
PROTON = 1.00727646 - 0.00054857990
ION = {'[M+H]+': '[M+H]+', '[M+Na]+': '[M+Na]+', '[M+K]+': '[M+K]+',
       '[M+NH4]+': '[M+H3N+H]+', '[M+H-H2O]+': '[M-H2O+H]+',
       '[M-H]-': '[M-H2O+H]+', '[M+CH2O2-H]-': '[M-H2O+H]+', '[M+Cl]-': '[M-H2O+H]+'}


def parse_formula(f):
    m2 = TOK.findall(f)
    if not m2 or ''.join(a + (b or '') for a, b in m2) != f:
        return None
    d = {}
    for e, n2 in m2:
        if e not in MASS:
            return None
        d[e] = d.get(e, 0) + (int(n2) if n2 else 1)
    return d


def assign(form, mzs, ppm=20.0, cap=300_000, ints=None):  # b431 cell 22 の _assign の写し (ints を渡すと (式, 強度) の組で返す — 追加)
    counts = parse_formula(form)
    if counts is None:
        return None
    els = list(counts)
    total = 1
    for e in els:
        total *= counts[e] + 1
    if total > cap:
        return None
    subs = []
    for combo in itertools.product(*[range(counts[e] + 1) for e in els]):
        if not any(combo):
            continue
        subs.append((''.join(f'{e}{c}' if c > 1 else e for e, c in zip(els, combo) if c),
                     sum(c * MASS[e] for c, e in zip(combo, els))))
    sm = np.array([m for _, m in subs])
    order = np.argsort(sm)
    sm_s = sm[order]
    names_s = [subs[i][0] for i in order]
    frags = []
    for k, mz in enumerate(mzs):
        for probe in (float(mz) - PROTON, float(mz)):
            lo, hi = probe * (1 - ppm * 1e-6), probe * (1 + ppm * 1e-6)
            i0, i1 = np.searchsorted(sm_s, lo), np.searchsorted(sm_s, hi)
            if i1 > i0:
                j = i0 + int(np.argmin(np.abs(sm_s[i0:i1] - probe)))
                frags.append(names_s[j] if ints is None else (names_s[j], ints[k]))
                break
    return frags


def assign_real(form, mzs, ints, ppm=20.0, cap=300_000):
    """--inten real 用 (b431 からの変更): 割り当ては assign と同じ規則で、強度は実測 (最大で正規化)、同じ部分式は最大強度の 1 本に。
    MIST の学習時の subformula 表 (式ごとに 1 行・実強度) に近づける。→ (frags, intens)"""
    frags = assign(form, mzs, ppm, cap, ints=ints)
    if frags is None:
        return None, None
    best = {}
    for f, it in frags:
        best[f] = max(best.get(f, 0.0), float(it))
    if not best:
        return [], []
    mx = max(best.values()) or 1.0
    fs = sorted(best, key=lambda f: -best[f])
    return fs, [best[f] / mx for f in fs]


LEN_DEFAULT = list(range(20, 100))   # Sampler の既定 (repo に data/len.pk が無いとき)。b431 も同じと推定 (要確認)


def set_len(sampler, form, mode):
    """--len fit 用 (b431 からの変更): 生成長を式の重原子数から決める。COCONUT 5,000 構造の SAFE token 数の直線
    tokens = 4.93 + 1.906 × 重原子 (残差 sd 9.5、p036 の診断で実測) の ±10。既定の一様 20-99 では重原子 > 50 の分子が作れない。"""
    if mode != 'fit':
        sampler.seq_len_list = LEN_DEFAULT
        return
    heavy = sum(int(n or 1) for e, n in TOK.findall(form) if e != 'H')
    c = int(round(4.93 + 1.906 * heavy))
    sampler.seq_len_list = list(range(max(8, c - 10), min(256, c + 11)))


def subform_json(form, ion, mzs, ints, inten):
    if inten == 'real':
        frags, intens = assign_real(form, mzs, ints)
    else:
        frags = assign(form, mzs)
        intens = None if frags is None else [1.0] * len(frags)
    if frags is None:
        return None
    return {'cand_form': form, 'cand_ion': ion, 'output_tbl': {'formula': frags, 'ms2_inten': intens, 'ions': [ion] * len(frags)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--len', choices=['b431', 'fit'], default='b431', help='b431 = 一様 20-99 (Sampler 既定) / fit = 式の重原子数から (set_len)')
    ap.add_argument('--inten', choices=['b431', 'real'], default='b431',
                    help='b431 = 全 peak を強度 1.0 で (b431 の写し) / real = 実強度・部分式ごとに 1 本 (MIST の学習時に近い)')
    ap.add_argument('--dlm', default=os.path.join(FR, 'ckpt/DLM.ckpt'))
    ap.add_argument('--mist', default=os.path.join(FR, 'ckpt/mist_msg.pt'))
    a = ap.parse_args()
    import torch
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    from dlm.sampler import Sampler
    from mist.models import SpectraEncoderGrowing
    from mist.data.featurizers import PeakFormula
    from mist.data import data as mdata
    from dlm.utils.benchmark_utils import binarize_fingerprint, generate_with_formula_filter

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert dev == 'cuda', 'GPU が見えない (CUDA_VISIBLE_DEVICES を確認)'
    df = pd.read_parquet(a.set)
    if a.limit:
        df = df.head(a.limit)
    os.makedirs(a.out, exist_ok=True)
    wd = os.path.join(a.out, 'io'); sd, fd = os.path.join(wd, 'spec'), os.path.join(wd, 'subform')
    os.makedirs(sd, exist_ok=True); os.makedirs(fd, exist_ok=True)
    done = set()
    gp = os.path.join(a.out, 'gen.jsonl')
    if os.path.exists(gp):
        done = {json.loads(l)['molecule_id'] for l in open(gp)}
    t0 = time.time()
    sampler = Sampler(a.dlm)
    sampler.model.eval()
    enc = SpectraEncoderGrowing(
        hidden_size=640, magma_modulo=2048, peak_attn_layers=2, num_heads=8,
        spectra_dropout=0.0, output_size=4096, form_embedder='pos-cos', set_pooling='cls',
        refine_layers=4, pairwise_featurization=True, embed_instrument=False,
        inten_transform='float', inten_prob=0.0, remove_prob=0.0, cls_type='ms1',
        spec_features='peakformula', mol_features='fingerprint', top_layers=1,
        max_peaks=None).to(dev).eval()
    mck = torch.load(a.mist, map_location='cpu', weights_only=False)
    msd = {re.sub(r'^model\.', '', k): v for k, v in mck.get('state_dict', mck).items()}
    res = enc.load_state_dict(msd, strict=False)
    assert not res.missing_keys, f'MIST の missing key {len(res.missing_keys)}: {res.missing_keys[:5]}'
    meta = dict(set=a.set, n_mol=len(df), seed=a.seed, inten=a.inten, len=a.len, dlm=a.dlm, mist=a.mist, mist_unexpected=list(res.unexpected_keys),
                load_s=round(time.time() - t0, 1), torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    print('[p036] models loaded', json.dumps(meta, ensure_ascii=False), flush=True)
    # 入力ファイルを全部書いてから PeakFormula を作る (init で subform dir を走査するので、後から書いた分は KeyError。b431 も同じ順)
    for i, r in enumerate(df.itertuples()):
        if r.molecule_id in done:
            continue
        for j, f in enumerate(r.forms):
            key = f'{i:05d}__{j}'
            ion = ION.get(str(r.adduct), '[M+H]+')
            sj = subform_json(f, ion, r.mzs, r.ints, a.inten)
            if sj is None:
                continue
            json.dump(sj, open(os.path.join(fd, key + '.json'), 'w'))
            with open(os.path.join(sd, key + '.ms'), 'w') as fh:
                fh.write(f'>{key} {float(r.precursor_mz):.5f}\n')
                for mz, it in zip(r.mzs, r.ints):
                    fh.write(f'{float(mz):.5f} {float(it):.5f}\n')
    feat = PeakFormula(subform_folder=fd, augment_data=False, cls_type='ms1',
                       inten_transform='float', magma_modulo=2048, max_peaks=None)
    n_new = 0
    with open(gp, 'a') as fo:
        for i, r in enumerate(df.itertuples()):
            if r.molecule_id in done:
                continue
            seed = a.seed + i
            torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
            tm = time.time()
            rec = dict(molecule_id=r.molecule_id, forms=list(r.forms), per_form=[])
            for j, f in enumerate(r.forms):
                key = f'{i:05d}__{j}'
                ion = ION.get(str(r.adduct), '[M+H]+')
                frags = assign(f, r.mzs)
                ent = dict(formula=f, smiles=[], sims=[], n_frags=None if frags is None else len(frags), error=None)
                try:
                    assert frags is not None, '式を解釈できない (b431 の _assign が None)'
                    sp2 = mdata.Spectra(spectra_name=key, spectra_file=os.path.join(sd, key + '.ms'),
                                        spectra_formula=f, instrument='timsTOF')
                    b = feat.collate_fn([feat.featurize(sp2)])
                    b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
                    with torch.no_grad():
                        fp, _ = enc(b)
                    pfp = binarize_fingerprint(fp.cpu().numpy()[0], 0.187)
                    set_len(sampler, f, a.len)
                    o = generate_with_formula_filter(
                        sampler=sampler, fingerprint_array=pfp, target_formula=f,
                        target_smiles=None, n_required=10, max_attempts=16,
                        batch_size=16, softmax_temp=1.0, randomness=0.5)
                    ent['smiles'] = [x for x in o[0] if isinstance(x, str) and x]
                    ent['sims'] = [float(x) for x in o[1]][:len(ent['smiles'])]
                    ent['n_generated'], ent['n_valid'], ent['n_formula_matched'] = int(o[2]), int(o[3]), int(o[4])
                    ent['fp_on'] = int(pfp.sum())
                except Exception as ex:   # b431 と同じく分子 × 式の失敗は記録して続ける (数は meta で検査)
                    ent['error'] = f'{type(ex).__name__}: {str(ex)[:200]}'
                rec['per_form'].append(ent)
            rec['secs'] = round(time.time() - tm, 2)
            fo.write(json.dumps(rec) + '\n'); fo.flush()
            n_new += 1
            if n_new % 20 == 0:
                print(f'[p036] {n_new} 分子 ({time.time() - t0:.0f}s)', flush=True)
    recs = [json.loads(l) for l in open(gp)]
    n_err = sum(e['error'] is not None for rr in recs for e in rr['per_form'])
    n_pairs = sum(len(rr['per_form']) for rr in recs)
    meta.update(n_done=len(recs), n_pairs=n_pairs, n_pair_errors=n_err, total_s=round(time.time() - t0, 1),
                mean_s_per_mol=float(np.mean([rr['secs'] for rr in recs])) if recs else None)
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p036] done', json.dumps(meta, ensure_ascii=False))
    assert n_pairs > 0 and n_err < 0.5 * n_pairs, '分子 × 式の半数以上が失敗 (配線を疑う)'


if __name__ == '__main__':
    main()
