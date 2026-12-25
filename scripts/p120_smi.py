"""PROP-120 段 1b の前処理: A の集合 (A_a_inB) の候補の key → SMILES・分子式の表を lane ごとに作る (.venv、CPU)。
a_out (p118 / p120) は key だけで SMILES を持たない。候補の出どころ (p117_feat の probe) と同じ表から引く:
  PC = p117/feat/<lane>.jsonl の pc_keys・pc_smi (分子ごと) / pool = casmi26-v2-pool の pool_meta / e2 = p116/e2db_mass (train 構造を含む) /
  library の構造 = e180_400 の work/train_structs。jnp_c1 は p121 A′ の smiles 列をそのまま使う。
  jsonl の pc_keys は PC の上位 50 本だけなので、残りの PC の候補は PubChem の索引 (pctier の pc_mass・pc_off・pc_smiles) を分子の target ±10 ppm
  (probe_core2.PPM と同じ) の窓で読み、SMILES → InChIKey14 (速い) で突き合わせ、合わない key だけ窓の全 entry を metric_key で数え直す。
引けない候補は assert で落とす (0 件を要求、黙って捨てない)。分子式は rdkit の CalcMolFormula (同じ式の群の定義、lane と H で同じ関数)。
出力: data/processed/p120/smi/<lane>.parquet (molecule_id, key, smiles, formula)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p120_smi.py [--lanes h,h_c1,...]
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import pandas as pd  # noqa: E402
import p114_spec as SP  # noqa: E402

PR = SP.PR
KR = os.path.join(PR, 'p112/runs/9c/e180_400/kroot/kaggle')
POOLM = os.path.join(KR, 'input/casmi26-p103-assets/casmi26-v2-pool/pool_meta.parquet')
TRS = os.path.join(KR, 'working/work/train_structs.parquet')
OUT = os.path.join(PR, 'p120/smi')
PCT = os.path.join(KR, 'input/casmi26-p103-pctier')
PPM = 10.0
LANES = list(SP.SPECS) + ['h', 'h_c1', 'j_c1np']
_PC = {}


def _pc_init():
    import numpy as np
    _PC['m'] = np.load(os.path.join(PCT, 'pc_mass.npy'), mmap_mode='r')
    _PC['o'] = np.load(os.path.join(PCT, 'pc_off.npy'), mmap_mode='r')
    _PC['s'] = np.load(os.path.join(PCT, 'pc_smiles.npy'), mmap_mode='r')


def _pc_find(task):
    """(mid, target, keys) → {key: smiles}。窓の entry を IK14 で、合わない key があれば metric_key で"""
    import numpy as np
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    mid, tgt, keys = task
    if not _PC:
        _pc_init()
    M, O, S = _PC['m'], _PC['o'], _PC['s']
    tol = tgt * PPM * 1e-6
    a, b = int(np.searchsorted(M, tgt - tol, 'left')), int(np.searchsorted(M, tgt + tol, 'right'))
    want = set(keys); got = {}
    smis = [bytes(S[O[i]:O[i + 1]]).decode() for i in range(a, b)]
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        try:
            k = Chem.MolToInchiKey(m)[:14]
        except Exception:
            continue
        if k in want and k not in got:
            got[k] = s
            if len(got) == len(want):
                break
    rest = want - set(got)
    if rest:
        from casmi.metric import metric_key
        for s in smis:
            try:
                k = metric_key(s)
            except Exception:
                continue
            if k in rest and k not in got:
                got[k] = s
                if not (rest - set(got)):
                    break
    return mid, got, b - a


def a_set(lane):
    if lane in ('h', 'h_c1'):
        a = pd.read_parquet(SP.rp(f'p120/a_out/{lane}.parquet'), columns=['molecule_id', 'key', 'A_a_inB'])
    elif lane == 'j_c1np':      # J-c1np = J-c1 (cap10) の A の表のうち J-np の 250 分子 (p118_score.panels_T と同じ切り方)
        jn = set(pd.read_parquet(os.path.join(PR, 'p096/panels/j_np/test.parquet'), columns=['molecule_id']).molecule_id.astype(str))
        a = pd.read_parquet(os.path.join(PR, 'p118/a_out/j_c1.parquet'), columns=['molecule_id', 'key', 'A_a_inB'])
        a = a[a.molecule_id.astype(str).isin(jn)]
        assert a.molecule_id.nunique() == 250, a.molecule_id.nunique()
    elif lane == 'jnp_c1':
        a = pd.read_parquet(os.path.join(PR, 'p121/a0/A/jnp_c1.parquet'), columns=['molecule_id', 'key', 'A_a_inB', 'smiles'])
    else:
        a = pd.read_parquet(SP.rp(f'p118/a_out/{lane}.parquet'), columns=['molecule_id', 'key', 'A_a_inB'])   # PROP-123: j_c1x は redirect で p123
    return a[a.A_a_inB].drop(columns='A_a_inB').reset_index(drop=True)


def main():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', default=','.join(LANES))
    a = ap.parse_args()
    G = {}
    for f, cols in ((TRS, ['key', 'smiles']), (os.path.join(PR, 'p116/e2db_mass.parquet'), ['key', 'smiles']), (POOLM, ['key', 'smiles'])):
        d = pd.read_parquet(f, columns=cols).dropna()
        for k, s in zip(d.key.values, d.smiles.values):
            G.setdefault(k, s)            # 先に読んだ表を優先 (train 構造 → e2 → pool)
    print('[p120 smi] 全体の key', len(G), flush=True)
    os.makedirs(os.path.dirname(SP.rp('p120/smi/meta.json')), exist_ok=True)
    fcache = {}

    def formula(s):
        if s not in fcache:
            m = Chem.MolFromSmiles(s)
            fcache[s] = CalcMolFormula(m) if m is not None else None
        return fcache[s]
    rep = {}
    for lane in a.lanes.split(','):
        A = a_set(lane)
        if lane != 'jnp_c1':
            pcm = {}
            src = 'h' if lane == 'h_c1' and not os.path.exists(SP.rp('p117/feat/h_c1.jsonl')) else lane
            src = 'j_c1' if lane == 'j_c1np' else src
            for ln in open(SP.rp(f'p117/feat/{src}.jsonl')):
                r = json.loads(ln)
                pcm[str(r['molecule_id'])] = dict(zip(r.get('pc_keys') or [], r.get('pc_smi') or []))
            sm = []
            for m, k in zip(A.molecule_id.values, A.key.values):
                s = (pcm.get(str(m)) or {}).get(k)
                sm.append(s if s is not None else G.get(k))
            A['smiles'] = sm
            miss = A.smiles.isna()
            if miss.any():
                import multiprocessing as mp
                tg = {}
                for ln in open(SP.rp(f'p117/feat/{src}.jsonl')):
                    r = json.loads(ln); tg[str(r['molecule_id'])] = float(r['target'])
                need = A[miss].groupby('molecule_id').key.apply(list)
                tasks = [(m, tg[str(m)], ks) for m, ks in need.items()]
                nw = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
                found, nwin = {}, 0
                with mp.get_context('fork').Pool(nw) as P:
                    for m, got, nn in P.imap_unordered(_pc_find, tasks, chunksize=1):
                        found[m] = got; nwin += nn
                A.loc[miss, 'smiles'] = [found[m].get(k) for m, k in zip(A.molecule_id[miss], A.key[miss])]
                print(f'[p120 smi] {lane}: PC の窓で探した key {int(miss.sum())} (分子 {len(tasks)}・窓 {nwin})、残り {int(A.smiles.isna().sum())}', flush=True)
        miss = A.smiles.isna()
        # score_key (v3 の chem、版の違う rdkit) と metric_key が違う PC の entry は引けない (K1c で ≤ 0.4%)。0.2% までは記録して残す
        # (GL/ICE は欠け、分子式は欠け = 自分だけの群)、越えたら落とす
        assert miss.sum() <= 0.002 * len(A), f'{lane}: SMILES の引けない候補 {int(miss.sum())} / {len(A)} 例 {A[miss].head(3).to_dict("records")}'
        A['formula'] = [formula(s) if isinstance(s, str) else None for s in A.smiles.values]
        nf = int(A.formula.isna().sum())
        assert nf <= 0.003 * len(A), f'{lane}: 分子式の出ない候補 {nf}'
        A.to_parquet(SP.rp(f'p120/smi/{lane}.parquet'), index=False)
        rep[lane] = dict(rows=int(len(A)), mols=int(A.molecule_id.nunique()), no_smiles=int(miss.sum()), no_formula=nf)
        print('[p120 smi]', lane, rep[lane], flush=True)
    mf = SP.rp('p120/smi/meta.json')
    old = json.load(open(mf)) if os.path.exists(mf) else {}
    json.dump(dict(old, **rep), open(mf, 'w'), indent=1)


if __name__ == '__main__':
    main()
