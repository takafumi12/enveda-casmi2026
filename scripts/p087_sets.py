"""PROP-087 prereg: gate 0 の集合 (P0・P1・A・A′・C・B) を作り、並べ替えの対照の対応表と、起案時の数 (249・24・13) を assert する。

集合 (分子ごとに 1 spectrum、[M+H]+。§2.1):
  P0  : MassSpecGym 1.0 の fold=test ∧ [M+H]+。構造 (metric key) ごとに identifier 順で最初の 1 本、rng(seed=0) の並べ替え順を保存し、
        先頭から「repo の前処理の test split にある」ものを 200 本 (repo の split との照合は段 0 で。ここでは順序だけ固定)
  P1  : fold=train ∧ [M+H]+、同じ作り方で rng(seed=0)、先頭 100
  A   : p036-sets の jalt_nowhere のうち MSG 外 (key が MSG のどの fold にも無い) ∧ 最初の spectrum が [M+H]+ → 249
  A′  : 同じく MSG 内 ∧ [M+H]+ → 13
  C   : E180 1,572 (e180_400 ∪ e180_rest1172) のうち [M+H]+ の spectrum を持つ分子、spectrum_id 順で最初の [M+H]+ 1 本。MSG 外を key で確認
  B   : C のうち PROP-073 の T2 (87 分子) → 24
付ける列: truth_key (casmi.metric)・truth_formula・forms (式 (b) = b431 型の頻度表の上位 3、J の group を除く)・MSG train への最大 Tc
  (Morgan r2 2048、構造は MSG train の SMILES)・Murcko 骨格 (A・A′・C)。並べ替え (P0・A): rng(seed=0) の derangement で、
  別の key の分子の spectrum を割り当てる (与える式は自分の正解の式のまま)。
出力: data/processed/p087/sets/*.parquet (git 外、コンペ由来の分子ごとの表) と experiments/evidence/p087-prereg/sets_summary.json
  (件数・adduct の内訳・各集合の id 一覧の sha256。一覧そのものは commit しない)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p087_sets.py
"""
import hashlib, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.realpath(os.path.join(ROOT, 'data'))   # data は main の実体を読む
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
from casmi.metric import metric_key, rdkit_version_ok
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
import p036_sets as s36

RDLogger.DisableLog('rdApp.*')
OUT = os.path.join(DATA, 'processed/p087/sets')
EVD = os.path.join(ROOT, 'experiments/evidence/p087-prereg')
SEED = 0
N_P0, N_P1 = 200, 100
EXPECT = dict(A=249, Aprime=13, B=24)


def fp(smi):
    m = Chem.MolFromSmiles(smi)
    return None if m is None else AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)


def murcko(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return None


def ids_sha(ids):
    return hashlib.sha256('\n'.join(map(str, ids)).encode()).hexdigest()


def derangement(keys, seed):
    """別の key の分子へ割り当てる並べ替え (自分・同じ key には当てない)。rng を進めて条件を満たすまで引き直す。"""
    rng = np.random.default_rng(seed)
    keys = np.asarray(keys)
    for t in range(10_000):
        p = rng.permutation(len(keys))
        if not np.any(keys[p] == keys):
            return p, t
    raise AssertionError('derangement が作れない')


def msg_table():
    cols = ['identifier', 'mzs', 'intensities', 'smiles', 'formula', 'precursor_mz', 'adduct', 'instrument_type', 'fold']
    m = pd.read_csv(os.path.join(DATA, 'external/massspecgym/MassSpecGym.tsv'), sep='\t', usecols=cols)
    k = pd.read_parquet(os.path.join(DATA, 'processed/p003/msg_keys.parquet'))
    k2 = dict(zip(k.smiles, k.key))
    m['key'] = m.smiles.map(k2)
    assert m.key.notna().mean() > 0.99, f'msg_keys で引けない SMILES が多い: {m.key.isna().mean():.3f}'
    return m


def msg_sample(m, fold, n, seed):
    s = m[(m.fold == fold) & (m.adduct == '[M+H]+') & m.key.notna()].sort_values('identifier')
    s = s.drop_duplicates('key', keep='first').reset_index(drop=True)
    order = np.random.default_rng(seed).permutation(len(s))
    s = s.iloc[order].reset_index(drop=True)
    s['perm_pos'] = np.arange(len(s))
    out = pd.DataFrame(dict(
        molecule_id=s.identifier, truth_smiles=s.smiles, truth_key=s.key, truth_formula=s.formula,
        adduct=s.adduct, precursor_mz=s.precursor_mz.astype(float), instrument=s.instrument_type,
        mzs=s.mzs.map(lambda x: [float(v) for v in x.split(',')]),
        ints=s.intensities.map(lambda x: [float(v) for v in x.split(',')]),
        perm_pos=s.perm_pos))
    return out, len(out)


def main():
    assert rdkit_version_ok()
    os.makedirs(OUT, exist_ok=True); os.makedirs(EVD, exist_ok=True)
    summ = dict(seed=SEED, sets={})
    m = msg_table()
    msg_keys_any = set(m.key.dropna())
    tr = m[m.fold == 'train'].drop_duplicates('key')
    tr_fps = [f for f in (fp(s) for s in tr.smiles) if f is not None]
    summ['msg'] = dict(n_rows=len(m), n_keys_any=len(msg_keys_any), n_train_struct_fp=len(tr_fps))
    print('[msg]', summ['msg'], flush=True)

    def max_tc(smiles):
        out = []
        for s in smiles:
            f = fp(s)
            out.append(np.nan if f is None else float(max(DataStructs.BulkTanimotoSimilarity(f, tr_fps))))
        return out

    # ---- P0・P1 (並べ替え順をまるごと保存、先頭から採る。repo の split との照合は段 0)
    for name, fold, n in (('P0', 'test', N_P0), ('P1', 'train', N_P1)):
        s, n_all = msg_sample(m, fold, n, SEED)
        s.to_parquet(os.path.join(OUT, f'{name}_order.parquet'))
        head = s.head(n)
        summ['sets'][name] = dict(rule=f'MSG fold={fold} ∧ [M+H]+、key ごとに identifier 順で最初の 1 本、rng(seed={SEED}) の順の先頭 {n} (段 0 で repo の split に無いものは飛ばす)',
                                  n_pool=n_all, n_take=n, head_sha256=ids_sha(head.molecule_id))

    # ---- A・A′ (p036-sets の jalt_nowhere、最初の spectrum が [M+H]+)
    jn = pd.read_parquet(os.path.join(DATA, 'processed/p036/sets/jalt_nowhere.parquet'))
    jn['in_msg'] = jn.truth_key.isin(msg_keys_any)
    pm = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p036-denovo/per_molecule_msg.parquet'))
    pm = pm[pm.set == 'jalt_nowhere'].set_index('molecule_id').in_msg_any
    assert (jn.set_index('molecule_id').in_msg == pm.reindex(jn.molecule_id).values).all(), 'MSG 内外が p036 と違う'
    mh = jn.adduct == '[M+H]+'
    A = jn[~jn.in_msg & mh].reset_index(drop=True)
    Ap = jn[jn.in_msg & mh].reset_index(drop=True)
    assert len(A) == EXPECT['A'] and len(Ap) == EXPECT['Aprime'], (len(A), len(Ap))
    summ['jalt_nowhere_adduct_by_msg'] = {f'{k[0]}|{k[1]}': int(v) for k, v in jn.groupby(['in_msg', 'adduct']).size().items()}

    # ---- C・B (E180 の [M+H]+ を持つ分子)
    te = pd.concat([pd.read_parquet(os.path.join(DATA, f'processed/p033/panels/{p}/test.parquet')) for p in ('e180_400', 'e180_rest1172')])
    tt = pd.concat([pd.read_parquet(os.path.join(DATA, f'processed/p033/panels/{p}/truth.parquet')) for p in ('e180_400', 'e180_rest1172')])
    assert tt.molecule_id.is_unique and len(tt) == 1572, len(tt)
    t2 = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p073-g0/reach_main.parquet'))
    t2 = set(t2.loc[t2.set == 'T2', 'molecule_id'])
    assert len(t2) == 87
    sp = pd.read_parquet(os.path.join(DATA, 'processed/splits/split_v2/rows.parquet'), columns=['row', 'fold'])
    prior, bins, pmeta = s36.build_prior(set(sp.row[sp.fold == 'J']))
    te_mh = te[te.adduct == '[M+H]+'].sort_values('spectrum_id').drop_duplicates('molecule_id', keep='first')
    tsmi = dict(zip(tt.molecule_id, tt.smiles))
    recs = []
    for r in te_mh.itertuples():
        smi = tsmi[r.molecule_id]
        key = metric_key(smi)
        assert key, r.molecule_id
        tf = s36.formula_of(smi)
        forms10 = s36.top_formulas(prior, bins, float(r.precursor_mz), r.adduct, k=10)
        recs.append(dict(molecule_id=r.molecule_id, spectrum_id=r.spectrum_id, truth_smiles=smi, truth_key=key, truth_formula=tf,
                         adduct=r.adduct, precursor_mz=float(r.precursor_mz), instrument=r.instrument_type,
                         mzs=np.asarray(r.ms2_mzs, float).tolist(), ints=np.asarray(r.ms2_normalized_intensities, float).tolist(),
                         forms=forms10[:3], form_rank=(forms10.index(tf) + 1) if tf in forms10 else 0,
                         in_t2=r.molecule_id in t2, in_msg=key in msg_keys_any))
    C = pd.DataFrame(recs)
    assert not C.in_msg.any(), 'E180 に MSG 内の構造がある'

    # ---- 層の列 (最大 Tc・骨格)
    for name, df in (('A', A), ('Aprime', Ap), ('C', C)):
        df['max_tc_msg_train'] = max_tc(df.truth_smiles)
        df['murcko'] = [murcko(s) for s in df.truth_smiles]
        assert df.max_tc_msg_train.notna().all(), name
    B = C[C.in_t2].reset_index(drop=True)
    assert len(B) == EXPECT['B'], len(B)

    # ---- 並べ替えの対照 (P0 は採る 200 本が段 0 で決まるので、ここでは A だけ作り、P0 は同じ関数・seed で段 0 に作る)
    pA, tries = derangement(A.truth_key.values, SEED)
    A['shuffle_src'] = A.molecule_id.values[pA]
    summ['shuffle'] = dict(rule='np.random.default_rng(0).permutation を、どの分子も自分と同じ key の spectrum を受けないまで引き直す (P0 も同じ関数・seed 0)',
                           A_tries=int(tries))

    for name, df in (('A', A), ('Aprime', Ap), ('C', C), ('B', B)):
        df.to_parquet(os.path.join(OUT, f'{name}.parquet'))
        fr = df.form_rank.values
        st = dict(n=len(df), ids_sha256=ids_sha(df.molecule_id), adduct=df.adduct.value_counts().to_dict(),
                  formula_recall_at3=float(np.mean((fr >= 1) & (fr <= 3))),
                  max_tc_msg_train=dict(q=[float(x) for x in np.quantile(df.max_tc_msg_train, [0.1, 0.5, 0.9])],
                                        n_far_lt_0_7=int((df.max_tc_msg_train < 0.7).sum())),
                  n_murcko=int(df.murcko.nunique()))
        if name in ('C', 'B'):
            st['instrument'] = df.instrument.value_counts().to_dict()
        summ['sets'][name] = st
        print(name, json.dumps(st, ensure_ascii=False), flush=True)
    summ['prior'] = pmeta
    json.dump(summ, open(os.path.join(EVD, 'sets_summary.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
