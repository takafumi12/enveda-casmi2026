"""PROP-087: 自前の集合 (A・A′・C・B・P0・P1) を DualLGD が読む形のデータディレクトリにする (式 (a) / 式 (b) / 並べ替え)。

repo の前処理をそのまま使う: peak の subformula の注釈は repo 同梱の `src/mist/subformulae/assign_subformulae.py`
(mass-diff-thresh は MSG の既定 20 ppm) を**与える式ごとに**呼ぶ。原子の組成 (生成する分子の重原子) は labels.tsv の
smiles から作られる (GraphFeaturizer) ので、式 (b) では「その式の重原子の多重集合」を持つダミーの SMILES を入れる
(結合は拡散で作られるので、ダミーの結合は使われない。確認: sample_batch は X を固定し E を雑音から始める)。
  --formula a        : 正解の分子式 (1 分子 1 件)
  --formula b        : 自前の式推定の上位 3 (1 分子 3 件、spec 名に __0/__1/__2)
  --formula shuffle  : 式は正解のまま、spectrum を別の分子のもの (集合の shuffle_src 列) に差し替え
出力: <dest>/data/msg/{labels.tsv, split.tsv, spec_files/, subformulae/default_subformulae/, 統計 4 ファイル (本物の copy)}
      と build.json (件数・外れ (語彙外・式を解釈できない) の内訳)
usage: scripts/run_limited.sh --cores 8 .venv_duallgd/bin/python scripts/p087_build.py \\
         --set data/processed/p087/sets/A.parquet --formula a --dest data/processed/p087/run/A_a
"""
import argparse, json, os, re, shutil, subprocess, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.realpath(os.path.join(ROOT, 'data'))
EXT = os.path.join(DATA, 'external/duallgd')
REPO = os.path.join(EXT, 'DualLGD')
MSG = os.path.join(EXT, 'msg_data/msg')
STATS = ('n_counts.txt', 'atom_types.txt', 'edge_types.txt', 'valencies.txt')
TOK = re.compile(r'([A-Z][a-z]?)(\d*)')
# DualLGD の原子の語彙 (src/datasets/spec2mol_dataset.py の atom_decoder)
VOCAB = {'C', 'O', 'P', 'N', 'S', 'Cl', 'F', 'H'}


def heavy_atoms(formula):
    """式 → 重原子の多重集合 (H は除く)。語彙外の元素があれば None。"""
    m = TOK.findall(formula or '')
    if not m or ''.join(a + (b or '') for a, b in m) != formula:
        return None
    out = []
    for el, n in m:
        if el not in VOCAB:
            return None
        if el == 'H':
            continue
        out.extend([el] * (int(n) if n else 1))
    return out or None


def dummy_smiles(atoms, plain=False):
    """重原子の多重集合を持つ、結合の無い SMILES。plain=True なら括弧なし (暗黙の H がつく)。"""
    return '.'.join(atoms if plain else [f'[{a}]' for a in atoms])


VAL = {'C': 4, 'N': 3, 'O': 2, 'S': 2, 'P': 3, 'F': 1, 'Cl': 1}


def tree_molecule(atoms, seed=0, tries=40):
    """その重原子の多重集合を持つ「もっともらしい結合の分子」を 1 つ作る (正解とは別の構造)。
    原子をランダムに並べ、残り価数のある既存の原子に単結合でつないで木を作る → sanitize が通るものを返す。
    目的: 入力の結合が生成に効くかを切り分け、式 (b) でも「結合のある分子」を与えられるようにする。"""
    import random
    from rdkit import Chem
    for t in range(tries):
        rng = random.Random(seed * 1000 + t)
        order = atoms[:]
        rng.shuffle(order)
        order.sort(key=lambda a: VAL.get(a, 1) < 2)      # 1 価の原子 (F・Cl) は後ろへ
        m = Chem.RWMol()
        idx = [m.AddAtom(Chem.Atom(a)) for a in order]
        cap = [VAL.get(a, 1) for a in order]
        ok = True
        for i in range(1, len(order)):
            cand = [j for j in range(i) if cap[j] > 0]
            if not cand:
                ok = False
                break
            j = rng.choice(cand)
            m.AddBond(idx[j], idx[i], Chem.rdchem.BondType.SINGLE)
            cap[i] -= 1
            cap[j] -= 1
        if not ok:
            continue
        try:
            mol = m.GetMol()
            Chem.SanitizeMol(mol)
            smi = Chem.MolToSmiles(mol)
            m2 = Chem.MolFromSmiles(smi)
            if m2 is not None and m2.GetNumAtoms() == len(order):
                return smi
        except Exception:
            continue
    return None


def atoms_in_true_order(smi):
    """正解の構造の canonical SMILES の原子の並び (重原子の記号の列)。ダミーの並びの切り分け用。"""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    m = Chem.MolFromSmiles(Chem.MolToSmiles(m, isomericSmiles=False))
    return [a.GetSymbol() for a in m.GetAtoms()]


def write_ms(path, name, formula, precursor_mz, mzs, ints, ion='[M+H]+'):
    with open(path, 'w') as f:
        f.write(f'>compound {name}\n>formula {formula}\n>parentmass {float(precursor_mz):.5f}\n>ionization {ion}\n>InChi None\n\n')
        f.write('>ms2peaks\n')
        for mz, it in zip(mzs, ints):
            f.write(f'{float(mz):.5f} {float(it):.6f}\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--formula', choices=['a', 'b', 'shuffle'], required=True)
    ap.add_argument('--dest', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--shard', type=int, default=0, help='--nshard と一緒に: 分子を shard ごとに分けて別の GPU で回す')
    ap.add_argument('--nshard', type=int, default=0)
    ap.add_argument('--dummy-bonds', choices=['none', 'tree'], default='none',
                    help='none = 原子だけ (結合なし) / tree = その式を持つ別の構造 (木の結合、正解とは別)')
    ap.add_argument('--dummy-order', choices=['grouped', 'true'], default='grouped',
                    help='ダミーの原子の並び: grouped = 元素ごとにまとめる (既定) / true = 正解の canonical の並び (切り分け用)')
    ap.add_argument('--dummy-plain', action='store_true', help='ダミーを括弧なしにする (暗黙の H がつく)')
    ap.add_argument('--true-smiles', action='store_true',
                    help='labels の smiles に正解の構造を入れる (式 (a)・並べ替えだけ。ダミーの原子だけの SMILES との切り分け用)')
    ap.add_argument('--mass-diff-thresh', type=float, default=20.0)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    df = pd.read_parquet(a.set)
    if a.limit:
        df = df.head(a.limit)
    if a.nshard:
        assert 0 <= a.shard < a.nshard
        df = df.iloc[a.shard::a.nshard].reset_index(drop=True)
    a.dest = os.path.realpath(a.dest)
    dest = os.path.join(a.dest, 'data/msg')
    sd, fd = os.path.join(dest, 'spec_files'), os.path.join(dest, 'subformulae/default_subformulae')
    os.makedirs(sd, exist_ok=True); os.makedirs(fd, exist_ok=True)
    if a.formula == 'shuffle':
        assert 'shuffle_src' in df.columns, '並べ替えの対応表 (shuffle_src 列) が無い'
        spec_by_id = dict(zip(df.molecule_id, zip(df.mzs, df.ints, df.precursor_mz)))
    rows, skipped = [], []
    for r in df.itertuples():
        forms = [r.truth_formula] if a.formula in ('a', 'shuffle') else list(r.forms)
        mzs, ints, pmz = r.mzs, r.ints, r.precursor_mz
        if a.formula == 'shuffle':
            mzs, ints, pmz = spec_by_id[r.shuffle_src]
        for j, f in enumerate(forms):
            at = heavy_atoms(f)
            name = f'{r.molecule_id}__{j}' if a.formula == 'b' else str(r.molecule_id)
            if at is None:
                skipped.append(dict(molecule_id=r.molecule_id, formula=f, reason='語彙外か式を解釈できない'))
                continue
            if a.true_smiles:
                smi = r.truth_smiles
            elif a.dummy_bonds == 'tree':
                smi = tree_molecule(at, seed=abs(hash(str(r.molecule_id) + f)) % 10_000)
                if smi is None:
                    skipped.append(dict(molecule_id=r.molecule_id, formula=f, reason='木の分子を作れない'))
                    continue
            else:
                at2 = at
                if a.dummy_order == 'true':
                    ao = atoms_in_true_order(r.truth_smiles)
                    if ao is not None and sorted(ao) == sorted(at):
                        at2 = ao
                smi = dummy_smiles(at2, plain=a.dummy_plain)
            assert not (a.true_smiles and a.formula == 'b'), '式 (b) では正解の構造は使えない'
            m = Chem.MolFromSmiles(smi)
            if m is None or (not a.true_smiles and a.dummy_bonds == 'none' and m.GetNumAtoms() != len(at)):
                skipped.append(dict(molecule_id=r.molecule_id, formula=f, reason='SMILES を rdkit が読めない'))
                continue
            if a.true_smiles and any(at2.GetSymbol() not in VOCAB for at2 in m.GetAtoms()):
                skipped.append(dict(molecule_id=r.molecule_id, formula=f, reason='語彙外の元素 (正解の構造)'))
                continue
            write_ms(os.path.join(sd, name + '.ms'), name, f, pmz, mzs, ints, r.adduct)
            rows.append(dict(dataset='p087', spec=name, ionization=r.adduct, formula=f, smiles=smi,
                             inchikey=name, instrument='Orbitrap', molecule_id=r.molecule_id, form_idx=j,
                             truth_smiles=r.truth_smiles, truth_key=r.truth_key))
    lb = pd.DataFrame(rows)
    assert len(lb) > 0, '件数 0 (集合の読み込みか式の解釈に失敗)'
    lb[['dataset', 'spec', 'ionization', 'formula', 'smiles', 'inchikey', 'instrument']].to_csv(
        os.path.join(dest, 'labels.tsv'), sep='\t', index=False)
    lb.to_parquet(os.path.join(dest, 'labels_meta.parquet'))
    # split: 全部 test。train/val は MSG の本物から少数 (分布の統計はファイルから読むので生成には影響しない)
    sp = pd.read_csv(os.path.join(MSG, 'split.tsv'), sep='\t', dtype=str); sp = sp[sp.name != 'name']
    aux_tr = list(sp.name[sp.split == 'train'].head(4)); aux_va = list(sp.name[sp.split == 'val'].head(4))
    msg_lb = pd.read_csv(os.path.join(MSG, 'labels.tsv'), sep='\t', dtype=str)
    aux = msg_lb[msg_lb.spec.isin(aux_tr + aux_va)]
    for s in aux_tr + aux_va:
        for sub, suf in (('spec_files', '.ms'), ('subformulae/default_subformulae', '.json')):
            src, dst = os.path.join(MSG, sub, s + suf), os.path.join(dest, sub, s + suf)
            if not os.path.islink(dst) and not os.path.exists(dst):
                os.symlink(src, dst)
    pd.concat([lb[['dataset', 'spec', 'ionization', 'formula', 'smiles', 'inchikey', 'instrument']], aux], ignore_index=True).to_csv(
        os.path.join(dest, 'labels.tsv'), sep='\t', index=False)
    pd.DataFrame(dict(name=list(lb.spec) + aux_tr + aux_va,
                      split=['test'] * len(lb) + ['train'] * len(aux_tr) + ['val'] * len(aux_va))
                 ).to_csv(os.path.join(dest, 'split.tsv'), sep='\t', index=False)
    for f in STATS:
        shutil.copy2(os.path.join(MSG, f), os.path.join(dest, f))
    # subformula の注釈 (repo のコードを、与えた式で)
    own = os.path.join(dest, 'labels_own.tsv')
    lb[['dataset', 'spec', 'ionization', 'formula', 'smiles', 'inchikey', 'instrument']].to_csv(own, sep='\t', index=False)
    cmd = [sys.executable, os.path.join(REPO, 'src/mist/subformulae/assign_subformulae.py'),
           '--spec-files', sd, '--labels-file', own, '--output-dir', fd,
           '--mass-diff-type', 'ppm', '--mass-diff-thresh', str(a.mass_diff_thresh),
           '--num-workers', str(a.workers)]
    env = dict(os.environ, PYTHONPATH=REPO + ':' + os.path.join(REPO, 'src'))
    r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, f'subformula の割り当てが失敗:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}'
    made = [f for f in os.listdir(fd) if f.endswith('.json')]
    n_own = sum(1 for f in made if f[:-5] in set(lb.spec))
    meta = dict(set=a.set, formula=a.formula, true_smiles=bool(a.true_smiles),
                dummy_order=a.dummy_order, dummy_plain=bool(a.dummy_plain), dummy_bonds=a.dummy_bonds, n_mol=int(lb.molecule_id.nunique()), n_spec=len(lb),
                n_subform_json=n_own, skipped=skipped[:50], n_skipped=len(skipped),
                mass_diff_thresh=a.mass_diff_thresh, dest=dest)
    assert n_own >= len(lb) * 0.9, f'subformula が作れた件数が少ない: {n_own}/{len(lb)}'
    json.dump(meta, open(os.path.join(a.dest, 'build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in meta.items() if k != 'skipped'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
