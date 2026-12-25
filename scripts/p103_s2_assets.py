"""PROP-103 段 2: engine 1 (p100_rows.py) に渡す資産の木 (casmi26-p071-assets の写し) を作る。I0 = v2、P1 = v1。

元の資産 `data/processed/kaggle_assets/casmi26-p071-assets` の各 entry を symlink し、pool に揃った表だけ自前の builder の出力
(`data/processed/p103/s2/tables_{v2,v1,train}`、gate 0-b 通過) に差し替える:
  casmi26-v2-pool/{pool_meta.parquet,pool_fp.npy,pool_frag_mass.npy,pool_frag_off.npy,fp_bits.npy} ← tables_<w>/pool
  casmi26-v2-pool/{train_structs.parquet,train_fp_sel.npy}                                       ← tables_train/pool
  casmi26-v4b-models/code/fe_v4/res/analog_struct/pool_* ← tables_<w>/res/analog_struct、train_* ← tables_train/res/analog_struct
  casmi26-v4b-models/code/fe_v4/res/frag2/*              ← tables_<w>/res/frag2
  casmi26-v4b-models/code/fe_v4/res/fragnet/rec_*        ← tables_<w>/res/fragnet (countsA・featB・sets・stageA・stageB は元のまま = base の engine と同じ)
  casmi26-v4b-models/code/fe_v4/res/derivation/*         ← 元のまま (P1 は PROP-102 の v2 のまま、§2 isolation)。
                                                           v1d (P2) だけ prior_tables.pkl を p102tables_v1/jh (pool_v1 で作り直した表、I9) に
  casmi26-pubchem-popularity-prior/{pool_lsid,pool_lpmid}.npy ← v1 だけ tables_v1/pop (2 回目の pass)。I0 は元のまま (司令の引き継ぎ)
  casmi26-v4b-models/MANIFEST.json ← 差し替えたファイルの sha256 だけ書き換えた写し (NB の cell 1 が全 64 本を照合する)
fe_v4 の fams は RES を abspath (realpath でない) で引くので、res の dir だけ実体の dir にすれば足りる。
出力: data/processed/p103/s2/assets_<w>/casmi26-p071-assets/、evidence experiments/evidence/p103-s2/assets_<w>.json (差し替えの一覧・sha)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s2_assets.py --which v2
"""
import argparse, hashlib, json, os, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent; WT = HERE.parent
MAIN = (WT / 'data').resolve()
SRC = (MAIN / 'processed/kaggle_assets/casmi26-p071-assets').resolve()
S2 = MAIN / 'processed/p103/s2'
EV = WT / 'experiments/evidence/p103-s2'
POOL_W = ['pool_meta.parquet', 'pool_fp.npy', 'pool_frag_mass.npy', 'pool_frag_off.npy', 'fp_bits.npy']
POOL_T = ['train_structs.parquet', 'train_fp_sel.npy']
FN_REC = ['rec_aoff.npy', 'rec_atom.npy', 'rec_boff.npy', 'rec_bond.npy', 'rec_ok.npy']


def sha256(p, n=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()


def mirror(src: Path, dst: Path, real=()):
    """dst を実体の dir にし、src の entry を全部 symlink (real に挙げた名前は呼び出し側で中身を作る)"""
    dst.mkdir(parents=True, exist_ok=False)
    for e in sorted(os.listdir(src)):
        if e in real or e == '__pycache__':
            continue
        os.symlink((src / e).resolve(), dst / e)


def link(dst: Path, src: Path, rep: dict, rel: str):
    src = src.resolve()
    assert src.is_file(), src
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)
    rep[rel] = str(src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', required=True, choices=['v2', 'v1', 'v1d'])
    a = ap.parse_args()
    w = a.which
    TW, TT = S2 / f"tables_{'v1' if w == 'v1d' else w}", S2 / 'tables_train'
    root = S2 / f'assets_{w}'
    tmp = S2 / f'assets_{w}.tmp'
    if tmp.exists():
        shutil.rmtree(tmp)
    A = tmp / 'casmi26-p071-assets'
    tmp.mkdir(parents=True)
    rep = {}
    mirror(SRC, A, real=('casmi26-v2-pool', 'casmi26-v4b-models', 'casmi26-pubchem-popularity-prior'))
    # pool
    mirror(SRC / 'casmi26-v2-pool', A / 'casmi26-v2-pool')
    for f in POOL_W:
        link(A / 'casmi26-v2-pool' / f, TW / 'pool' / f, rep, f'casmi26-v2-pool/{f}')
    for f in POOL_T:
        link(A / 'casmi26-v2-pool' / f, TT / 'pool' / f, rep, f'casmi26-v2-pool/{f}')
    assert sorted(os.listdir(A / 'casmi26-v2-pool')) == sorted(POOL_W + POOL_T), os.listdir(A / 'casmi26-v2-pool')
    # 知名度
    mirror(SRC / 'casmi26-pubchem-popularity-prior', A / 'casmi26-pubchem-popularity-prior')
    if w in ('v1', 'v1d'):
        for f in ('pool_lsid.npy', 'pool_lpmid.npy'):
            link(A / 'casmi26-pubchem-popularity-prior' / f, TW / 'pop' / f, rep, f'casmi26-pubchem-popularity-prior/{f}')
    # v4b の res
    V = SRC / 'casmi26-v4b-models'
    mirror(V, A / 'casmi26-v4b-models', real=('code', 'MANIFEST.json'))
    mirror(V / 'code', A / 'casmi26-v4b-models/code', real=('fe_v4',))
    mirror(V / 'code/fe_v4', A / 'casmi26-v4b-models/code/fe_v4', real=('res',))
    R0, R = V / 'code/fe_v4/res', A / 'casmi26-v4b-models/code/fe_v4/res'
    R.mkdir()
    for d in ('analog_struct', 'frag2', 'fragnet', 'derivation'):
        mirror(R0 / d, R / d)
    for f in os.listdir(R0 / 'analog_struct'):
        src = (TW if f.startswith('pool_') else TT) / 'res/analog_struct' / f
        link(R / 'analog_struct' / f, src, rep, f'code/fe_v4/res/analog_struct/{f}')
    for f in os.listdir(R0 / 'frag2'):
        link(R / 'frag2' / f, TW / 'res/frag2' / f, rep, f'code/fe_v4/res/frag2/{f}')
    for f in FN_REC:
        link(R / 'fragnet' / f, TW / 'res/fragnet' / f, rep, f'code/fe_v4/res/fragnet/{f}')
    if w == 'v1d':   # P2: derivation の表を pool_v1 で作り直した jh 版に (engine が生成の記録 derlog から 7 列を作るので engine の再走で効く)
        # parity_fixture は engine の self_test が読む (表に依る値) → 同じ 200 件を新しい表で計算し直した写し (p103_s2_derfix.py)
        for f in ('prior_tables.pkl', 'parity_fixture.pkl'):
            link(R / 'derivation' / f, S2 / 'p102tables_v1/jh/res/derivation' / f, rep, f'code/fe_v4/res/derivation/{f}')
    # MANIFEST (差し替えたファイルの sha だけ書き換え)
    man = json.load(open(V / 'MANIFEST.json'))
    changed = {}
    for rel in list(man['files']):
        if rel in rep:
            h = sha256(rep[rel])
            if h != man['files'][rel]:
                changed[rel] = dict(old=man['files'][rel], new=h)
            man['files'][rel] = h
    assert set(k for k in rep if k.startswith('code/')) <= set(man['files']), set(k for k in rep if k.startswith('code/')) - set(man['files'])
    man['p103_note'] = f'PROP-103 段 2 assets_{w}: res の pool 表を自前の builder の出力に差し替え (sha を書き換え)'
    json.dump(man, open(A / 'casmi26-v4b-models/MANIFEST.json', 'w'), indent=1)
    # 確認: 木の全ファイルが MANIFEST と一致
    bad = [rel for rel, h in man['files'].items() if not isinstance(h, str) or sha256(A / 'casmi26-v4b-models' / rel) != h]
    assert not bad, bad
    pool_sha = {f: sha256(A / 'casmi26-v2-pool' / f) for f in POOL_W + POOL_T}
    if root.exists():
        shutil.rmtree(root)
    os.replace(tmp, root)
    EV.mkdir(parents=True, exist_ok=True)
    out = dict(which=w, root=str(root / 'casmi26-p071-assets'), replaced=rep, n_replaced=len(rep), manifest_changed=changed,
               n_manifest_changed=len(changed), pool_sha256=pool_sha)
    json.dump(out, open(EV / f'assets_{w}.json', 'w'), indent=1, ensure_ascii=False)
    print(f'[p103 assets] {w}: 差し替え {len(rep)} 本、MANIFEST の sha が変わった {len(changed)} 本 → {root}', flush=True)


if __name__ == '__main__':
    main()
