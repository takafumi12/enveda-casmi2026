"""PROP-135 段 1 の前段 (.venv、CPU 軽): C_a を OOF つきで作り直すための出力先を作る。

  data/processed/p135/fit/ に 133 の train.parquet・lanes_ymk.pkl・arms/A_prime・arms/D_r3 を symlink (main の実体を resolve して張る)、
  arms.pkl = 133 の arms.pkl から C_a・A_prime・D_r3 を写し C_a だけ oof=True に替えた 3 腕。
  記録: experiments/evidence/p135-s1/inputs.json (張った物の sha・腕の照合・封印 I6)

usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p135/prep.py
"""
import hashlib, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from pathlib import Path  # noqa: E402

SRC = Path(os.path.join(ROOT, 'data/processed/p133/fit')).resolve()
OUT = Path(os.path.join(ROOT, 'data/processed/p135/fit')).resolve()
EV = os.path.join(ROOT, 'experiments/evidence/p135-s1')
EXP_BY_KIND = {'H': 1137, 'c2a': 2885, 'c2b': 1190}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def link(src, dst):
    src = Path(src).resolve()
    assert src.exists(), src
    if os.path.islink(dst):
        assert Path(dst).resolve() == src, (dst, '既に別の先へ張られている')
        return
    assert not os.path.exists(dst), (dst, '実体がある (上書きしない)')
    os.symlink(src, dst)


def main():
    import pandas as pd
    os.makedirs(OUT / 'arms', exist_ok=True); os.makedirs(EV, exist_ok=True)
    rep = dict(prop='PROP-135', stage='段 1 前段: 出力先と入力の symlink・腕の写し', src=str(SRC), out=str(OUT), links={}, sha={})
    for f in ('train.parquet', 'lanes_ymk.pkl'):
        link(SRC / f, OUT / f)
    for a in ('A_prime', 'D_r3'):
        link(SRC / 'arms' / a, OUT / 'arms' / a)
    for p in sorted(OUT.rglob('*')):
        if p.is_file():
            rel = str(p.relative_to(OUT))
            if rel == 'arms.pkl':
                continue
            rep['sha'][rel] = sha_file(p)
    rep['links'] = {str(p.relative_to(OUT)): str(p.resolve()) for p in [OUT / 'train.parquet', OUT / 'lanes_ymk.pkl',
                                                                       OUT / 'arms' / 'A_prime', OUT / 'arms' / 'D_r3']}
    # ---- 腕の写し
    A = pickle.load(open(SRC / 'arms.pkl', 'rb'))
    new = {}
    for a in ('C_a', 'A_prime', 'D_r3'):
        d = dict(A[a]); new[a] = d
    sig133 = {k: v for k, v in A['C_a'].items() if k != 'oof'}
    assert A['C_a']['oof'] is False
    new['C_a']['oof'] = True
    rep['C_a'] = dict(qids_sha_133=sha_obj(list(A['C_a']['qids'])), qids_sha_135=sha_obj(list(new['C_a']['qids'])),
                      wq_sha_133=sha_obj(A['C_a']['wq']), wq_sha_135=sha_obj(new['C_a']['wq']),
                      other_fields_equal=({k: v for k, v in new['C_a'].items() if k != 'oof'} == sig133))
    assert rep['C_a']['qids_sha_133'] == rep['C_a']['qids_sha_135'] and rep['C_a']['wq_sha_133'] == rep['C_a']['wq_sha_135']
    assert rep['C_a']['other_fields_equal']
    TT = pd.read_parquet(OUT / 'train.parquet', columns=['qid', 'kind', 'layer', 'molecule_id', 'key', 'mkey', 'y_mk'])
    q = TT[TT.qid.isin(set(new['C_a']['qids']))].drop_duplicates('qid')
    bk = {k: int(v) for k, v in q.kind.value_counts().items()}
    assert bk == EXP_BY_KIND, bk
    r133 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p133-s2/arms/C_a.json')))
    assert r133['summary']['by_kind'] == bk
    rep['C_a'].update(by_kind=bk, by_layer={k: int(v) for k, v in q.layer.value_counts().items()}, n_q=int(len(q)))
    # A′・D_r3 は 133 の腕と同じ定義 (学び直さない)
    for a in ('A_prime', 'D_r3'):
        assert sha_obj(new[a]) == sha_obj(A[a])
    pickle.dump(new, open(OUT / 'arms.pkl', 'wb'))
    rep['sha']['arms.pkl'] = sha_file(OUT / 'arms.pkl')
    # ---- I6 封印: C_a の HOLDX の問いの正例の key で assert_sealed_queries を掛け直す (守り 3 つは 133 の prep の hx の集合の部分集合で確認)
    import casmi.roles as CR
    hx = TT[TT.qid.isin(set(new['C_a']['qids'])) & (TT.kind != 'H') & TT.y_mk.astype(bool)]
    # 133 の prep と同じ入口: HOLDX の正解の表 (hx/panel/truth.parquet) の key と SMILES を C_a の HOLDX の分子に絞って掛ける
    trx = pd.read_parquet(os.path.join(ROOT, 'data/processed/p133/hx/panel/truth.parquet'))
    tq = trx.assign(molecule_id=trx.molecule_id.astype(str))
    tq = tq[tq.molecule_id.isin(set(hx.molecule_id.astype(str)))]
    assert tq.molecule_id.nunique() == hx.molecule_id.astype(str).nunique(), '正解の表に居ない C_a の HOLDX の分子'
    seal = CR.assert_sealed_queries(list(tq.key), where='p135 C_a の HOLDX の問い', smiles=dict(zip(tq.key, tq.smiles)))
    prep133 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p133-s2/prep.json')))
    hx_mols = set(hx.molecule_id.astype(str))
    rep['I6'] = dict(seal=seal, n_hx_q=int(hx.qid.nunique()), n_hx_mol=len(hx_mols),
                     guard_check='133 の prep の seal_guard (hx 9,276 問い・守り 2,784 構造で key 一致 0・Tc ≥ 0.85 が 0) の部分集合',
                     prep133_seal_guard=prep133['seal_guard'],
                     subset_of_133_hx=bool(set(hx.qid) <= set(TT[TT.kind != 'H'].qid)), ok=True)
    assert prep133['seal_guard']['key_hits'] == 0 and prep133['seal_guard']['tc_hits'] == 0
    json.dump(rep, open(os.path.join(EV, 'inputs.json'), 'w'), indent=1, ensure_ascii=False)
    print('inputs.json を書いた', rep['C_a'], rep['I6']['seal'])


if __name__ == '__main__':
    main()
