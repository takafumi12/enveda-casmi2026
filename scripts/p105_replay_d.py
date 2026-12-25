"""PROP-105 線 D: δ′4 の提出 NB の下流を CPU で再生し、融合の ALPHA の腕を作る (.venv_fwd、rdkit 2025.3.6)。規則 experiments/evidence/p105-rule/rules.json。
scripts/p104_replay.py の run_arm をそのまま使い (セル = δ′4 の NB、alpha<v> の腕は c19 の 'ALPHA, KRR = 0.6, 3.0' の置き換え)、次を足す:
  - capture の root を引数に (段 0 = PROP-104 の T0、段 1 = 本 PROP の NB run)。BASE は --base-cell10 (T0 は inject した psmoke の cell 10、段 1 は capture の cell 10)
  - 2 回目の GL (cell 26 の GL2) = capture の GL2_SCORES ∪ add (--gl2add の json)。点が無い候補を腕ごとに need.json に記録 (= live の NB がその腕で点を付ける候補)
  - cell 12 の GL・ICE の miss の数が腕と base で同じことを assert (rules.json の add.rule: 同じなら live の NB と同じ欠測で add しない)
  - identity: base の post = その root の submission.csv (文字列、全分子)
  - 止めの線: add の後の GL2 欠測の分子の数が base + 5 を超えた腕があれば exit 3 (出力は書いてから)
出力: data/processed/p105/replay_d/<name>/{variants.parquet, meta.json, need.json, exec_<arm>.log}
usage: CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p105_replay_d.py --panel e180_400 --name e180_400_r0 \\
         --arms base,alpha0.2,alpha0.3,alpha0.4,alpha0.5 [--mids pep_free] [--gl2add data/processed/p105/add/d_e180_400/gl2_out.json]
"""
import argparse, json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p104_replay as P  # noqa: E402

OUT = os.path.join(MAIN, 'processed/p105/replay_d')


class Rec(dict):
    """GL2 の 1 分子の dict。`c in d` で無い候補を記録する (空でも真 = fake_run_gl の `or {}` で置き換わらない)"""
    def __init__(self, m, d, need):
        super().__init__(d); self.m = m; self.need = need

    def __bool__(self):
        return True

    def __contains__(self, c):
        r = dict.__contains__(self, c)
        if not r:
            self.need.setdefault(self.m, set()).add(c)
        return r


class GL2Rec:
    def __init__(self, D, need):
        self.D, self.need = D, need

    def get(self, m, default=None):
        return Rec(m, self.D.get(m) or {}, self.need)


def main():
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p071_replay as R
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True, help='capture の root の下の dir 名 (= p033/panels の panel 名か jnp_c1)')
    ap.add_argument('--name', required=True)
    ap.add_argument('--root', default=os.path.join(MAIN, 'processed/p104/t0'))
    ap.add_argument('--base-cell10', default='', help='BASE の pkl。既定 = p103/s3/psmoke/<panel>/capture/cell10.pkl (T0 が inject)')
    ap.add_argument('--comp', default='', help='test.parquet の dir。既定 = p033/panels/<panel>')
    ap.add_argument('--arms', default='base,alpha0.2,alpha0.3,alpha0.4,alpha0.5')
    ap.add_argument('--mids', default='')
    ap.add_argument('--gl2add', action='append', default=[])
    a = ap.parse_args()
    # run_arm が os.chdir(od) するので、相対 path は先に絶対にする (p105-s1 の r0 が p086_agree.json を見失った)
    a.root = os.path.abspath(a.root)
    a.base_cell10 = os.path.abspath(a.base_cell10) if a.base_cell10 else ''
    a.comp = os.path.abspath(a.comp) if a.comp else ''
    a.gl2add = [os.path.abspath(x) for x in a.gl2add]
    P.T0 = a.root
    panel, arms = a.panel, a.arms.split(',')
    assert arms[0] == 'base', '先頭は base (miss の比較の基準)'
    od = os.path.join(OUT, a.name)
    os.makedirs(od, exist_ok=True)
    assert not os.path.exists(os.path.join(od, 'variants.parquet')), f'{od} に出力が既にある'
    raw = json.load(open(P.NB))
    cells = [''.join(c['source']) for c in raw['cells'] if c['cell_type'] == 'code']
    chem, ice_fuse, gl_fuse = R._mods()
    C = P.cap(panel, 12)
    NS0 = {k: v for k, v in C.items() if not isinstance(v, (P._Stub, types.ModuleType))}
    kw = os.path.join(a.root, panel, 'kroot/kaggle/working')
    b10 = a.base_cell10 or os.path.join(MAIN, 'processed/p103/s3/psmoke', panel, 'capture/cell10.pkl')
    with open(b10, 'rb') as f:
        NS0['BASE'] = P._U(f).load()['names']['BASE']
    NS0['ENG'] = json.load(open(os.path.join(kw, 'eng_lists.json')))
    NS0['PC'] = json.load(open(os.path.join(kw, 'pc_lists.json')))
    comp = a.comp or os.path.join(MAIN, 'processed/p033/panels', panel)
    te = pd.read_parquet(os.path.join(comp, 'test.parquet'))
    te['molecule_id'] = te.molecule_id.astype(str)
    if a.mids == 'pep_free':
        I6 = pd.read_parquet(os.path.join(MAIN, 'processed/p103/s3/i6_per_molecule.parquet'))
        keep = set(I6[(I6.panel == panel) & ~I6.pep.astype(bool)].molecule_id.astype(str))
        assert panel == 'mb116' and len(keep) == 32, (panel, len(keep))
        te = te[te.molecule_id.isin(keep)].reset_index(drop=True)
        NS0['BASE'] = {m: v for m, v in NS0['BASE'].items() if str(m) in keep}
        assert len(NS0['BASE']) == 32 and te.molecule_id.nunique() == 32
    elif a.mids:
        raise SystemExit(f'--mids {a.mids} は未対応')
    NS0['te'] = te
    NS0.update(LIB_TAU=0.9, REL_TH=653.0493, TOPN=60, ICE_LAM=1.0, ICE_BUDGET=5400, ICE_PC=True,
               SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20], COMP=os.path.join(od, 'comp'), MAN={'families': None}, n_err=0)
    os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
    pd.DataFrame({'molecule_id': list(dict.fromkeys(te.molecule_id)), 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
    assert NS0['BASE'] and NS0['ENG'] and NS0['PC'] and NS0.get('GL_SCORES') is not None, '入力が無い'

    def _form(x):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(x))
        except Exception:
            return x
    n_pf = 0
    for m, p in NS0['PC'].items():
        if p and p.get('pc') and m in NS0['BASE'] and NS0['BASE'][m][2] < NS0['LIB_TAU']:
            p['pc_form'] = [_form(x) for x in p['pc']]; n_pf += 1
    assert n_pf > 0, 'pc_form を足した分子が 0 (配線)'
    NS0.update(ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0), gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
    GL2 = {k: dict(v) for k, v in (P.cap(panel, 26).get('GL2_SCORES') or {}).items()}
    n_cap = sum(len(v) for v in GL2.values())
    n_add = 0
    for p in a.gl2add:
        for m, d in json.load(open(p)).items():
            tg = GL2.setdefault(m, {})
            for c, v in d.items():
                if c not in tg:
                    tg[c] = v; n_add += 1
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None))
    NS0.update(np=__import__('numpy'), math=__import__('math'), pd=pd, json=json, os=os, sys=sys, gc=__import__('gc'), time=__import__('time'), chem=chem, ice_fuse=ice_fuse,
               gl_fuse=gl_fuse, torch=torch_stub, _Ch2=Chem, _CMF2=CalcMolFormula, IS_RERUN=True, _sig='p105-replay', dev='cpu')
    for k in ('te', 'ICE_SCORES', 'GL_SCORES', 'REL_TH', 'LIB_TAU', 'TOPN', 'GL_LAM', 'SLOTS_AGG'):
        assert k in NS0, f'capture に {k} が無い'
    mids = list(dict.fromkeys(NS0['te'].molecule_id.astype(str)))
    sub = pd.read_csv(os.path.join(kw, 'submission.csv'))
    SUB = dict(zip(sub.molecule_id.astype(str), sub.smiles.astype(str)))
    MI, allrows, metas, NEED = {}, [], {}, {}
    for arm in arms:
        need = {}
        rows, meta = P.run_arm(panel, arm, cells, NS0, GL2Rec(GL2, need), mids, od, MI)
        Pst = {m: x for _, st, m, x in rows if st == 'post'}
        meta['post_str_diff_vs_sub'] = sum(Pst[m] != SUB[m] for m in mids)
        meta['gl2_need_mol'] = len(need); meta['gl2_need_cand'] = sum(len(v) for v in need.values())
        NEED[arm] = {m: sorted(v) for m, v in need.items()}
        metas[arm] = meta
        allrows += rows
        print(f'[p105 replay_d] {a.name} {arm}', json.dumps(meta, ensure_ascii=False, default=str), flush=True)
    pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'variants.parquet'), index=False)
    json.dump(NEED, open(os.path.join(od, 'need.json'), 'w'))
    b = metas['base']
    chk = dict(identity=b['post_str_diff_vs_sub'] == 0,
               miss_same={arm: mt['miss'] == b['miss'] for arm, mt in metas.items()},
               gl2_stop={arm: mt['gl2_need_mol'] > b['gl2_need_mol'] + 5 for arm, mt in metas.items()})
    json.dump(dict(panel=panel, name=a.name, root=a.root, n_mol=len(mids), gl2_cap_cand=n_cap, gl2_add_cand=n_add, gl2add=a.gl2add,
                   check=chk, arms=metas), open(os.path.join(od, 'meta.json'), 'w'), indent=1, default=str)
    print(f'[p105 replay_d] {a.name} CHECK {json.dumps(chk)}', flush=True)
    assert chk['identity'], f'identity: base の post が submission.csv と {b["post_str_diff_vs_sub"]} 分子で違う'
    assert all(chk['miss_same'].values()), f'cell 12 の GL・ICE の miss が腕で違う (rules の add.rule の前提が崩れる): {chk["miss_same"]}'
    if any(chk['gl2_stop'].values()):
        print(f'[p105 replay_d] STOP {a.name}: GL2 の欠測の分子が base + 5 を超える腕 {chk["gl2_stop"]}', flush=True)
        raise SystemExit(3)
    print(f'[p105 replay_d] {a.name} ALL DONE', flush=True)


if __name__ == '__main__':
    main()
