"""PROP-064 手元の再生 (記述): 攻めの本線に fraggap (PROP-060) と式をまたぐ GLACIER の 1 位入れ替え (PROP-062 N0F2) を
両方足した組み合わせ版を、060 単独・062 単独と並べて作る。触る分子が交わらないこと・順番 (fraggap → 062) で効き方が
変わらないことを確かめる。

4 arm: base (= 本線 p059) / fg (= 060) / xf (= 062) / fg+xf (= 064)。
  - base・fg の cell 19 出力 (stereo 除去前) は PROP-060 の再生 (`data/processed/p060/local/<panel>/p060_variants.parquet`) を読む
  - 062 のセルは提出 NB (`p062_make_nb.XF`) の文字列をそのまま exec。2 回目の GL (`gl_fuse.run_gl`) だけは GPU を回さず、
    PROP-062 の G0-1b の保存物 (`data/processed/p062/g01/<panel>/gl_work/gl_out.json` = 本線の上位 10 本を点付けし直したもの) を読み、
    この再生が組んだ候補集合と同じことを assert
  - stereo 除去は提出 NB のセルの文字列
  - identity control: base・fg = p060 の再生 (:post まで)、xf の 1 位の入れ替え = p062 G0-1b の N0F2 (動いた分子の数)
出力: data/processed/p064/local/<panel>/p064_variants.parquet・p064_meta.json
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=2 scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p064_parts.py --panel e180_400
"""
import argparse, copy, gc, json, os, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p062_make_nb import XF
from p060_parts import A, NB59, GL_OF, POST_PREFIX, one_cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True)
    a = ap.parse_args()
    import numpy as np, pandas as pd
    sys.path.insert(0, os.path.join(A, 'casmi26-v4b-models/code'))
    for d in ('casmi26-iceberg', 'casmi26-glacier'):
        sys.path.append(os.path.join(A, d))
    import fuse as ice_fuse, gl_fuse
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    out = os.path.join(ROOT, 'data/processed/p064/local', a.panel)
    os.makedirs(out, exist_ok=True)
    assert not os.path.exists(os.path.join(out, 'p064_variants.parquet')), f'{out} に出力が既にある'
    w60 = os.path.join(ROOT, 'data/processed/p060/local', a.panel)
    V60 = pd.read_parquet(os.path.join(w60, 'p060_variants.parquet'))
    m60 = json.load(open(os.path.join(w60, 'p060_parts_meta.json')))
    GL_SCORES = json.load(open(os.path.join(m60['_run']['src42'], 'gl_work/gl_out.json')))
    GL2 = json.load(open(os.path.join(ROOT, 'data/processed/p062/g01', a.panel, 'gl_work/gl_out.json')))
    te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', a.panel, 'test.parquet'))
    cells = [''.join(c['source']) for c in json.load(open(NB59))['cells'] if c['cell_type'] == 'code']
    post = one_cell(cells, POST_PREFIX)
    load_check = {}

    def fake_run_gl(pkg_dir, items, workdir='', **kw):   # 2 回目の GL = G0-1b の保存物 (候補集合が同じことを assert)
        mine = {it['mid']: set(it['cands']) for it in items}
        miss = [m for m in mine if m not in GL2]
        diff = [m for m in mine if m in GL2 and not mine[m] <= set(GL2[m])]
        load_check.setdefault('calls', []).append(dict(n_items=len(mine), n_missing=len(miss), n_cand_not_in_saved=len(diff)))
        assert not miss and not diff, f'2 回目の GL の候補が G0-1b の保存物に無い: missing {miss[:3]} diff {diff[:3]}'
        return {m: {c: GL2[m].get(c) for c in mine[m]} for m in mine}

    gl_mod = types.SimpleNamespace(**{k: getattr(gl_fuse, k) for k in dir(gl_fuse) if not k.startswith('__')})
    gl_mod.run_gl = fake_run_gl
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None))
    os.chdir(out)
    V, meta = [], {}
    for name, src_var, use_xf in (('base', 'base', False), ('fg', 'fg', False), ('xf', 'base', True), ('fg+xf', 'fg', True)):
        s = V60[V60.variant == src_var][['molecule_id', 'smiles']]
        s.to_csv('submission.csv', index=False)
        ns = dict(__name__='__main__', pd=pd, np=np, json=json, time=time, os=os, gc=gc, torch=torch_stub, te=te,
                  ice_fuse=ice_fuse, gl_fuse=gl_mod, GL_SCORES=copy.deepcopy(GL_SCORES), GL_PKG='-', ICE_PKG='-',
                  _Ch2=Chem, _CMF2=CalcMolFormula)
        exec(GL_OF, ns)
        if use_xf:
            exec(compile(XF, f'{name}:xf', 'exec'), ns)
            meta[name] = dict(P62=ns['P62'], moved=sorted(ns['P62_LISTS']))
        V += [(f'{name}:pre', str(m), str(x)) for m, x in zip(*pd.read_csv('submission.csv')[['molecule_id', 'smiles']].values.T)]
        exec(compile(post, f'{name}:post', 'exec'), ns)
        V += [(f'{name}:post', str(m), str(x)) for m, x in zip(*pd.read_csv('submission.csv')[['molecule_id', 'smiles']].values.T)]
        print(f'[p064 parts] {name}', json.dumps(meta.get(name, {}).get('P62', {})), flush=True)
    Vd = pd.DataFrame(V, columns=['variant', 'molecule_id', 'smiles'])
    S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in Vd.groupby('variant')}
    R60 = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V60.groupby('variant')}
    mids = sorted(S['base:post'])
    gl_mol = {m for m in mids if any(v is not None for v in (GL_SCORES.get(m) or {}).values())}
    ch = lambda x, y: {m for m in mids if S[x][m] != S[y][m]}
    fg_set, xf_set, comb_set = ch('fg:post', 'base:post'), ch('xf:post', 'base:post'), ch('fg+xf:post', 'base:post')
    meta['identity_control'] = dict(
        base_vs_p060=sum(S['base:post'][m] != R60['base:post'][m] for m in mids),
        fg_vs_p060=sum(S['fg:post'][m] != R60['fg:post'][m] for m in mids))
    meta['overlap'] = dict(
        n_mol=len(mids), n_gl_mol=len(gl_mol), n_changed_fg=len(fg_set), n_changed_xf=len(xf_set), n_changed_comb=len(comb_set),
        fg_and_xf=len(fg_set & xf_set), fg_in_gl_mol=len(fg_set & gl_mol), xf_outside_gl_mol=len(xf_set - gl_mol),
        # 組み合わせ = 分子ごとに 060 か 062 の出力と同じ (順番で効き方が変わらない)
        comb_ne_fg_on_fg_mols=sum(S['fg+xf:post'][m] != S['fg:post'][m] for m in fg_set),
        comb_ne_xf_on_xf_mols=sum(S['fg+xf:post'][m] != S['xf:post'][m] for m in xf_set),
        comb_ne_base_elsewhere=sum(S['fg+xf:post'][m] != S['base:post'][m] for m in set(mids) - fg_set - xf_set))
    meta['load_check'] = load_check
    print('[p064 parts]', json.dumps(dict(identity=meta['identity_control'], overlap=meta['overlap'])), flush=True)
    json.dump(meta, open('p064_meta.json', 'w'), indent=1, default=str)
    Vd.to_parquet('p064_variants.parquet', index=False)
    assert not any(meta['identity_control'].values()), meta['identity_control']


if __name__ == '__main__':
    main()
