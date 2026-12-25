"""PROP-060 手元の再生 (記述): 攻めの本線 (A+p4+q1q2+mf = casmi26-p059-src) の cell 19 に fraggap を足した +fg を作る。

重い段は全部省く (engine 1 も回さない): PROP-059 の再生の保存物から
  - cell 17 の list (= cell 19 の入力 v4): `p059_diag.parquet` の cands (dict.fromkeys(vs + es)) の先頭 n_v 本 (vs 内の重複なしを assert)
  - engine 2 の list: `eng_lists.json` (p042 の保存物の写し) / ICE・GL の点: p042 の `ice_out.json`・`gl_out.json` (p059 と同じ src)
を読み、提出 NB (casmi26-p059-src) の cell 19・stereo 除去セルの文字列をそのまま exec する。
  - 変種: base (= 本線の cell 19) / fg (cell 19 の前に p060_fg.fg_cell、cell 19 に C19_NEW・CNT_NEW)
  - identity control: base と base:post が p059 の再生の A+p4+q1q2+mf と :post に全分子で文字列一致 (不一致なら止める)
  - 健全性: 提出 NB の PROP-060 の健全性セルを fg に当てる (smoke)
  - 診断 (採点経路の外): 分子ごとに対象 (GL なし ∧ 有限の ICE なし)・frag の点の数・adduct の組・融合 list の同式群の大きさ
出力: <out>/{p060_variants,p060_diag}.parquet・p060_parts_meta.json (out は data/processed/p060/ の下に限る)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p060_parts.py \
         --p59 data/processed/p059/local/mb116 --panel mb116 --out data/processed/p060/local/mb116
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p042_parts import FAIL_MSG
from p060_fg import fg_cell, C19_OLD, C19_NEW, CNT_OLD, CNT_NEW, HEALTH as P60_HEALTH

A = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets')
NB59 = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p059-src/casmi26-p059.ipynb')
WK = 'kroot/kaggle/working'
C19_PREFIX = '# [PROP-042 置換: cell 19'
POST_PREFIX = '# [PROP-026 追加] 採点経路の唯一の改変 = stereo 除去の後処理'
GL_OF = '''def gl_of(m):
    g = GL_SCORES.get(str(m), {}) if isinstance(GL_SCORES, dict) else {}
    return g if isinstance(g, dict) and any(v is not None for v in g.values()) else {}
'''


def one_cell(cells, prefix):
    m = [c for c in cells if c.startswith(prefix)]
    assert len(m) == 1, (prefix, len(m))
    return m[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--p59', required=True, help='PROP-059 の再生の work dir')
    ap.add_argument('--panel', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-mol', type=int, default=0, help='試験用: 先頭 N 分子だけ (identity control も N 分子で)')
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    assert '/p060/' in out, 'out は data/processed/p060/ の下に限る'
    os.makedirs(out, exist_ok=True)
    assert not os.path.exists(os.path.join(out, 'p060_variants.parquet')), f'{out} に出力が既にある (やり直すなら dir ごと消す)'
    import numpy as np, pandas as pd
    sys.path.insert(0, os.path.join(A, 'casmi26-v4b-models/code'))
    for d in ('casmi26-iceberg', 'casmi26-glacier'):
        sys.path.append(os.path.join(A, d))
    from casmi import chem
    import fuse as ice_fuse, gl_fuse
    nb = json.load(open(NB59))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    assert sum(GL_OF in c for c in cells) == 1, 'gl_of の定義が提出 NB と違う'
    c19, post = one_cell(cells, C19_PREFIX), one_cell(cells, POST_PREFIX)
    assert c19.count(C19_OLD) == 1 and c19.count(CNT_OLD) == 1
    c19_fg = c19.replace(C19_OLD, C19_NEW).replace(CNT_OLD, CNT_NEW)
    fgc = fg_cell()
    assert fgc.count("'/kaggle/working") == 3
    fgc = fgc.replace("'/kaggle/working", "'" + out)          # frag_rescore.py の書き出し先だけ手元の dir に

    wk59 = os.path.join(os.path.abspath(a.p59), WK)
    meta59 = json.load(open(os.path.join(wk59, 'p059_parts_meta.json')))
    assert meta59['identity_control']['n_mismatch'] == 0
    src42 = meta59['_run']['src']
    D = pd.read_parquet(os.path.join(wk59, 'p059_diag.parquet'))
    V59 = pd.read_parquet(os.path.join(wk59, 'p059_variants.parquet'))
    ENG = json.load(open(os.path.join(wk59, 'eng_lists.json')))
    ICE_SCORES = json.load(open(os.path.join(src42, 'ice_work/ice_out.json')))
    GL_SCORES = json.load(open(os.path.join(src42, 'gl_work/gl_out.json')))
    te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', a.panel, 'test.parquet'))
    assert set(te.molecule_id.astype(str)) == set(D.molecule_id), 'panel の分子と p059 の再生の分子が違う'
    if a.max_mol:
        D = D.iloc[:a.max_mol]
        te = te[te.molecule_id.astype(str).isin(set(D.molecule_id))]
        V59 = V59[V59.molecule_id.isin(set(D.molecule_id))]
    # cell 17 の list の復元: cands = dict.fromkeys(vs + es) なので vs が重複なしなら先頭 n_v 本 = vs
    rows = []
    for r in D.itertuples():
        cs = [x for x in str(r.cands).split(';') if x] if r.cands else []
        vs = cs[:r.n_v]
        assert len(vs) == r.n_v, r.molecule_id
        rows.append((r.molecule_id, ';'.join(vs) if vs else 'CCO'))
    v4 = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
    os.chdir(out)
    ns0 = dict(__name__='__main__', pd=pd, np=np, json=json, time=time, os=os, sys=sys, T0=time.time(), chem=chem,
               ice_fuse=ice_fuse, gl_fuse=gl_fuse, ICE_LAM=1.0, GL_LAM=1.0, te=te, _sig='p060-local')
    exec(GL_OF, ns0)
    T, V, meta = {}, [], {}

    def run_variant(name, codes):
        ns = dict(ns0, ENG=json.loads(json.dumps(ENG)), ICE_SCORES=json.loads(json.dumps(ICE_SCORES)),
                  GL_SCORES=json.loads(json.dumps(GL_SCORES)))
        exec(GL_OF, ns)
        v4.to_csv('submission.csv', index=False)
        t = time.time()
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            for tag, code in codes:
                exec(compile(code, f'{name}:{tag}', 'exec'), ns)
        T[name] = round(time.time() - t, 1)
        log = buf.getvalue()
        print(f'[p060 parts] {name}: {T[name]}s', '\n'.join(x for x in log.splitlines() if 'FRAG' in x or 'fused' in x)[-2000:], flush=True)
        s = pd.read_csv('submission.csv')
        V.extend((name, str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles))
        meta[name] = dict(n_fail=log.count(FAIL_MSG), changed=int(ns.get('changed', -1)), n_ice=int(ns.get('n_ice', -1)),
                          n_fg_reordered=int(ns.get('N_FG_REORDERED', -1)), n_frag_gap=len(ns.get('FRAG_GAP', {})),
                          frag_failed='FRAG FAILED' in log)
        assert meta[name]['n_fail'] == 0, f'{name}: cell 19 の except が {meta[name]["n_fail"]} 回'
        if name == 'fg':
            exec(compile(P60_HEALTH, 'p060_health', 'exec'), ns)
            meta['p060_health'] = json.load(open('p060_health.json'))
        exec(compile(post, f'{name}:post', 'exec'), ns)
        s = pd.read_csv('submission.csv')
        V.extend((f'{name}:post', str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles))
        return ns

    run_variant('base', [('c19', c19)])
    ns = run_variant('fg', [('fg_cell', fgc), ('c19', c19_fg)])
    assert not meta['fg']['frag_failed'] and meta['fg']['n_frag_gap'] > 0 or meta['p060_health']['n_eligible'] == 0, meta['fg']
    Vd = pd.DataFrame(V, columns=['variant', 'molecule_id', 'smiles'])
    # identity control: base = p059 の A+p4+q1q2+mf
    ic = {}
    for mine, ref in (('base', 'A+p4+q1q2+mf'), ('base:post', 'A+p4+q1q2+mf:post')):
        r = dict(zip(*V59[V59.variant == ref][['molecule_id', 'smiles']].values.T))
        m = dict(zip(*Vd[Vd.variant == mine][['molecule_id', 'smiles']].values.T))
        ic[mine] = dict(n_ref=len(r), n_mine=len(m), n_mismatch=sum(1 for k in r if m.get(k) != r[k]))
    meta['identity_control'] = ic
    print('[p060 parts] identity control', ic, flush=True)
    # 診断 (採点経路の外)
    FG = ns['FRAG_GAP']
    ad = te.groupby(te.molecule_id.astype(str)).adduct.apply(lambda s: '|'.join(sorted(set(s))))
    fin = {k: dict(zip(*Vd[Vd.variant == k][['molecule_id', 'smiles']].values.T)) for k in ('base', 'fg')}
    diag = []
    for mid in v4.molecule_id.astype(str):
        e = ENG.get(mid) or {}
        ice = ICE_SCORES.get(mid, {}) if isinstance(ICE_SCORES, dict) else {}
        gl = ns['gl_of'](mid)
        tgt = bool(e.get('smiles')) and not gl and not any(v is not None for v in ice.values())
        b = fin['base'][mid].split(';')
        forms = [ns['_form2'](x) for x in b]
        grp = pd.Series(forms).value_counts()
        diag.append(dict(molecule_id=mid, adducts=ad.get(mid, ''), has_eng=bool(e.get('smiles')), has_gl=bool(gl),
                         ice_finite=any(v is not None for v in ice.values()), ice_dict=bool(ice), target=tgt,
                         n_frag=len(FG.get(mid, {})), n_frag_pos=sum(v > 0 for v in FG.get(mid, {}).values()),
                         base25_max_formula_group=int(grp.max()) if len(grp) else 0,
                         base25_n_in_groups=int(grp[grp >= 2].sum()) if len(grp) else 0,
                         changed=fin['base'][mid] != fin['fg'][mid], top1_changed=b[:1] != fin['fg'][mid].split(';')[:1]))
    import rdkit
    meta['_run'] = dict(timing=T, p59=wk59, src42=src42, panel=a.panel, n_mol=len(v4), rdkit_main=rdkit.__version__)
    pd.DataFrame(diag).to_parquet('p060_diag.parquet', index=False)
    json.dump(meta, open('p060_parts_meta.json', 'w'), indent=1, default=str)
    Vd.to_parquet('p060_variants.parquet', index=False)
    bad = {k: v for k, v in ic.items() if v['n_mismatch']}
    assert not bad, f'identity control 不一致 {bad} (再生は invalid)'
    Dd = pd.DataFrame(diag)
    print('[p060 parts] DONE', json.dumps(dict(n_mol=len(Dd), n_target=int(Dd.target.sum()), n_changed=int(Dd.changed.sum()),
                                              n_top1_changed=int(Dd.top1_changed.sum()), health=meta.get('p060_health'))), flush=True)


if __name__ == '__main__':
    main()
