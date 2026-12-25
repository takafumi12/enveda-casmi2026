"""PROP-097 段 0 の再生 (.venv_fwd、rdkit 2025.3.6)。規則 experiments/evidence/p097-prereg/rules.json (sha256 eec1a582…)。

提出物そのものの文字列で再生する (段 1 の parity を兼ねる): p086_s1_smoke.py と同じく、NB のセルを P79.run_arm に当てる
(cell 22 の位置に cell 22 + 23 + 24 + 合意の健全性を、hidden の分岐 IS_RERUN True)。入力は p084 の土台 (scripts/p097_gl.inputs)。
  none : 本線 casmi26-p086-src のセル
  B    : casmi26-p097-src のセル (N1_SCOPE97 = 'ice'、提出)。cell 29 の後に [p097] 健全性セルも続けて exec
  A    : 同じで N1_SCOPE97 = 'all' (記述)
  D    : A の proxy GL を c15 の後 (fraggap のセルの頭) で足す = 最終だけ (記述)
N1 の proxy GL = scripts/p097_gl.py の出力 (NB の /kaggle/working/n1_work/n1_gl_raw.json を差し替え)。
identity (1) none = data/processed/p086/replay_p084 の P+ (全段・全分子) / (2) B = none (N1-ice 0) / (3) A で N1 でない分子 = none。
出力: data/processed/p097/replay/<panel>/{p097_variants.parquet, p097_meta.json, exec_*.log}
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p097_replay.py --panel e180_400
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
NB86 = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p086-src/casmi26-p086.ipynb')
NB97 = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p097-src/casmi26-p097.ipynb')
OUT = os.path.join(MAIN, 'processed/p097/replay')
AG_NB = '/kaggle/working/p086_agree.json'
RAW_NB = '/kaggle/working/n1_work/n1_gl_raw.json'
UPD = "GL_SCORES.update({_m: N1_ALL97[_m] for _m in N1_GL_MIDS})\n"


def code_cells(path):
    nb = json.load(open(path))
    return [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']


def compose(cells, panel, raw, health97):
    import p076_funnel as F
    ag = os.path.join(MAIN, 'processed/p086/e2p84/e2k25', panel, 'p086_agree.json')
    assert os.path.exists(ag), ag
    cells = [c.replace(AG_NB, ag).replace(RAW_NB, raw) for c in cells]
    i22, i23 = F.one(cells, '# [PROP-033 置換 A+p4'), F.one(cells, '# [PROP-033 追加] arm A+p4')
    i24, ih = F.one(cells, '# [PROP-070 追加] 昇格の条件 rel > 150 の健全性'), F.one(cells, '# [PROP-086 追加] engine 2 の合意')
    assert (i23, i24, ih) == (i22 + 1, i22 + 2, i22 + 3)
    cells[i22] = cells[i22] + '\n' + cells[i23] + '\n' + cells[i24] + '\n' + cells[ih]
    if health97:
        # cell 29 (= run_arm の c19) の GL_LAM の数は run_arm が assert するので、健全性は次に走る XF のセルの末尾に足す
        ixf, i97 = F.one(cells, '# [PROP-062 追加 (採点経路)]'), F.one(cells, '# [PROP-097 追加] N1 challenger の健全性')
        cells[ixf] = cells[ixf] + '\n' + cells[i97]
    return cells


def main():
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p076_funnel as F
    import p079_replay as P79
    from p097_gl import inputs
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', action='append', required=True)
    a = ap.parse_args()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    c86, c97 = code_cells(NB86), code_cells(NB97)
    assert sum("N1_SCOPE97 = 'ice'" in c for c in c97) == 1
    for panel in a.panel:
        t0 = time.time()
        od = os.path.join(OUT, panel)
        assert not os.path.exists(os.path.join(od, 'p097_variants.parquet')), f'{od} に出力が既にある'
        os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
        raw = os.path.join(MAIN, 'processed/p097/n1gl', panel, 'n1_gl_raw.json')
        D = json.load(open(raw))
        assert D['health'].startswith('N1 OK') or not D['mids'], D['health']
        I = inputs(panel, workers)
        mids = I['mids']
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
        V = pd.read_parquet(os.path.join(MAIN, 'processed/p086/replay_p084', panel, 'p086_variants.parquet'))
        V = V[V.arm == 'P+']
        R0 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V.groupby('variant')}
        arms = {'none': compose(c86, panel, raw, False), 'B': compose(c97, panel, raw, True)}
        cA = [c.replace("N1_SCOPE97 = 'ice'", "N1_SCOPE97 = 'all'") for c in arms['B']]
        arms['A'] = cA
        i15, ifg = F.one(cA, '# --- CLAW FIX'), F.one(cA, '# [PROP-060 追加: fraggap')
        cD = list(cA)
        assert cD[i15].count(UPD) == 1
        cD[i15] = cD[i15].replace(UPD, "pass   # [p097 腕 D] c15 では足さない\n")
        _h, _r = cD[ifg].split('\n', 1)        # 見出しの行は run_arm が F.one で探すので先頭に残す
        cD[ifg] = _h + '\n' + "GL_SCORES = dict(GL_SCORES)   # [p097 腕 D] 最終だけ\n" + UPD + _r
        arms['D'] = cD
        MI, allrows, metas, S = {}, [], {}, {}
        n1 = set(map(str, D['mids']))
        for arm, cells in arms.items():
            rows, meta = P79.run_arm(panel, I, cells, arm, 1.0, False, set(), MI, od)
            L = open(os.path.join(od, f'exec_{arm}.log')).read()
            assert '[p070] HEALTH_OK' in L and '[p086] HEALTH_OK' in L, f'{panel} {arm}: 本線の健全性が通らない'
            if arm != 'none':
                assert '[p097] HEALTH_OK' in L, f'{panel} {arm}: [p097] の健全性が通らない'
                meta['p097_health'] = json.load(open(os.path.join(od, 'p097_health.json')))
            allrows += rows
            S[arm] = {}
            for _, st, m, x in rows:
                S[arm].setdefault(st, {})[m] = x
            meta['diff_vs_p086_Pplus'] = {st: sum(S[arm][st][m] != R0[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
            metas[arm] = meta
            print(f'[p097 replay] {panel} {arm} {meta["secs"]}s diff_vs_P+ {meta["diff_vs_p086_Pplus"]} {meta.get("p097_health", "")}', flush=True)
        chk = {}
        chk['identity_1'] = not any(metas['none']['diff_vs_p086_Pplus'].values())
        chk['identity_2'] = all(S['B'][st][m] == S['none'][st][m] for st in ('pc_c15', 'v4', 'c19', 'xf', 'post') for m in mids)
        bad3 = [m for st in ('pc_c15', 'v4', 'c19', 'xf', 'post') for m in mids if m not in n1 and S['A'][st][m] != S['none'][st][m]]
        chk['identity_3'] = not bad3
        h = metas['A']['p097_health']
        moved = {m for m in n1 if S['A']['pc_c15'].get(m) != S['none']['pc_c15'].get(m) or S['A']['post'][m] != S['none']['post'][m]}
        chk['nonzero'] = dict(n1=len(n1), scored=h['scored'], rate=round(h['scored'] / max(1, len(n1)), 4), moved=len(moved),
                              ok=(not n1) or (h['scored'] >= 0.9 * len(n1) and len(moved) > 0))
        chk['bad3_examples'] = bad3[:5]
        print(f'[p097 replay] {panel} CHECK {json.dumps(chk)}', flush=True)
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p097_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), n1=sorted(n1), check=chk, arms=metas, secs=round(time.time() - t0, 1)),
                  open(os.path.join(od, 'p097_meta.json'), 'w'), indent=1, default=str)
        assert chk['identity_1'] and chk['identity_2'] and chk['identity_3'] and chk['nonzero']['ok'], f'{panel}: 中止条件 {chk}'
        print(f'[p097 replay] {panel} ALL DONE {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
