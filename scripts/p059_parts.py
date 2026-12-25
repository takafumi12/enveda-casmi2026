"""PROP-059 手元の再生 (記述のみ、判定に使わない): 本線 A+p4+q1q2 と、その cell 19 の fuse2 を metric-identity fusion にした +mf を
外部 panel で同じプロセスで作り、「key でまとまる候補の数」「最終 list が変わる分子の数」を数えるための材料を出す。

p042_parts.py の main を下敷きにした複製 (p042_parts・p033_local は編集しない、import して setup・patched だけ使う)。
  - 重い段の省略: engine 2 (b421 code 2) と PubChem (code 3) の subprocess は呼ばず、p042 の再生の保存物 (eng_lists.json・pc_lists.json)
    を写す。ICE/GL も p042 の保存物 (ice_out.json・gl_out.json) を読み、こちらの cell 15 が組んだ候補集合が同じことを assert。
    engine 1 (code 6) と cell 15・17・19 だけを回す
  - 変種: A+p4 の cell 17 → cell 19 に {q1q2 (本線), q1q2+mf}。mf は p059_make_nb.MF_OLD → MF_NEW (提出 NB と同じ文字列)
  - identity control: 本線の変種が p042 の p042_variants.parquet の A+p4+q1q2 と全分子で文字列一致 (不一致なら止める)
  - 後処理: 提出 NB の stereo 除去セル (PROP-026) を両変種に当てた版も保存 (`<variant>:post`、提出の行の検査用)
  - 健全性: 提出 NB の PROP-042・PROP-059 の健全性セルを +mf に当てる (smoke)
  - 診断 (採点経路の外): 分子ごとに旧/新 fuse2 の融合 list・list 内の重複でまとまった票・v/e 間の key のまとまり・key None・候補の
    metric_identity (主 rdkit 2025.3.6) を記録 → p059_desc.py が casmi.metric (2026.3.3) の key と突き合わせる
出力: <work>/kroot/kaggle/working/{p059_variants,p059_diag}.parquet・p059_parts_meta.json (work dir は data/processed/p059/ の下に限る)
usage: CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 CASMI_MAX_WORKERS=10 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p059_parts.py \
         --comp data/processed/p033/panels/mb116 --src data/processed/p042/local/mb116 --work data/processed/p059/local/mb116 [--nobudget]
"""
import argparse, contextlib, copy, functools, io, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p033_local as L
from p033_make_nb_a4 import OLD as P4_OLD, NEW as P4_NEW
from p042_parts import Q1, Q2, GL_BUDGET_OLD, GL_BUDGET_NEW, FAIL_MSG, replace_nth
from p042_make_nb import HEALTH as P42_HEALTH
from p059_make_nb import MF_OLD, MF_NEW, HEALTH as P59_HEALTH

B421 = L.NBS['b421']
NB59 = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p059-src/casmi26-p059.ipynb')
POST_PREFIX = '# [PROP-026 追加] 採点経路の唯一の改変 = stereo 除去の後処理'
WK = 'kroot/kaggle/working'
VARIANTS = {'A+p4+q1q2': [Q1, Q2], 'A+p4+q1q2+mf': [Q1, Q2, (MF_OLD, MF_NEW, 1, 0)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--comp', required=True)
    ap.add_argument('--src', required=True, help='p042 の再生の work dir (保存物と A+p4+q1q2 の参照)')
    ap.add_argument('--work', required=True)
    ap.add_argument('--nobudget', action='store_true', help='ICE の予算を外す (E180、p042 と同じ条件)')
    a = ap.parse_args()
    assert '/p059/' in os.path.abspath(a.work), 'work dir は data/processed/p059/ の下に限る (p042 の出力を上書きしない)'
    src = os.path.join(os.path.abspath(a.src), WK)
    for f in ('eng_lists.json', 'pc_lists.json', 'ice_work/ice_out.json', 'gl_work/gl_out.json', 'p042_variants.parquet'):
        assert os.path.getsize(os.path.join(src, f)) > 0, f'{src}/{f} が無い / 空'
    post_cells = [''.join(c['source']) for c in json.load(open(NB59))['cells'] if c['cell_type'] == 'code' and ''.join(c['source']).startswith(POST_PREFIX)]
    assert len(post_cells) == 1, len(post_cells)
    kroot, wk = L.setup(a.work, a.comp)
    os.chdir(wk)
    assert not os.path.exists(os.path.join(wk, 'p059_variants.parquet')), f'{wk} に出力が既にある (やり直すなら dir ごと消す)'
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    cells = L.patched(kroot, B421)
    ns = {'__name__': '__main__', 'P42_GL_BUDGET': 10 ** 6}
    T = {}

    def run(i, code, tag=None, quiet=False):
        t = time.time()
        print(f'[p059 parts] ==== {tag or i} start', flush=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext():
            exec(compile(code, f'b421_{tag or i}', 'exec'), ns)
        T[tag or str(i)] = round(time.time() - t, 1)
        out = buf.getvalue()
        if quiet:
            print('\n'.join([x for x in out.splitlines() if x.strip()][-3:]), flush=True)
        print(f'[p059 parts] ==== {tag or i} done {T[tag or str(i)]}s', flush=True)
        return out

    # engine 2・PubChem の subprocess は p042 の保存物を写すだけにする (呼ばれた回数を数えて assert)
    real_run, copied = subprocess.run, []

    def fake_run(cmd, *args, **kw):
        if isinstance(cmd, (list, tuple)):
            for x in cmd:
                b = os.path.basename(str(x))
                if b in ('eng_lists.json', 'pc_lists.json'):
                    shutil.copyfile(os.path.join(src, b), str(x))
                    copied.append(b)
                    return subprocess.CompletedProcess(cmd, 0, f'[p059 parts] {b} は p042 の保存物を写した', '')
        return real_run(cmd, *args, **kw)

    run(0, cells[0]); run(1, cells[1])
    assert ns['IS_RERUN'], 'panel は hidden 扱い (IS_RERUN) のはず'
    if a.nobudget:
        ns['ICE_BUDGET'] = 10 ** 6
    subprocess.run = fake_run
    try:
        for i in (2, 3):
            run(i, cells[i])
    finally:
        subprocess.run = real_run
    assert sorted(copied) == ['eng_lists.json', 'pc_lists.json'], copied
    for i in range(4, 7):
        run(i, cells[i])
    assert ns['ENG'] and ns['PC'], 'engine 2 / PubChem の list が空'
    c15 = cells[7]
    assert c15.count(GL_BUDGET_OLD) == 1
    c15 = c15.replace(GL_BUDGET_OLD, GL_BUDGET_NEW)
    ice_pkg = os.path.dirname(ns['find']('casmi26-iceberg/**/ice_runner.py'))
    gl_pkg = os.path.dirname(ns['find']('casmi26-glacier/**/gl_runner.py'))
    for pk in (ice_pkg, gl_pkg):
        if pk not in sys.path:
            sys.path.append(pk)
    import fuse as _fz, gl_fuse as _gz
    data = {k: json.load(open(os.path.join(src, f'{k}_work', f'{k}_out.json'))) for k in ('ice', 'gl')}
    load_check = {}

    def _load(kind):
        def f(pkg_dir, items, workdir, **kw):
            os.makedirs(workdir, exist_ok=True)
            d = data[kind]
            mine = {str(it['mid'] if 'mid' in it else it.get('molecule_id')): set(it['cands']) for it in items}
            miss = sum(1 for m in mine if m not in d)
            diff = sum(1 for m in mine if m in d and set(d[m]) != mine[m])
            load_check[kind] = dict(n_items=len(mine), n_src=len(d), n_missing=miss, n_cand_set_diff=diff)
            print(f'[p059 parts] {kind}: p042 の点を読み込み {load_check[kind]}', flush=True)
            assert miss == 0 and diff == 0 and len(mine) == len(d), f'{kind}: 候補集合が p042 の再生と違う'
            mf = os.path.join(src, f'{kind}_work', f'{kind}_out.json.meta.json')
            if os.path.exists(mf):
                shutil.copyfile(mf, os.path.join(workdir, f'{kind}_out.json.meta.json'))
            json.dump(d, open(os.path.join(workdir, f'{kind}_out.json'), 'w'))
            return copy.deepcopy(d)
        return f
    _fz.run_ice = _load('ice'); _gz.run_gl = _load('gl')
    run(7, c15, 'cell15')
    assert ns.get('BASE_ICE') is False and ns['ICE_SCORES'], 'ICE の点が空 / BASE_ICE が False でない'
    if not hasattr(ns['chem'].score_key, 'cache_info'):
        ns['chem'].score_key = functools.lru_cache(maxsize=None)(ns['chem'].score_key)
    import pandas as pd
    snap = {k: copy.deepcopy(ns[k]) for k in ('BASE', 'PC', 'ENG', 'ICE_SCORES', 'GL_SCORES')}
    c17 = cells[8]
    assert c17.count(P4_OLD) == 1
    run(8, c17.replace(P4_OLD, P4_NEW), 'A+p4:c17', quiet=True)
    v4 = pd.read_csv('submission.csv')
    c19 = cells[9]
    rows, meta = [], {}
    for name, rules in VARIANTS.items():
        code = c19
        for old, new, cnt, nth in rules:
            code = replace_nth(code, old, new, cnt, nth)
        v4.to_csv('submission.csv', index=False)
        ns['ICE_SCORES'], ns['GL_SCORES'] = copy.deepcopy(snap['ICE_SCORES']), copy.deepcopy(snap['GL_SCORES'])
        out = run(9, code, f'{name}:c19', quiet=True)
        s = pd.read_csv('submission.csv')
        rows += [(name, str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
        meta[name] = dict(n_fail=out.count(FAIL_MSG), changed=int(ns.get('changed', -1)), n_ice=int(ns.get('n_ice', -1)),
                          fuse_n_default=ns['fuse2'].__defaults__[0])
        assert meta[name]['n_fail'] == 0, f'{name}: cell 19 の except が {meta[name]["n_fail"]} 回'
        if name.endswith('+mf'):
            # 提出 NB の健全性セル (PROP-042 → PROP-059 の順) をそのまま当てる。N_C19_FAIL は提出の cell 19 にだけある counter
            ns['N_C19_FAIL'] = 0
            run(9, P42_HEALTH, 'p042_health')
            run(9, P59_HEALTH, 'p059_health')
            meta['p042_health'] = json.load(open('p042_health.json'))
            meta['p059_health'] = json.load(open('p059_health.json'))
        run(9, post_cells[0], f'{name}:post', quiet=True)
        s = pd.read_csv('submission.csv')
        rows += [(f'{name}:post', str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
    V = pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles'])
    # identity control: 本線の変種 = p042 の再生の A+p4+q1q2
    ref = pd.read_parquet(os.path.join(src, 'p042_variants.parquet'))
    ref = dict(zip(*ref[ref.variant == 'A+p4+q1q2'][['molecule_id', 'smiles']].values.T))
    mine = dict(zip(*V[V.variant == 'A+p4+q1q2'][['molecule_id', 'smiles']].values.T))
    n_mis = sum(1 for m in ref if mine.get(m) != ref[m])
    meta['identity_control'] = dict(n_ref=len(ref), n_mine=len(mine), n_mismatch=n_mis)
    print('[p059 parts] identity control', meta['identity_control'], flush=True)
    # 診断 (採点経路の外)
    ns59 = dict(ns)
    exec(compile(MF_NEW, 'mf_new', 'exec'), ns59)          # 新 fuse2・metric_identity (ns の fuse2 は上書きしない)
    exec(compile(MF_OLD, 'mf_old', 'exec'), ns)            # 旧 fuse2 (n=80 の本線)
    f_old, f_new, mi, sk = ns['fuse2'], ns59['fuse2'], ns59['metric_identity'], ns['chem'].score_key
    diag = []
    for mid, s in zip(v4.molecule_id, v4.smiles):
        vs = [x for x in s.split(';') if x and x != 'CCO']
        e = snap['ENG'].get(str(mid)) or {}
        es, ek = list(e.get('smiles') or []), list(e.get('keys') or [])
        row = dict(molecule_id=str(mid), n_v=len(vs), n_e=len(es))
        if es:
            o, n = f_old(vs, es, ek)[0], f_new(vs, es, ek)[0]
            row.update(fused_old=';'.join(o), fused_new=';'.join(n), fused_changed=o != n, fused25_changed=o[:25] != n[:25])
        mv, me = [mi(x) for x in vs], [mi(x) for x in es]
        row.update(
            v_none=sum(k is None for k in mv), e_none=sum(k is None for k in me),
            v_dup_mi=len(vs) - sum(k is None for k in mv) - len(set(mv) - {None}),            # v list 内で公式 key が重なる候補 (旧は別の票)
            e_dup_mi=len(es) - sum(k is None for k in me) - len(set(me) - {None}),
            v_dup_sk=len(vs) - len({sk(x) or x for x in vs}),                                  # 旧 key でも重なる候補 (旧でも 1 票)
            e_dup_sk=len([k for k in ek if k]) - len({k for k in ek if k}),
            ve_join_mi=len((set(mv) - {None}) & (set(me) - {None})),                           # v と e で同じ答え (新)
            ve_join_old=len({sk(x) or x for x in vs} & {k for k in ek if k}),                  # v と e で同じ答え (旧)
            cands=';'.join(dict.fromkeys(vs + es)),
            cand_mi=';'.join((mi(x) or ('', ''))[0] for x in dict.fromkeys(vs + es)))
        diag.append(row)
    import rdkit
    meta['_run'] = dict(timing=T, src=src, load_check=load_check, n_mol=int(ns['te'].molecule_id.nunique()), nobudget=a.nobudget,
                        ice_budget=ns.get('ICE_BUDGET'), rdkit_main=rdkit.__version__, copied=copied)
    pd.DataFrame(diag).to_parquet('p059_diag.parquet', index=False)
    json.dump(meta, open('p059_parts_meta.json', 'w'), indent=1, default=str)
    V.to_parquet('p059_variants.parquet', index=False)
    assert n_mis == 0, f'identity control 不一致 {n_mis} 分子 (本線の再生が p042 と違う → 再生は invalid)'
    print('[p059 parts] DONE', json.dumps({k: v for k, v in meta.items() if not k.startswith('_')}, default=str)[:3000], flush=True)


if __name__ == '__main__':
    main()
