"""PROP-042 gate: 外部 panel で b421 を重い段まで 1 回回し、A+p4 (と A) の cell 19 に q1 (GL の無い分子だけ ICE)・q2 (FUSE_N 80)・
pc (陽性対照 = b420 型、cell 19 の ICE を全分子で) を当てた変種を同じプロセスで作る。

p033_parts.py の main を複製して b421 の NB に合わせたもの (レビュー B3: 変種は提出と同じ b421 の code 8・9 の文字列から作る)。
p033_parts.py・p033_local.py は編集しない (import して setup・patched だけ使う)。
  - 重い段: b421 の code 0-7 (engine 2 = b421 の設定 1 回・PubChem・engine 1・cell 15 の ICE/GL) を回す
  - ICE/GL: P42_REAL=<実走 b421 の working dir> なら実走の点を読む (予算込み、MB116)。無ければ予算を外して回す (E180)。
    P33_ICE_PAR=k で ICE/GL を分子単位で並走 (p033_icepar.py)
  - 変種: 土台 {A, A+p4} の cell 17 を 1 回ずつ → toggle {none, q1, q2, q1q2, pc} の cell 19
    A+p4 の cell 17 = p033_make_nb_a4.OLD → NEW の置き換え (提出した kernel と同じ)
  - 診断 (採点経路の外、cell 19 の後で計算): 分子ごとの GL/ICE の有無・adduct・「① が効きうる分子」(W4)・融合 list の長さ
出力: <work>/kroot/kaggle/working/p042_variants.parquet (variant, molecule_id, smiles)・p042_diag.parquet・p042_parts_meta.json
work dir は data/processed/p042/local/<panel> 専用 (レビュー B4。p033 の dir は読まない・書かない)。
usage: CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 CASMI_MAX_WORKERS=10 scripts/run_limited.sh --cores 10 \
         .venv_fwd/bin/python scripts/p042_parts.py --comp data/processed/p033/panels/mb116 --work data/processed/p042/local/mb116
"""
import argparse, contextlib, copy, functools, io, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p033_local as L
from p033_make_nb_a4 import OLD as P4_OLD, NEW as P4_NEW

B421 = L.NBS['b421']
GL_BUDGET_OLD = "GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), 1.0, 4000"
GL_BUDGET_NEW = GL_BUDGET_OLD[:-len('4000')] + 'P42_GL_BUDGET'
# cell 19 (code 9) の toggle: (元の文字列, 置き換え, b421 の code 9 での出現数, 置き換える出現の番号 0 始まり)
Q1 = ("(ice if CELL19_ICE else {})", "(ice if (CELL19_ICE or not gl_of(mid)) else {})", 2, 0)
Q2 = ("def fuse2(v_smis, e_smis, e_keys, n=40):", "def fuse2(v_smis, e_smis, e_keys, n=80):", 1, 0)
PC = ("CELL19_ICE = False", "CELL19_ICE = True", 1, 0)
TOGGLES = {'none': [], 'q1': [Q1], 'q2': [Q2], 'q1q2': [Q1, Q2], 'pc': [PC]}
FAIL_MSG = 'fused ICE rerank failed'


def replace_nth(src, old, new, count, nth):
    assert src.count(old) == count, (old, src.count(old), count)
    i = -1
    for _ in range(nth + 1):
        i = src.index(old, i + 1)
    return src[:i] + new + src[i + len(old):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--comp', required=True)
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    assert '/p042/' in os.path.abspath(a.work), 'work dir は data/processed/p042/ の下に限る (p033 の出力を上書きしない)'
    kroot, wk = L.setup(a.work, a.comp)
    os.chdir(wk)
    assert not os.path.exists(os.path.join(wk, 'p042_variants.parquet')), f'{wk} に出力が既にある (やり直すなら dir ごと消す)'
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    cells = L.patched(kroot, B421)
    real = os.environ.get('P42_REAL', '')
    ref = os.environ.get('P42_REF', '')    # W3 のやり直し (p042-gate-w3-redo-plan): PROP-033 の和集合で採点した ICE/GL の点を、こちらの候補に絞って使う
    ns = {'__name__': '__main__', 'P42_GL_BUDGET': 10 ** 6}
    T = {}

    def run(i, src, tag=None, quiet=False):
        t = time.time()
        print(f'[p042 parts] ==== {tag or i} start', flush=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext():
            exec(compile(src, f'b421_{tag or i}', 'exec'), ns)
        T[tag or str(i)] = round(time.time() - t, 1)
        out = buf.getvalue()
        if quiet:
            tail = [x for x in out.splitlines() if x.strip()][-3:]
            print('\n'.join(tail), flush=True)
        print(f'[p042 parts] ==== {tag or i} done {T[tag or str(i)]}s', flush=True)
        return out

    run(0, cells[0]); run(1, cells[1])
    assert ns['IS_RERUN'], 'panel は hidden 扱い (IS_RERUN) のはず'
    if not real:
        ns['ICE_BUDGET'] = 10 ** 6                     # E180: 予算を外す (PROP-033 の E180 と同じ条件)
    for i in range(2, 7):
        run(i, cells[i])
    assert ns['ENG'], 'engine 2 の list が空'
    c15 = cells[7]
    assert c15.count(GL_BUDGET_OLD) == 1
    c15 = c15.replace(GL_BUDGET_OLD, GL_BUDGET_NEW)
    ice_pkg = os.path.dirname(ns['find']('casmi26-iceberg/**/ice_runner.py'))
    gl_pkg = os.path.dirname(ns['find']('casmi26-glacier/**/gl_runner.py'))
    for pk in (ice_pkg, gl_pkg):
        if pk not in sys.path:
            sys.path.append(pk)
    real_check = {}
    if ref:
        # 独立な GPU run の間で ICE/GL の点が float の水準で揺れ (≤ 0.012)、近い同点の並びが入れ替わって W3 が 98.9% で落ちた (1 回目)。
        # PROP-033 の E180 と同じ点を読み、こちらの cell 15 が組んだ候補に絞る (p033_parts の restrict と同じ扱い)。候補 ⊆ 和集合を assert
        import fuse as _fz, gl_fuse as _gz
        rd = lambda k: json.load(open(os.path.join(ref, f'{k}_work', f'{k}_out.json')))
        data = {'ice': rd('ice'), 'gl': rd('gl')}

        def _load_ref(kind):
            def f(pkg_dir, items, workdir, **kw):
                os.makedirs(workdir, exist_ok=True)
                d = data[kind]
                mine = {str(it['mid']): list(it['cands']) for it in items}
                miss = [m for m in mine if m not in d]
                notsub = sum(1 for m in mine if m in d and not set(mine[m]) <= set(d[m]))
                real_check[kind] = dict(mode='ref', n_items=len(mine), n_ref=len(d), n_missing_in_ref=len(miss), n_cand_not_subset=notsub)
                print(f'[p042 parts] {kind}: PROP-033 の点を読み込み {real_check[kind]}', flush=True)
                assert not miss and notsub == 0, f'{kind}: 候補が PROP-033 の和集合に無い ({len(miss)} 分子欠け / {notsub} 分子で部分集合でない)'
                out = {m: {c: d[m][c] for c in cs} for m, cs in mine.items()}
                json.dump(out, open(os.path.join(workdir, f'{kind}_out.json'), 'w'))
                return out
            return f
        _fz.run_ice = _load_ref('ice'); _gz.run_gl = _load_ref('gl')
    elif real:
        # 実走 b421 の ICE/GL の点を読む。こちらの cell 15 が組んだ入力 (分子・候補) が実走と同じであることを assert (W3 の前提)
        import fuse as _fz, gl_fuse as _gz
        rd = lambda k: json.load(open(os.path.join(real, f'{k}_work', f'{k}_out.json')))
        data = {'ice': rd('ice'), 'gl': rd('gl')}
        orig_build = _fz.build_ice_input

        def _load(kind):
            def f(pkg_dir, items, workdir, **kw):
                os.makedirs(workdir, exist_ok=True)
                d = data[kind]
                mine = {str(it['mid'] if 'mid' in it else it.get('molecule_id')): set(it['cands']) for it in items}
                miss = {m for m in mine if m not in d}
                diff = sum(1 for m in mine if m in d and set(d[m]) != mine[m])
                real_check[kind] = dict(n_items=len(mine), n_real=len(d), n_missing_in_real=len(miss), n_cand_set_diff=diff)
                print(f'[p042 parts] {kind}: 実走の点を読み込み {real_check[kind]}', flush=True)
                assert diff == 0, f'{kind}: 候補集合が実走と {diff} 分子で違う'
                import shutil
                shutil.copyfile(os.path.join(real, f'{kind}_work', f'{kind}_out.json.meta.json'),
                                os.path.join(workdir, f'{kind}_out.json.meta.json'))
                json.dump(d, open(os.path.join(workdir, f'{kind}_out.json'), 'w'))
                return copy.deepcopy(d)
            return f
        _fz.run_ice = _load('ice'); _gz.run_gl = _load('gl')
    else:
        k_par = int(os.environ.get('P33_ICE_PAR', '1'))
        if k_par > 1:
            import p033_icepar
            p033_icepar.install(ice_pkg, gl_pkg, k_par)
    run(7, c15, 'cell15')
    assert ns.get('BASE_ICE') is False and ns['ICE_SCORES'], 'ICE の点が空 / BASE_ICE が False でない'
    # cell 19 の score_key は純関数 → memo 化 (p033_parts と同じ)
    if not hasattr(ns['chem'].score_key, 'cache_info'):
        ns['chem'].score_key = functools.lru_cache(maxsize=None)(ns['chem'].score_key)
    import pandas as pd
    snap = {k: copy.deepcopy(ns[k]) for k in ('BASE', 'PC', 'ENG', 'ICE_SCORES', 'GL_SCORES')}
    c17 = cells[8]
    assert c17.count(P4_OLD) == 1
    c17s = {'A': c17, 'A+p4': c17.replace(P4_OLD, P4_NEW)}
    c19 = cells[9]
    assert 'CELL19_ICE = False' in c19 and 'def fuse2(v_smis, e_smis, e_keys, n=40):' in c19
    rows, meta, v4s = [], {}, {}
    for base, src17 in c17s.items():
        for k, v in snap.items():
            ns[k] = copy.deepcopy(v)
        run(8, src17, f'{base}:c17', quiet=True)
        v4s[base] = pd.read_csv('submission.csv')
        meta[f'{base}:merge'] = dict(ns.get('stats', {}))
        for tg, rules in TOGGLES.items():
            src = c19
            for old, new, cnt, nth in rules:
                src = replace_nth(src, old, new, cnt, nth)
            v4s[base].to_csv('submission.csv', index=False)
            ns['ICE_SCORES'], ns['GL_SCORES'] = copy.deepcopy(snap['ICE_SCORES']), copy.deepcopy(snap['GL_SCORES'])
            out = run(9, src, f'{base}+{tg}:c19', quiet=True)
            name = f'{base}+{tg}' if tg != 'none' else base
            s = pd.read_csv('submission.csv')
            rows += [(name, str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
            meta[name] = dict(n_fail=out.count(FAIL_MSG), changed=int(ns.get('changed', -1)), n_ice=int(ns.get('n_ice', -1)),
                              fuse_n_default=ns['fuse2'].__defaults__[0])
            assert meta[name]['n_fail'] == 0, f'{name}: cell 19 の except が {meta[name]["n_fail"]} 回 (黙って元の順に戻る経路)'
            if name == 'A+p4+q1q2':
                # 提出 NB の PROP-042 健全性セルをそのまま当てる (smoke)。提出の cell 19 にある N_C19_FAIL はここでは 0 を置く
                from p042_make_nb import HEALTH
                ns['N_C19_FAIL'] = 0
                run(9, HEALTH, 'p042_health')
                meta['p042_health'] = json.load(open('p042_health.json'))
    # 診断 (採点経路の外): 分子ごとの GL/ICE の有無、① が効きうるか (W4)、融合 list の長さ
    te = ns['te']; ice_all, gl_all = snap['ICE_SCORES'], snap['GL_SCORES']
    gl_of, fuse2, f2 = ns['gl_of'], ns['fuse2'], ns['_form2']
    add = te.groupby('molecule_id').adduct.agg(lambda x: '|'.join(sorted(set(map(str, x)))))
    diag = []
    for base in c17s:
        v4 = v4s[base]
        for mid, s in zip(v4.molecule_id, v4.smiles):
            vs = [x for x in s.split(';') if x and x != 'CCO']
            e = snap['ENG'].get(str(mid))
            ice = ice_all.get(str(mid), {}) if isinstance(ice_all, dict) else {}
            ice_ok = {kk: vv for kk, vv in (ice or {}).items() if vv is not None}
            has_gl = bool(gl_of(mid))
            row = dict(base=base, molecule_id=str(mid), adducts=add.get(mid, ''), has_gl=has_gl, ice_dict=bool(ice),
                       n_ice_scored=len(ice_ok), has_eng=bool(e and e.get('smiles')))
            for n in (40, 80):
                eff = 0; ln = 0
                if e and e.get('smiles'):
                    fsm, fk, _ = fuse2(vs, e['smiles'], e['keys'], n=n)
                    ln = len(fsm)
                    grp = {}
                    for smi, kk in zip(fsm, fk):
                        v = ice.get(smi) if ice else None
                        if v is None and ice:
                            v = ice.get(kk)
                        if v is not None:
                            grp[f2(smi)] = grp.get(f2(smi), 0) + 1
                    eff = int(max(grp.values(), default=0) >= 2)
                row[f'fused_len_{n}'] = ln
                row[f'q1_eligible_{n}'] = int(bool(ice) and not has_gl and eff)    # W4: GL 無し かつ 同じ式の群に ICE の点 2 個以上
                if n == 80:
                    row['fused80_smiles'] = ';'.join(fsm) if (e and e.get('smiles')) else ''    # R6: 41-80 位からの流入を数える
            diag.append(row)
    import rdkit
    meta['_run'] = dict(timing=T, real=real or None, real_check=real_check, n_mol=int(te.molecule_id.nunique()),
                        ice_budget=ns.get('ICE_BUDGET'), rdkit_main=rdkit.__version__, toggles={k: [r[:2] for r in v] for k, v in TOGGLES.items()})
    pd.DataFrame(diag).to_parquet('p042_diag.parquet', index=False)
    json.dump(meta, open('p042_parts_meta.json', 'w'), indent=1, default=str)
    pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles']).to_parquet('p042_variants.parquet', index=False)
    print('[p042 parts] DONE', json.dumps({k: v for k, v in meta.items() if not k.startswith('_')}, default=str)[:3000], flush=True)


if __name__ == '__main__':
    main()
