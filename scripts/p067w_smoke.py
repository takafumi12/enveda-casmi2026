"""PROP-067 §6.9 offline smoke (提出物そのもの): push する casmi26-p067w-src の NB からセルを取り出して手元で exec する。**.venv_fwd、GPU**。

1. NB の健全性 2 セル = p067w_parts の HEALTH_W・POST_W、他の 36 セルは nb_build.json の sha256 と一致 (= LB 0.425 の v2 と同じ)
2. NB の PREP セルを exec (find は手元の Dataset、/kaggle/working は一時 dir) → 写した package の ckpt が FT の sha256
3. 写した package で E180 400 (96 分子) の GL を回し、評価の F25_s1 の点と完全一致
4. HEALTH_W を commit の型で exec → HEALTH_OK・被覆率 1.0・① 重みの証拠・② adduct の内訳・④ 公式との差 (変化した割合 > 0、
   公式の点は評価の O の点と完全一致)。N0F2 の 2 回目の GL を 10 分子で回して POST_W → POST_OK・GLACIER loaded 計 2 回
5. 故障注入 (多くは hidden の型 = ④ を回さない): 時間切れ 10% (止まる)・3% (通る、理由 timeout と NOTE・落ち先を数える)・候補 None 10%・
   NaN 10%・GL の段の例外・GL_PKG が公式・重み違い・package の .py 改変・items 0・読み込みの証拠なし (止まる) / 行が流れて meta だけ (通る)・
   commit で公式 = FT (④ で止まる)・N0F2 の証拠なし・commit で loaded が 1 回・N0F2 の GL_PKG 違い。止まるときは submission.csv が消える
出力: experiments/evidence/p067w-nb/smoke.json
実行: CUDA_VISIBLE_DEVICES=<空き> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p067w_smoke.py
"""
import contextlib, copy, hashlib, io, json, math, os, random, shutil, sys, tempfile, time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p067_nbcells import PREP, C15_NEW, FT_SHA  # noqa: E402
from p067w_parts import HEALTH_W, POST_W  # noqa: E402
from p067_smoke import GL_SRC, ICE_PKG, SITE, local_find  # noqa: E402

PUSH = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p067w-src')
EV = os.path.join(ROOT, 'experiments/evidence/p067w-nb')


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def run_cell(cell, ns, workdir, name):
    """cell を exec。戻り値 = dict(passed, err, submission_left, lines)"""
    sub = os.path.join(workdir, 'submission.csv')
    with open(sub, 'w') as f:
        f.write('molecule_id,smiles\n0,C\n')
    cwd = os.getcwd()
    os.chdir(workdir)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(cell, name, 'exec'), ns)
        ok, err = True, None
    except AssertionError as e:
        ok, err = False, str(e)
    finally:
        os.chdir(cwd)
    return dict(passed=ok, err=err, submission_left=os.path.exists(sub),
                lines=[ln[:400] for ln in buf.getvalue().splitlines() if ln.startswith('[p067')])


@contextlib.contextmanager
def patched_meta(path, fn):
    """meta json を fn で書き換えて exec し、終わったら戻す"""
    orig = open(path).read()
    m = json.loads(orig)
    fn(m)
    with open(path, 'w') as f:
        json.dump(m, f)
    try:
        yield
    finally:
        with open(path, 'w') as f:
            f.write(orig)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') not in (None, '', '0')
    rep = {}
    nb = json.load(open(os.path.join(PUSH, 'casmi26-p067w.ipynb')))
    bld = json.load(open(os.path.join(PUSH, 'nb_build.json')))
    cells = [''.join(c['source']) for c in nb['cells']]
    i, p = bld['health_index'], bld['post_index']
    rep['nb_health_is_W'] = cells[i] == HEALTH_W
    rep['nb_post_is_W'] = cells[p] == POST_W and 'gl_work2' in cells[p - 2]
    rep['nb_others_unchanged'] = [sha(s) for j, s in enumerate(cells) if j not in (i, p)] == bld['other_cells_sha']
    rep['nb_prep_c15_order'] = cells[i - 2] == PREP and C15_NEW in cells[i - 1]
    assert all(rep.values()), rep
    tmp = tempfile.mkdtemp(prefix='p067w_smoke_')
    W = lambda s: s.replace('/kaggle/working', tmp)  # noqa: E731
    prep, health, post = W(cells[i - 2]), W(cells[i]), W(cells[p])
    sys.path.insert(0, GL_SRC)
    import gl_fuse
    ns = dict(os=os, json=json, find=local_find)
    exec(compile(prep, 'p067_prep', 'exec'), ns)
    pkg = ns['P67_GL_PKG']
    rep['pkg_ckpt_sha_ok'] = ns['_sha67'](os.path.join(pkg, 'ckpt/glacier.pt')) == FT_SHA
    items = json.load(open(os.path.join(ROOT, 'data/processed/p067/eval/items_e180_400.json')))
    run = lambda pk, its, wd, b=4000: gl_fuse.run_gl(pk, its, workdir=os.path.join(tmp, wd), device='cuda', budget_s=b, site=SITE,  # noqa: E731
                                                       wheels=os.path.join(ICE_PKG, 'wheels'), python=sys.executable, log=None)
    t0 = time.time()
    res = run(pkg, items, 'gl_work')
    rep['gl_sec'] = round(time.time() - t0, 1)
    ref = json.load(open(os.path.join(ROOT, 'data/processed/p067/gl/F25_s1/e180_400/gl_out.json')))
    off_ref = json.load(open(os.path.join(ROOT, 'data/processed/p067/gl/O/e180_400/gl_out.json')))
    d = [abs(res[m][s] - ref[m][s]) for m in ref for s in ref[m] if ref[m][s] is not None and (res.get(m) or {}).get(s) is not None]
    n_ref = sum(v is not None for m in ref.values() for v in m.values())
    rep['gl_vs_eval_F25_s1'] = dict(n=len(d), n_ref=n_ref, max_abs=max(d))
    assert len(d) == n_ref and max(d) < 1e-6, rep
    # te: items の spectrum の adduct + 非対象 2 種 ([M+Na]+ だけ・[M+H]+ だが候補なし)
    rows = [(str(it['mid']), s.get('adduct', '[M+H]+')) for it in items for s in it['spectra']]
    rows += [('x_na_only', '[M+Na]+'), ('x_mh_nocand', '[M+H]+'), ('x_mh_nocand', '[M+Na]+')]
    te = pd.DataFrame(rows, columns=['molecule_id', 'adduct'])
    base = dict(ns, GL_PKG=pkg, GL_SCORES=res, gl_items=items, items=items, CLAW_GL_HEALTH='GL NOT RUN', IS_RERUN=False, te=te,
                time=time, ICE_PKG=ICE_PKG, gl_fuse=gl_fuse, ICE_SCORES={}, FRAG_GAP={}, P42_H=dict(q1_eligible=0), P60_H=dict(n_eligible=0))
    wd = os.path.join(tmp, 'wd')
    os.makedirs(wd)
    os.symlink(SITE, os.path.join(tmp, 'ice_site'))   # Kaggle では cell 15 が /kaggle/working/ice_site を作る (手元は作り置きの site)
    # 4. commit の型 (④ を回す)
    gns = dict(base)
    r = run_cell(health, gns, wd, 'p067w_health')
    h = json.load(open(os.path.join(tmp, 'p067_health.json')))
    off = gns['_off67']
    do = [abs(off[m][s] - off_ref[m][s]) for m in off_ref for s in off_ref[m] if off_ref[m][s] is not None and (off.get(m) or {}).get(s) is not None]
    rep['health_commit'] = dict(r, json={k: h[k] for k in ('gl_mol_frac', 'gl_cand_frac', 'split', 'adduct_mols', 'gl1_loaded_lines',
                                                        'gl1_loaded_evidence', 'pkg_py_same_as_official', 'unscored_mols_by_reason',
                                                        'unscored_cands_by_reason', 'vs_official')},
                                official_vs_eval_O=dict(n=len(do), max_abs=max(do) if do else None))
    assert r['passed'] and r['submission_left'] and h['gl_mol_frac'] == 1.0 and h['vs_official']['frac_changed'] > 0, rep['health_commit']
    assert len(do) == sum(v is not None for m in off_ref.values() for v in m.values()) and max(do) < 1e-6, '公式の点が評価の O と違う'
    assert h['split']['target'] == 96 and h['split']['without_mh'] == 1 and h['split']['nontarget_mh_no_cands'] == 1, h['split']
    # N0F2 の 2 回目の GL (10 分子 × 上位 10 候補)
    it2 = [dict(it, cands=it['cands'][:10]) for it in items[:10]]
    res2 = run(pkg, it2, 'gl_work2', 1200)
    P62 = dict(n_items=len(it2), n_cand=sum(len(it['cands']) for it in it2), n_scored=sum(v is not None for dd in res2.values() for v in dd.values()))
    r = run_cell(post, dict(gns, P62=P62), wd, 'p067w_post')
    pj = json.load(open(os.path.join(tmp, 'p067w_post.json')))
    rep['post_commit'] = dict(r, json={k: pj[k] for k in ('gl2_loaded_evidence', 'loaded_lines_total', 'gl2', 'unscored_target_fallback')})
    assert r['passed'] and pj['loaded_lines_total'] == 2, rep['post_commit']
    # 5. 故障注入
    rng = random.Random(67)
    mids = [str(it['mid']) for it in items]
    m1 = os.path.join(tmp, 'gl_work/gl_out.json.meta.json')
    m2 = os.path.join(tmp, 'gl_work2/gl_out.json.meta.json')

    def drop_tail(frac):                       # 時間切れの型: 入力の後ろから分子の点が欠ける
        rr = copy.deepcopy(res)
        k = int(round(frac * len(mids)))
        for m in mids[len(mids) - k:]:
            rr[m] = {c: None for c in rr[m]}
        return rr, mids[len(mids) - k:]

    def cand_set(frac, val):
        rr = copy.deepcopy(res)
        keys = [(m, c) for m in sorted(rr) for c in sorted(rr[m]) if rr[m][c] is not None]
        for m, c in rng.sample(keys, int(round(frac * len(keys)))):
            rr[m][c] = val
        return rr

    budget = lambda m: m.update(status='budget')  # noqa: E731
    hid = dict(base, IS_RERUN=True)
    faults, expect = {}, {}

    def case(name, cell, ns_, should_pass, meta=None, check=None):
        ctx = patched_meta(*meta) if meta else contextlib.nullcontext()
        with ctx:
            r = run_cell(cell, ns_, wd, name)
        if check:
            r['check'] = check(ns_)
        faults[name] = r
        expect[name] = (r['passed'] and r['submission_left']) if should_pass else (not r['passed'] and not r['submission_left'])
        if 'check' in r:
            expect[name] = expect[name] and bool(r['check'][0])

    r10, _ = drop_tail(0.10)
    case('timeout_10pct', health, dict(hid, GL_SCORES=r10), False, (m1, budget),
         lambda n: (n['_W67']['unscored_mols_by_reason'].get('timeout') == 10, n['_W67']['unscored_mols_by_reason']))
    r3, d3 = drop_tail(0.03)
    hns = dict(hid, GL_SCORES=r3)
    case('timeout_3pct_should_pass', health, hns, True, (m1, budget),
         lambda n: (n['_W67']['unscored_mols_by_reason'].get('timeout') == 3, n['_W67']['unscored_mols_by_reason']))
    faults['timeout_3pct_should_pass']['note_logged'] = any('[p067w] NOTE' in l for l in faults['timeout_3pct_should_pass']['lines'])
    expect['timeout_3pct_should_pass'] = expect['timeout_3pct_should_pass'] and faults['timeout_3pct_should_pass']['note_logged']
    # 落ち先: 3 分子のうち 1 つに ICE、1 つに fraggap
    case('fallback_dest_should_pass', post, dict(hns, P62=P62, ICE_SCORES={d3[0]: {'C': 0.1}}, FRAG_GAP={d3[1]: [1]}), True, None,
         lambda n: (n['_P67W']['unscored_target_fallback'] == {'ice': 1, 'fraggap': 1, 'base_order': 1}, n['_P67W']['unscored_target_fallback']))
    case('null_cands_10pct', health, dict(hid, GL_SCORES=cand_set(0.10, None)), False, None,
         lambda n: (n['_W67']['unscored_cands_by_reason'].get('cand_none', 0) > 800, n['_W67']['unscored_cands_by_reason']))
    case('nan_cands_10pct', health, dict(hid, GL_SCORES=cand_set(0.10, float('nan'))), False, None,
         lambda n: (n['_W67']['unscored_cands_by_reason'].get('cand_nonfinite', 0) > 800, n['_W67']['unscored_cands_by_reason']))
    case('gl_stage_exception', health, dict(hid, GL_SCORES={}, CLAW_GL_HEALTH="GL FAILED: RuntimeError('x')"), False, None,
         lambda n: (n['_W67']['unscored_mols_by_reason'].get('gl_stage_exception') == 96, n['_W67']['unscored_mols_by_reason']))
    case('gl_pkg_official', health, dict(hid, GL_PKG=GL_SRC), False)
    case('ft_sha_mismatch', health, dict(hid, P67_FT_SHA='0' * 64), False)
    case('gl_items_empty', health, dict(hid, gl_items=[]), False)
    with open(os.path.join(pkg, 'gl_runner.py'), 'a') as f:
        f.write('\n# tampered\n')
    case('pkg_py_modified', health, dict(hid), False)
    shutil.copy(os.path.join(GL_SRC, 'gl_runner.py'), os.path.join(pkg, 'gl_runner.py'))
    noline = lambda m: m.update(log_tail=[l for l in m['log_tail'] if 'GLACIER loaded' not in l])  # noqa: E731
    scrolled = lambda m: m.update(log_tail=[f'[gl] chunk {k}' for k in range(40)])  # noqa: E731
    case('loaded_evidence_none', health, dict(hid), False, (m1, noline))
    case('loaded_line_scrolled_hidden_should_pass', health, dict(hid), True, (m1, scrolled),
         lambda n: (n['_W67']['gl1_loaded_evidence'] == 'meta(t_load,n_pred)', n['_W67']['gl1_loaded_evidence']))
    # commit で公式 = FT (④ で止まる): 10 分子に絞って公式の代わりに FT の package を回す
    case('vs_official_unchanged_commit', health, dict(base, gl_items=it2, GL_SCORES=res2, _src67=pkg), False, None,
         lambda n: (n['_W67']['vs_official'] != 'skipped (hidden)' and n['_W67']['vs_official']['frac_changed'] == 0, n['_W67']['vs_official']))
    # POST の故障: いま ns に残っている _W67 は直前の case のものなので、基準の commit の _W67 を入れ直す
    pbase = dict(gns, P62=P62)
    case('post_loaded_evidence_none', post, dict(pbase), False, (m2, noline))
    case('post_commit_loaded_once', post, dict(pbase), False, (m2, scrolled))
    case('post_gl_pkg_changed', post, dict(pbase, GL_PKG=GL_SRC), False)
    rep['faults'] = faults
    rep['faults_as_expected'] = expect
    shutil.rmtree(tmp)
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'smoke.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(dict(rep, faults={k: dict(passed=v['passed'], err=(v['err'] or '')[:150], check=v.get('check')) for k, v in faults.items()}),
                     ensure_ascii=False, indent=1, default=str))
    assert all(expect.values()), expect


if __name__ == '__main__':
    main()
