"""PROP-091 段 1 (p091-s1): 提出物そのもの (data/processed/kaggle_push/casmi26-p091-src/casmi26-p091.ipynb) のセルで
  (a) hidden の分岐: 新 A (v4 の 1 位の記録) → 新 B (R0s) → 新 C (健全性) を IS_RERUN True で 3 panel 全 1,688 分子に exec し、
      p091-prereg の一致の線 (ni_count の R0s と (i) 発火の有無 (ii) 発火した分子の正解の順位 r_new (iii) 発火しない分子の list 不変) を確かめる
  (b) commit の分岐: 同じセルを IS_RERUN False で 12 分子に exec。Web の commit と同じく submission は 400 行 (te に無い 388 行は CCO)、te は 12 分子
      (v1 はここを te = submission の行で模していて、Web の commit で h2 が誤って落ちた)
  (c) 故障注入: f1 p91_arb を壊す → h1 で落ち submission.csv が無い / f2 GL が空 → 発火 0 で通る / f3 v4 の 1 位の記録が空 → h2 で落ちる
入力: 再生の list (data/processed/arch_funnel/p086_rank、v4 = 融合の前・r2 = rank2 の後で stereo 除去の前)、GL1・GL2 の保存物 (ni_keys と同じ)。
依存の定義は NB の cell 19 (gl_of)・cell 29 (metric_identity 等)・cell 35 (_neu62)・cell 38 (_p68_key) の定義部分をそのまま exec する。
Kaggle の主プロセスと同じ rdkit 2025.03.6 で走らせる (.venv_fwd)。
出力: experiments/evidence/p091-s1/s1.json
usage: scripts/run_limited.sh --cores 4 /path/to/enveda/.venv_fwd/bin/python scripts/p091_s1.py
"""
import contextlib, io, json, math, os, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NI = os.path.join(ROOT, 'data/processed/next-ideas')
FUN = os.path.join(ROOT, 'data/processed/arch_funnel/p086_rank')
NB = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p091-src/casmi26-p091.ipynb')
EV = os.path.join(ROOT, 'experiments/evidence/p091-s1')
sys.path.insert(0, NI)
from ni_keys import load_gl1, load_gl2, PANELS  # noqa: E402
import pandas as pd  # noqa: E402


def cells():
    nb = json.load(open(NB))
    S = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']

    def one(head):
        i = [k for k, s in enumerate(S) if s.startswith(head)]
        assert len(i) == 1, (head, i)
        return S[i[0]]
    c19 = [s for s in S if 'def gl_of(m):' in s]
    assert len(c19) == 1
    g = c19[0]
    gl_of = g[g.index('def gl_of(m):'):g.index('def gl_rerank')]
    c29 = one('# [PROP-042 置換: cell 19 に ① GL の点が無い分子だけ ICE')
    c29 = c29[:c29.index('N_C19_FAIL = 0')]
    c35 = one('# [PROP-062 追加 (採点経路)] 式をまたぐ GLACIER')
    c35 = c35[:c35.index('P62 = dict(')]
    c38 = one('# [PROP-068 追加 (採点経路)] rank2')
    c38 = c38[:c38.index('_t68 = time.time()')]
    A = one('# [PROP-091 追加] 融合の前 (v4) の 1 位を記録する')
    B = one('# [PROP-091 追加 (採点経路)] GL の調停 R0s')
    C = one('# [PROP-091 追加] 調停の健全性')
    return dict(defs=c29 + '\n' + c35 + '\n' + c38 + '\n' + gl_of, A=A, B=B, C=C)


def run(C, panel_rows, GL1, GL2, rerun, fault=None, pad=0):
    """panel_rows: [(mid, v4 list, r2 list)]。(出力 {mid: list} か None, ログ, 例外)"""
    d = tempfile.mkdtemp(prefix='p091s1_')
    cwd = os.getcwd(); os.chdir(d)
    ns = dict(__name__='smoke', pd=pd, json=json, time=time, os=os, IS_RERUN=rerun,
              te=pd.DataFrame({'molecule_id': [m for m, _, _ in panel_rows]}),
              samp=pd.DataFrame({'molecule_id': [m for m, _, _ in panel_rows] + [f'pad{i}' for i in range(pad)]}),
              GL_SCORES=({} if fault == 'f2' else GL1), GL2_SCORES=({} if fault == 'f2' else GL2),
              P62=dict(n_cand=10 * len(panel_rows), n_scored=9 * len(panel_rows)))
    out, err, buf = None, None, io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(C['defs'], 'smoke:defs', 'exec'), ns)
            padr = [(f'pad{i}', 'CCO') for i in range(pad)]   # commit: submission は可視の全行 (te に無い行は CCO)、te は 12 分子
            pd.DataFrame([(m, ';'.join(v) if v else 'CCO') for m, v, _ in panel_rows] + padr, columns=['molecule_id', 'smiles']).to_csv('submission.csv', index=False)
            exec(compile(C['A'], 'smoke:A', 'exec'), ns)
            if fault == 'f3':
                ns['P91_V4TOP'] = {}
            pd.DataFrame([(m, ';'.join(r) if r else 'CCO') for m, _, r in panel_rows] + padr, columns=['molecule_id', 'smiles']).to_csv('submission.csv', index=False)
            B = C['B']
            if fault == 'f1':
                old = "return ([a] + [t for t in L if _p68_key(t) != ka])[:25], 'fire', info"
                assert B.count(old) == 1
                B = B.replace(old, "return L[:25], 'fire', info")
            exec(compile(B, 'smoke:B', 'exec'), ns)
            exec(compile(C['C'], 'smoke:C', 'exec'), ns)
    except AssertionError as e:
        err = repr(e)[:400]
    if os.path.exists('submission.csv'):
        s = pd.read_csv('submission.csv')
        out = {str(m): [x for x in str(v).split(';') if x and x != 'CCO'] for m, v in zip(s.molecule_id, s.smiles)}
    os.chdir(cwd)
    log = buf.getvalue()
    return out, log, err, ns.get('P91H'), ns.get('P91')


def main():
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__   # Kaggle の主プロセスと同じ
    C = cells()
    T = pd.read_parquet(os.path.join(NI, 'tok.parquet'))
    KEY = dict(zip(T.smiles, T.key))
    G = pd.read_parquet(os.path.join(NI, 'per_glarb.parquet')); G['molecule_id'] = G.molecule_id.astype(str)
    fire_exp = set(G[G.prefer_a & G.same_form].molecule_id)
    rnew = dict(zip(G.molecule_id, G.r_new))
    truth = {}
    for dd in ('e180_all1572', 'mb116'):
        t = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', dd, 'truth.parquet'))
        truth.update(dict(zip(t.molecule_id.astype(str), t.key)))

    def rank(toks, tk):
        seen, n = set(), 0
        for s in toks:
            k = KEY.get(s)
            if k is None or k in seen:
                continue
            seen.add(k); n += 1
            if k == tk:
                return n
            if n == 25:
                return None
        return None
    R = dict(rdkit=rdkit.__version__, nb=NB, panels={})
    allrows = {}
    tot = dict(n=0, fire_nb=0, fire_exp=0, fire_mismatch=[], rank_mismatch=[], keep_bad=0, secs=0.0)
    for p in PANELS:
        L = pd.read_parquet(os.path.join(FUN, p, 'lists.parquet'))
        LS = {(v, m): [x for x in s.split(';') if x and x != 'CCO'] for v, m, s in zip(L.variant, L.molecule_id.astype(str), L.smiles.astype(str))}
        mids = sorted({m for v, m in LS if v == 'v4'})
        rows = [(m, LS[('v4', m)], LS[('r2', m)]) for m in mids]
        allrows[p] = (rows, load_gl1(p), load_gl2(p))
        t0 = time.time()
        out, log, err, H, P91 = run(C, rows, allrows[p][1], allrows[p][2], True)
        secs = time.time() - t0
        assert err is None and out is not None, (p, err, log[-2000:])
        assert '[p091] HEALTH_OK' in log, log[-2000:]
        nf = 0
        for m, v4, r2 in rows:
            fired = out[m] != r2
            nf += int(fired)
            if fired != (m in fire_exp):
                tot['fire_mismatch'].append(m)
            elif fired:
                rn = rank(out[m], truth[m]); re_ = rnew[m]
                re_ = None if (re_ is None or (isinstance(re_, float) and math.isnan(re_))) else int(re_)
                if rn != re_:
                    tot['rank_mismatch'].append((m, rn, re_))
        tot['n'] += len(rows); tot['fire_nb'] += nf; tot['fire_exp'] += sum(m in fire_exp for m in mids); tot['secs'] += secs
        R['panels'][p] = dict(n=len(rows), fire=nf, health={k: H[k] for k in ('fire', 'gl_prefers_b', 'no_gl', 'diff_form', 'same_top', 'src1', 'src2',
                                                                              'key_lookup', 'a_was_in_list', 'h3_cov', 'h4_fire_rate', 'seconds')},
                              secs_total=round(secs, 1))
    tot['parity'] = f"{tot['n'] - len(tot['fire_mismatch']) - len(tot['rank_mismatch'])}/{tot['n']}"
    R['hidden'] = tot
    # (b) commit の分岐: 12 分子 (発火 3 を含むよう e180_400 から)
    rows, g1, g2 = allrows['e180_400']
    pick = [r for r in rows if r[0] in fire_exp][:3] + [r for r in rows if r[0] not in fire_exp][:9]
    out, log, err, H, _ = run(C, pick, g1, g2, False, pad=388)   # Web の commit と同じ形 (submission 400 行・te 12 分子)
    R['commit'] = dict(n=len(pick), ok=bool(err is None and out is not None and '[p091] HEALTH_OK' in log), err=err,
                       fire=None if H is None else H['fire'], mode=None if H is None else H['mode'])
    # (c) 故障注入 (e180_400 全部)
    F = {}
    for f, expect_fail in (('f1', True), ('f2', False), ('f3', True)):
        out, log, err, H, _ = run(C, rows, g1, g2, True, fault=f)
        failed = err is not None and out is None
        F[f] = dict(expect_fail=expect_fail, failed=failed, err=err, fire=None if H is None else H.get('fire'),
                    health_line=[l for l in log.split('\n') if 'HEALTH_' in l][:1], ok=(failed == expect_fail))
    R['fault'] = F
    R['pass'] = bool(not tot['fire_mismatch'] and not tot['rank_mismatch'] and R['commit']['ok'] and all(v['ok'] for v in F.values()))
    os.makedirs(EV, exist_ok=True)
    json.dump(R, open(os.path.join(EV, 's1.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(R, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    main()
