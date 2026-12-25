"""PROP-103 段 1 O6 (`p103-s1-rule` の群 O6): engine 2 の 2 本目の ranker (b) (= "ours"、学習行 sim_rank_rows_nofp.npz) を
自前の模擬の行 (scripts/p103_s1_o6rows.py、seed 0・1) で学び直した腕の engine 2 の list と合意の表を作る (.venv_fwd)。

型は scripts/p103_s1_e2ag.py の腕 q (= 再生の base_ag の engine 2、pool は v2 のまま = 群の isolation)。
  stage run  (GPU): e2ag q と同じ入力・置き方で engine 2 を回し直す。runner (p086_e2.RUNNER86) に dump の hook を足す:
                    ranker (b) の採点 (blocks ≠ ['base']) で、窓だけ (_slice) と混ぜた recs の 51 列の X を、pv (blocks == ['base']) は
                    s_pv を、候補の SMILES・n_orig・注入の SMILES と一緒に o6_dump.pkl へ。list の作り方・採点は runner と同じ。
                    出力 data/processed/p103/e2o6/rep/e2k25/<panel>/ (腕 rep)。床 = rep と e2ag q の保存物の差 (list・合意の表)
  stage arms (CPU): dump の X から腕 base (megayak の npz) / o6s0 / o6s1 の ranker (b) を engine と同じ手順
                    (fit_rankers: W_A (0.35, 0.55) × seed (0, 1)、RANK.GBM) で学び、s_pv と 0.88 で混ぜ (blend_scores)、
                    lists_from (80 → 40 本、canon_key で dedup) で腕ごとの eng_lists.json と p086_agree.json を書く。
                    identity: 腕 base の s_ours が dump の s_ours (engine の中の採点) と一致・list と合意の表が rep と全分子一致
出力: data/processed/p103/e2o6/<arm>/e2k25/<panel>/{eng_lists.json, p086_agree.json}、evidence experiments/evidence/p103-s1/e2o6_check.json
usage:
  CUDA_VISIBLE_DEVICES=<gpu> CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \
      scripts/p103_s1_e2o6.py --stage run --panel mb116
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p103_s1_e2o6.py --stage arms
"""
from __future__ import annotations

import argparse, json, os, pickle, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p086_e2 as P86  # noqa: E402
import p103_s1_e2ag as AG  # noqa: E402

P5 = P86.P5
P103 = os.path.join(MAIN, 'processed/p103')
OUT = os.path.join(P103, 'e2o6')
EV = os.path.join(ROOT, 'experiments/evidence/p103-s1')
PANELS = ('e180_400', 'mb116')
NPZ = {'base': os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-simulated-ranker-rows/sim_rank_rows_nofp.npz'),
       'o6s0': os.path.join(P103, 'o6/rows/seed0/sim_rank_rows_nofp.npz'),
       'o6s1': os.path.join(P103, 'o6/rows/seed1/sim_rank_rows_nofp.npz')}

_OLD = """    def _score2(recs, rankers, blocks, use_fp):
        SC['orig'].append(_score0([_slice(r) for r in recs], rankers, blocks, use_fp))
        return _score0(recs, rankers, blocks, use_fp)
"""
_NEW = """    XD = dict(o={}, m={}, blocks=None)

    def _score_x(recs, rankers, blocks, use_fp, store):
        # [p103 O6] E.score_molecules と同じ式で、X を store に残す
        out = {}
        for r in recs:
            if not len(r['cand']):
                continue
            rr = r if use_fp else dict(r, zlog=None)
            cfp = E.pool_fps(r['cand'])
            Xm = np.hstack([E.BLOCKS[b](rr, cfp) for b in blocks]).astype(np.float32)
            store[r['mid']] = Xm
            out[r['mid']] = np.mean([m.predict_proba(Xm)[:, 1] for m in rankers], axis=0)
        return out

    def _score2(recs, rankers, blocks, use_fp):
        if list(blocks) == ['base']:
            SC['orig'].append(_score0([_slice(r) for r in recs], rankers, blocks, use_fp))
            return _score0(recs, rankers, blocks, use_fp)
        assert XD['blocks'] is None, 'ranker (b) の採点が 2 回'
        XD['blocks'] = list(blocks); XD['use_fp'] = bool(use_fp)
        SC['orig'].append(_score_x([_slice(r) for r in recs], rankers, blocks, use_fp, XD['o']))
        return _score_x(recs, rankers, blocks, use_fp, XD['m'])
"""
_OLD2 = "    json.dump(agree, open(agree_out, 'w'))\n"
_NEW2 = _OLD2 + """    # [p103 O6] dump: 腕ごとの ranker (b) をこの X で学び直して list と合意の表を作る
    D = {}
    for r in recs:
        mid = r['mid']
        if mid not in XD['m']:
            continue
        d = X['inj'].get(str(mid))
        n = d['n_orig'] if (d and d['idx']) else len(r['cand'])
        D[str(mid)] = dict(smiles=[str(s) for s in P['smiles'][r['cand']]], n_orig=int(n),
                           inj=[P['smiles'][i] for i in d['idx']] if (d and d['idx']) else None,
                           Xo=XD['o'][mid], Xm=XD['m'][mid], s_pv_o=s_pv_o[mid], s_pv_m=S['pv'][mid],
                           s_ours_o=s_ours_o[mid], s_ours_m=S['ours'][mid])
        assert len(D[str(mid)]['Xo']) == n and len(D[str(mid)]['Xm']) == len(r['cand'])
    assert D and XD['blocks'], 'dump が空'
    pickle.dump(dict(mol=D, blocks=XD['blocks'], use_fp=XD['use_fp'], W_A=list(E.RANK.W_A), SEEDS=list(E.RANK.SEEDS),
                     GBM=dict(E.RANK.GBM), w_pv=0.88), open(os.path.join(os.path.dirname(out), 'o6_dump.pkl'), 'wb'), protocol=4)
    print('[p103 o6] dump', len(D), 'molecules blocks', XD['blocks'], flush=True)
"""


def runner_o6() -> str:
    s = P86.RUNNER86
    assert s.count(_OLD) == 1 and s.count(_OLD2) == 1, 'RUNNER86 の置き換え箇所'
    s = s.replace(_OLD, _NEW).replace(_OLD2, _NEW2)
    compile(s.replace('__WORKERS__', '4'), 'runner_o6', 'exec')
    return s


def stage_run(panel: str) -> dict:
    AG.OUT = OUT
    out, Q = AG.setup('rep', panel)      # e2ag と同じ置き方 (出力先だけ e2o6/rep)
    inj = AG.frame_lists('q', panel)
    P5.RUNNER = runner_o6()
    P5.OUT = out

    def _inj(panel_, arm_, comp):
        import pandas as pd
        mids = sorted(set(pd.read_parquet(os.path.join(comp, 'test.parquet')).molecule_id.astype(str)))
        assert sum(m in inj for m in mids) > 0.9 * len(mids), (panel_, len(inj), len(mids))
        return {m: inj.get(m, []) for m in mids}
    P5.inj_lists = _inj
    meta = P5.run('e2k25', panel)
    work = os.path.join(out, 'e2k25', panel)
    lg = open(os.path.join(work, 'eng_runner.log')).read()
    n = re.findall(r"\+ PubChemLite CC0 ([0-9,]+) new structures", lg)
    assert 'PubChemLite CC0 skipped' not in lg and len(n) == 1 and int(n[0].replace(',', '')) == Q.N_PCNEW, ('PCL の読み込み', n)
    assert '[p103 o6] dump' in lg, 'dump の hook が走っていない'
    res = json.load(open(os.path.join(work, 'eng_lists.json')))
    ag = json.load(open(os.path.join(work, 'p086_agree.json')))
    ref = json.load(open(os.path.join(P103, 'e2ag/q/e2k25', panel, 'eng_lists.json')))
    agr = json.load(open(os.path.join(P103, 'e2ag/q/e2k25', panel, 'p086_agree.json')))
    chk = dict(panel=panel, secs=meta['secs'], n=len(res), n_ref=len(ref), n_agree=len(ag), inj=meta['inj'],
               floor_list_mismatch=sum(res.get(m) != ref.get(m) for m in set(res) | set(ref)),
               floor_agree_mismatch=sum(ag.get(m) != agr.get(m) for m in set(ag) | set(agr)))
    json.dump(chk, open(os.path.join(work, 'p103_check.json'), 'w'), indent=1)
    print('[p103 e2o6 run]', json.dumps(chk, ensure_ascii=False), flush=True)
    return chk


def _lists(sm, sc, ck, n=40):
    import numpy as np
    order = np.argsort(-sc, kind='mergesort')[:80]
    smis, keys, seen = [], [], set()
    for c in order:
        s = sm[c]
        if s not in ck:
            ck[s] = E_.canon_key(s)
        k = ck[s]
        if k is None or k in seen:
            continue
        seen.add(k); smis.append(s); keys.append(k)
        if len(smis) >= n:
            break
    return dict(smiles=smis, keys=keys)


E_ = None


def stage_arms(panels) -> dict:
    import numpy as np
    global E_
    eng = os.path.join(OUT, 'rep/e2k25', panels[0], 'eng')
    sys.path.insert(0, eng)
    import casmi_engine as E   # 同じ engine の関数 (canon_key・blend_scores・_hgb)
    E_ = E
    dumps = {p: pickle.load(open(os.path.join(OUT, 'rep/e2k25', p, 'o6_dump.pkl'), 'rb')) for p in panels}
    d0 = dumps[panels[0]]
    for p in panels:
        assert dumps[p]['blocks'] == d0['blocks'] and dumps[p]['W_A'] == d0['W_A'] and dumps[p]['SEEDS'] == d0['SEEDS']
    assert d0['use_fp'] is False and d0['blocks'] == ['base', 'libx', 'anapol', 'fragx'], d0['blocks']
    rep = {p: dict(lists=json.load(open(os.path.join(OUT, 'rep/e2k25', p, 'eng_lists.json'))),
                   agree=json.load(open(os.path.join(OUT, 'rep/e2k25', p, 'p086_agree.json')))) for p in panels}
    ck = {}
    out = dict(blocks=d0['blocks'], arms={})
    for arm, path in NPZ.items():
        t0 = time.time()
        z = np.load(path, allow_pickle=True)
        assert [str(b) for b in z['blocks']] == d0['blocks'], (arm, z['blocks'])
        Xt, Yt, St = z['X'], z['Y'], z['S']
        assert Xt.shape[1] == d0['mol'][next(iter(d0['mol']))]['Xm'].shape[1] and Yt.sum() > 0
        rk = [E._hgb(Xt, Yt, np.where(St == 0, wA, 1.0 - wA), sd, d0['GBM']) for wA in d0['W_A'] for sd in d0['SEEDS']]
        oa = dict(npz=path, rows=int(len(Yt)), secs_fit=round(time.time() - t0), panels={})
        for p in panels:
            M = dumps[p]['mol']
            res, agree, maxdev = {}, {}, 0.0
            for mid, d in M.items():
                so = np.mean([m.predict_proba(d['Xo'])[:, 1] for m in rk], axis=0)
                sm = np.mean([m.predict_proba(d['Xm'])[:, 1] for m in rk], axis=0)
                if arm == 'base':
                    maxdev = max(maxdev, float(np.abs(so - d['s_ours_o']).max()), float(np.abs(sm - d['s_ours_m']).max()))
                blo = E.blend_scores({0: d['s_pv_o']}, {0: so}, d0['w_pv'])[0]
                blm = E.blend_scores({0: d['s_pv_m']}, {0: sm}, d0['w_pv'])[0]
                res[mid] = _lists(d['smiles'][:d['n_orig']], blo, ck)
                if d['inj']:
                    mix = _lists(d['smiles'], blm, ck)
                    s = set(d['inj'])
                    agree[mid] = dict(inj=d['inj'], rank={x: i + 1 for i, x in enumerate(mix['smiles']) if x in s})
            od = os.path.join(OUT, arm, 'e2k25', p)
            os.makedirs(od, exist_ok=True)
            json.dump(res, open(os.path.join(od, 'eng_lists.json'), 'w'))
            json.dump(agree, open(os.path.join(od, 'p086_agree.json'), 'w'))
            R, A = rep[p]['lists'], rep[p]['agree']
            op = dict(n=len(res), n_agree=len(agree),
                      list_mismatch_vs_rep=sum(res.get(m) != R.get(m) for m in set(res) | set(R)),
                      agree_mismatch_vs_rep=sum(agree.get(m) != A.get(m) for m in set(agree) | set(A)),
                      top1_key_changed_vs_rep=sum(res[m]['keys'][:1] != R.get(m, {}).get('keys', [])[:1] for m in res),
                      keyset_changed_vs_rep=sum(set(res[m]['keys']) != set(R.get(m, {}).get('keys', [])) for m in res))
            if arm == 'base':
                op['max_abs_dev_s_ours'] = maxdev
                assert maxdev < 1e-6 and op['list_mismatch_vs_rep'] == 0 and op['agree_mismatch_vs_rep'] == 0, \
                    f'identity: 腕 base が rep と違う {p} {op}'
            else:
                assert op['list_mismatch_vs_rep'] > 0, f'{arm} {p}: list が rep と 1 分子も違わない (配線)'
            oa['panels'][p] = op
            print(f'[p103 e2o6 arms] {arm} {p}', json.dumps(op, ensure_ascii=False), flush=True)
        out['arms'][arm] = oa
    out['floor'] = {p: json.load(open(os.path.join(OUT, 'rep/e2k25', p, 'p103_check.json'))) for p in panels}
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'e2o6_check.json'), 'w'), indent=1, ensure_ascii=False)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['run', 'arms', 'check'], required=True)
    ap.add_argument('--panel', choices=list(PANELS), action='append')
    a = ap.parse_args()
    ps = a.panel or list(PANELS)
    if a.stage == 'check':
        print(runner_o6()[:200]); sys.exit(0)
    if a.stage == 'run':
        for p in ps:
            if os.path.exists(os.path.join(OUT, 'rep/e2k25', p, 'p103_check.json')):
                print(f'[p103 e2o6] {p}: 済み → 飛ばす', flush=True)
                continue
            stage_run(p)
    else:
        stage_arms(ps)
