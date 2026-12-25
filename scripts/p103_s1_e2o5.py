"""PROP-103 段 1 O5 (`p103-s1-rule` の群 O5): engine 2 の 1 本目の ranker (a) "pv" (学習行 rank_train.npz) を
自前の学習行 (scripts/p103_s1_o5rows.py、seed 0・1) で学び直した腕の engine 2 の list と合意の表を作る (.venv_fwd)。

型は scripts/p103_s1_e2o6.py (O6) と同じ。違いは dump する X が pv 側 (blocks == ['base']、use_fp=True、31 列) も含むこと:
  stage run  (GPU): e2ag q と同じ入力・置き方で engine 2 を回し直す。RUNNER86 に O6 の hook (ranker (b) の X) と、pv の採点でも
                    窓だけ (_slice) と混ぜた recs の 31 列の X を残す hook を足し、o5_dump.pkl へ (s_ours は engine の中の採点のまま)。
                    出力 data/processed/p103/e2o5/rep/e2k25/<panel>/ (腕 rep)。床 = rep と e2ag q の保存物の差 (list・合意の表)
  stage arms (CPU): dump の pv の X から腕 base (prvsiyan の rank_train.npz) / o5s0 / o5s1 の ranker (a) を engine と同じ手順
                    (fit_pv_rankers: priors (0.30, 0.60) × seeds (0〜3)、CFG.GBM、M == 0 に w1) で学び、s_ours (dump、megayak の行の
                    ranker (b) = 群の isolation) と 0.88 で混ぜ (blend_scores)、lists_from (80 → 40 本、canon_key で dedup) で
                    腕ごとの eng_lists.json と p086_agree.json を書く。
                    identity: 腕 base の s_pv が dump の s_pv (engine の中の採点) と一致・list と合意の表が rep と全分子一致
出力: data/processed/p103/e2o5/<arm>/e2k25/<panel>/{eng_lists.json, p086_agree.json}、evidence experiments/evidence/p103-s1/e2o5_check.json
usage:
  CUDA_VISIBLE_DEVICES=<gpu> CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \
      scripts/p103_s1_e2o5.py --stage run --panel mb116
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p103_s1_e2o5.py --stage arms
"""
from __future__ import annotations

import argparse, json, os, pickle, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p086_e2 as P86  # noqa: E402
import p103_s1_e2ag as AG  # noqa: E402
import p103_s1_e2o6 as E6  # noqa: E402

P5 = P86.P5
P103 = os.path.join(MAIN, 'processed/p103')
OUT = os.path.join(P103, 'e2o5')
EV = os.path.join(ROOT, 'experiments/evidence/p103-s1')
PANELS = ('e180_400', 'mb116')
NPZ = {'base': os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-ranker-features/rank_train.npz'),
       'o5s0': os.path.join(P103, 'o5/rows/seed0/rank_train.npz'),
       'o5s1': os.path.join(P103, 'o5/rows/seed1/rank_train.npz')}

_OLD_PV = """        if list(blocks) == ['base']:
            SC['orig'].append(_score0([_slice(r) for r in recs], rankers, blocks, use_fp))
            return _score0(recs, rankers, blocks, use_fp)
"""
_NEW_PV = """        if list(blocks) == ['base']:
            # [p103 O5] pv の採点でも X を残す (E.score_molecules と同じ式)
            assert XP['blocks'] is None, 'pv の採点が 2 回'
            XP['blocks'] = list(blocks); XP['use_fp'] = bool(use_fp)
            SC['orig'].append(_score_x([_slice(r) for r in recs], rankers, blocks, use_fp, XP['o']))
            return _score_x(recs, rankers, blocks, use_fp, XP['m'])
"""
_OLD_XD = "    XD = dict(o={}, m={}, blocks=None)\n"
_NEW_XD = _OLD_XD + "    XP = dict(o={}, m={}, blocks=None)\n"
_OLD_D = "                           s_ours_o=s_ours_o[mid], s_ours_m=S['ours'][mid])\n"
_NEW_D = "                           s_ours_o=s_ours_o[mid], s_ours_m=S['ours'][mid], Xpo=XP['o'][mid], Xpm=XP['m'][mid])\n"
_OLD_P = "    pickle.dump(dict(mol=D, blocks=XD['blocks'], use_fp=XD['use_fp'], W_A=list(E.RANK.W_A), SEEDS=list(E.RANK.SEEDS),\n" \
         "                     GBM=dict(E.RANK.GBM), w_pv=0.88), open(os.path.join(os.path.dirname(out), 'o6_dump.pkl'), 'wb'), protocol=4)\n"
_NEW_P = "    assert XP['blocks'] == ['base'] and XP['use_fp'] is True, ('pv の X', XP['blocks'])\n" \
         "    pickle.dump(dict(mol=D, blocks=XD['blocks'], use_fp=XD['use_fp'], W_A=list(E.RANK.W_A), SEEDS=list(E.RANK.SEEDS),\n" \
         "                     GBM=dict(E.RANK.GBM), w_pv=0.88, pv_blocks=XP['blocks'], pv_GBM=dict(E.CFG.GBM)),\n" \
         "                open(os.path.join(os.path.dirname(out), 'o5_dump.pkl'), 'wb'), protocol=4)\n"


def runner_o5() -> str:
    s = E6.runner_o6()
    for a, b in ((_OLD_PV, _NEW_PV), (_OLD_XD, _NEW_XD), (_OLD_D, _NEW_D), (_OLD_P, _NEW_P)):
        assert s.count(a) == 1, ('runner の置き換え箇所', a[:60])
        s = s.replace(a, b)
    s = s.replace("print('[p103 o6] dump'", "print('[p103 o5] dump'")
    compile(s.replace('__WORKERS__', '4'), 'runner_o5', 'exec')
    return s


def stage_run(panel: str) -> dict:
    AG.OUT = OUT
    out, Q = AG.setup('rep', panel)      # e2ag と同じ置き方 (出力先だけ e2o5/rep)
    inj = AG.frame_lists('q', panel)
    P5.RUNNER = runner_o5()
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
    assert '[p103 o5] dump' in lg, 'dump の hook が走っていない'
    res = json.load(open(os.path.join(work, 'eng_lists.json')))
    ag = json.load(open(os.path.join(work, 'p086_agree.json')))
    ref = json.load(open(os.path.join(P103, 'e2ag/q/e2k25', panel, 'eng_lists.json')))
    agr = json.load(open(os.path.join(P103, 'e2ag/q/e2k25', panel, 'p086_agree.json')))
    chk = dict(panel=panel, secs=meta['secs'], n=len(res), n_ref=len(ref), n_agree=len(ag), inj=meta['inj'],
               floor_list_mismatch=sum(res.get(m) != ref.get(m) for m in set(res) | set(ref)),
               floor_agree_mismatch=sum(ag.get(m) != agr.get(m) for m in set(ag) | set(agr)))
    json.dump(chk, open(os.path.join(work, 'p103_check.json'), 'w'), indent=1)
    print('[p103 e2o5 run]', json.dumps(chk, ensure_ascii=False), flush=True)
    return chk


def stage_arms(panels) -> dict:
    import numpy as np
    eng = os.path.join(OUT, 'rep/e2k25', panels[0], 'eng')
    sys.path.insert(0, eng)
    import casmi_engine as E
    E6.E_ = E                                  # E6._lists が canon_key を引く
    dumps = {p: pickle.load(open(os.path.join(OUT, 'rep/e2k25', p, 'o5_dump.pkl'), 'rb')) for p in panels}
    d0 = dumps[panels[0]]
    assert d0['pv_blocks'] == ['base'] and d0['pv_GBM'] == dict(E.CFG.GBM), (d0['pv_blocks'], d0['pv_GBM'])
    rep = {p: dict(lists=json.load(open(os.path.join(OUT, 'rep/e2k25', p, 'eng_lists.json'))),
                   agree=json.load(open(os.path.join(OUT, 'rep/e2k25', p, 'p086_agree.json')))) for p in panels}
    ck = {}
    out = dict(pv_blocks=d0['pv_blocks'], arms={})
    for arm, path in NPZ.items():
        t0 = time.time()
        z = np.load(path)
        Xt, Yt, Mt = z['X'], z['Y'], z['M']
        assert Xt.shape[1] == 31 == d0['mol'][next(iter(d0['mol']))]['Xpm'].shape[1] and Yt.sum() > 0
        # fit_pv_rankers と同じ: priors (0.30, 0.60) × seeds (0, 1, 2, 3)、CFG.GBM
        rk = [E._hgb(Xt, Yt, np.where(Mt == 0, w1, 1.0 - w1), sd, d0['pv_GBM']) for w1 in (0.30, 0.60) for sd in (0, 1, 2, 3)]
        oa = dict(npz=path, rows=int(len(Yt)), secs_fit=round(time.time() - t0), panels={})
        for p in panels:
            M = dumps[p]['mol']
            res, agree, maxdev = {}, {}, 0.0
            for mid, d in M.items():
                so = np.mean([m.predict_proba(d['Xpo'])[:, 1] for m in rk], axis=0)
                sm = np.mean([m.predict_proba(d['Xpm'])[:, 1] for m in rk], axis=0)
                if arm == 'base':
                    maxdev = max(maxdev, float(np.abs(so - d['s_pv_o']).max()), float(np.abs(sm - d['s_pv_m']).max()))
                blo = E.blend_scores({0: so}, {0: d['s_ours_o']}, d0['w_pv'])[0]
                blm = E.blend_scores({0: sm}, {0: d['s_ours_m']}, d0['w_pv'])[0]
                res[mid] = E6._lists(d['smiles'][:d['n_orig']], blo, ck)
                if d['inj']:
                    mix = E6._lists(d['smiles'], blm, ck)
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
                op['max_abs_dev_s_pv'] = maxdev
                assert maxdev < 1e-6 and op['list_mismatch_vs_rep'] == 0 and op['agree_mismatch_vs_rep'] == 0, \
                    f'identity: 腕 base が rep と違う {p} {op}'
            else:
                assert op['list_mismatch_vs_rep'] > 0, f'{arm} {p}: list が rep と 1 分子も違わない (配線)'
            oa['panels'][p] = op
            print(f'[p103 e2o5 arms] {arm} {p}', json.dumps(op, ensure_ascii=False), flush=True)
        out['arms'][arm] = oa
    out['floor'] = {p: json.load(open(os.path.join(OUT, 'rep/e2k25', p, 'p103_check.json'))) for p in panels}
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'e2o5_check.json'), 'w'), indent=1, ensure_ascii=False)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['run', 'arms', 'check'], required=True)
    ap.add_argument('--panel', choices=list(PANELS), action='append')
    a = ap.parse_args()
    ps = a.panel or list(PANELS)
    if a.stage == 'check':
        s = runner_o5(); print(len(s), "XP['o']" in s, 'o5_dump.pkl' in s); sys.exit(0)
    if a.stage == 'run':
        for p in ps:
            if os.path.exists(os.path.join(OUT, 'rep/e2k25', p, 'p103_check.json')):
                print(f'[p103 e2o5] {p}: 済み → 飛ばす', flush=True)
                continue
            stage_run(p)
    else:
        stage_arms(ps)
