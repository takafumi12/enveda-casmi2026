"""PROP-099 class 1 の模擬 (jnp_c1、最終の水準)。規則 ledger `p099-c1-rule`。基盤は main の PROP-096 (§8.2 (h)): scripts/p096_nbrun.py・p096_c1_score.py。

stage mknb  : 腕 M の NB = 本線 casmi26-p097-src の NB の cell 4 (PubChem の枠) の `PC = json.load(...)` の直後で、PC を手元で作った枠
              (scripts/p099_frame.py --panel jnp_c1 --tag _c1 の w 0.3 = ABQ) に差し替える。w 0 の枠 (AB) が runner の出力と全分子一致を NB の中で assert。
              出力 data/processed/p099/c1/{casmi26-p099c1.ipynb, frame_M.json}
stage score : p096_c1_score を腕 none (data/processed/p096/c1/none、同じ NB sha256 c83a4a3a) と M で回し (出力先は p099)、
              触った分子 = 最終の 25 本の公式 key の列が変わった分子 を数えて拒否の線を読む → experiments/evidence/p099-c1/score.json
usage:
  .venv/bin/python scripts/p099_c1.py --stage mknb
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p099_c1.py --stage score
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
MAIN_ROOT = os.path.dirname(MAIN)
W = os.path.join(MAIN, 'processed/p099/c1')
EV = os.path.join(ROOT, 'experiments/evidence/p099-c1')
NB97 = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p097-src/casmi26-p097.ipynb')
NB97_SHA = 'c83a4a3afdb05cda5cb750e0245657091b8195a793bfa94cc7b04425ba15b287'
WSTAR = '0.3'
ANCHOR = "    PC = json.load(open('/kaggle/working/pc_lists.json'))\n"


def stage_mknb():
    assert hashlib.sha256(open(NB97, 'rb').read()).hexdigest() == NB97_SHA, '本線の NB が none の run と違う'
    F = json.load(open(os.path.join(MAIN, 'processed/p099/frame/jnp_c1_c1.json')))
    assert F['meta']['list_mismatch_w0'] == 0, F['meta']
    AB = {m: r['arms']['0.0']['pc'] for m, r in F['mol'].items() if r.get('arms')}
    Q = {m: {k: r['arms'][WSTAR][k] for k in ('pc', 'pc_fz', 'pc_keys', 'S', 'top_pop')} for m, r in F['mol'].items() if r.get('arms')}
    os.makedirs(W, exist_ok=True)
    fp = os.path.join(W, 'frame_M.json')
    json.dump(dict(AB=AB, ABQ=Q, w=WSTAR), open(fp, 'w'))
    snip = (f"    # [PROP-099 腕 M] 枠の 2 段目に {WSTAR}·msa_z (class 1 の模擬用に手元で作った枠に差し替え、S は msa なし)\n"
            f"    _p099 = json.load(open({fp!r}))\n"
            "    _p099_bad = [m for m, v in _p099['AB'].items() if m in PC and PC[m].get('pc', []) != v]\n"
            "    assert not _p099_bad and len(_p099['AB']) >= 0.9 * len(PC), ('p099: w 0 の枠が runner と違う', len(_p099_bad), len(_p099['AB']), len(PC))\n"
            "    _p099_n = 0\n"
            "    for _m, _v in _p099['ABQ'].items():\n"
            "        if _m in PC:\n"
            "            PC[_m].update(_v); _p099_n += 1\n"
            "    json.dump(PC, open('/kaggle/working/pc_lists.json', 'w'))\n"
            "    print('[p099] PC を差し替え', _p099_n, '分子 /', len(PC), flush=True)\n"
            "    assert _p099_n > 0\n")
    nb = json.load(open(NB97))
    hit = 0
    for c in nb['cells']:
        if c['cell_type'] != 'code':
            continue
        src = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
        k = src.count(ANCHOR)
        if k:
            hit += k
            src = src.replace(ANCHOR, ANCHOR + snip)
            c['source'] = src
    assert hit == 1, hit
    out = os.path.join(W, 'casmi26-p099c1.ipynb')
    json.dump(nb, open(out, 'w'), ensure_ascii=False, indent=1)
    print('[p099 mknb]', out, '分子', len(Q), flush=True)


def stage_score():
    import numpy as np
    import pandas as pd
    sys.path.insert(0, os.path.join(MAIN_ROOT, 'scripts'))
    import p096_c1_score as S
    from casmi.metric import metric_key
    nl = os.path.join(W, 'none')
    if not os.path.exists(nl):
        os.symlink(os.path.realpath(os.path.join(MAIN, 'processed/p096/c1/none')), nl)
    S.W = W
    S.EV = EV
    S.REL['M'] = 150.0          # 昇格の閾値は本線と同じ (S は msa を含めない点)
    sys.argv = [sys.argv[0], '--arms', 'none,M']
    S.main()
    res = json.load(open(os.path.join(EV, 'score.json')))
    tr = pd.read_parquet(os.path.join(S.COMP, 'truth.parquet'))
    mids = sorted(tr.molecule_id.astype(str))
    L = {}
    for arm in ('none', 'M'):
        sub = pd.read_csv(os.path.join(S.wk(arm), 'submission.csv'))
        L[arm] = dict(zip(sub.molecule_id.astype(str), sub.smiles.fillna('').astype(str)))
    kc = {}

    def keys(x):
        out = []
        for s_ in x.split(';'):
            if s_ not in kc:
                kc[s_] = metric_key(s_)
            k = kc[s_]
            if k and k not in out:
                out.append(k)
        return out[:25]
    touched = sum(keys(L['M'][m]) != keys(L['none'][m]) for m in mids)
    d = res['arms']['M']['delta']
    reject = bool(touched >= 10 and d['ci95'][1] < 0)
    res['p099'] = dict(touched_final25_keys=int(touched), delta=d['mrr25'], ci95=d['ci95'], reject=reject,
                       rule='触った分子 (最終の 25 本が公式 key で変わった分子) >= 10 かつ paired 95% CI の上端 < 0 なら拒否 (p099-c1-rule)')
    json.dump(res, open(os.path.join(EV, 'score.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res['p099'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['mknb', 'score'])
    a = ap.parse_args()
    stage_mknb() if a.stage == 'mknb' else stage_score()
