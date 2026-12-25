"""PROP-102 段 4 の戻した版 (`submission-p102-s4-i6-rule` の選び方の結果) の I6 (.venv、rdkit 2026.3.3、casmi.metric の key)。

前提 (assert): 戻した版の提出物そのものの MB116・E180 400 の cell 17 の BASE (smoke の capture、psmoke_s4r/<panel>) が、写しの同じ腕の capture
  (s4i/run/<arm>/<panel>) と全分子で keys 60 本・点が一致 → 全段の再生は決定的なので、MB116・E180 の項は p102-s4-i6 の再生 (replay_s4i) の
  その腕の値をそのまま使う (再生の identity: own3d_nodv_q・sub_q が replay_s4 を全分子で再現した)
I6 = 0.10·Δ_c1 + 0.515·Δ_MB(非ペプチド) + 0.385·Δ_E180 (腕 − own3d_nodv_q、点推定) ≥ −0.005
  Δ_c1 = 提出物そのものの jnp_c1 の全セル (psmoke_s4r/jnp_c1) − own3d_nodv_q の c1 (data/processed/p102/c1/own3d_nodv_q)
出力: experiments/evidence/p102-s4r/score.json
usage: P102S_REV=Q CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_s4r_score.py
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p102_s3_score as S  # noqa: E402

MAIN = S.MAIN
PS = S.PS
REV = os.environ['P102S_REV']
ARM = f'rev{REV}'
SM = os.path.join(MAIN, 'processed/p102/psmoke_s4r')
RUN = os.path.join(MAIN, 'processed/p102/s4i/run')
EV = os.path.join(ROOT, 'experiments/evidence/p102-s4r')
LINE = -0.005
CAP = r'''
import json, pickle, sys, numpy as np
v4 = sys.argv[3]; sys.path[:0] = [v4, v4 + '/fe_v4']
def b(w):
    R = json.load(open(w + '/run.json')); c = [c for c in R['cells'] if c.get('capture')]; assert R['ok'] and len(c) == 1, w
    return pickle.load(open(c[0]['capture'], 'rb'))['names']['BASE']
A, B = b(sys.argv[1]), b(sys.argv[2])
assert set(A) == set(B)
mis = [str(m) for m in A if list(A[m][0]) != list(B[m][0]) or list(A[m][1]) != list(B[m][1])]
sd = max((float(np.max(np.abs(np.asarray(A[m][3]) - np.asarray(B[m][3])))) for m in A if len(A[m][3]) and len(A[m][3]) == len(B[m][3])), default=0.0)
print(json.dumps(dict(n=len(A), mismatch=len(mis), score_maxdiff=sd, ex=mis[:5])))
'''


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    v4 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
    cap = {}
    for p in ('mb116', 'e180_400'):
        r = subprocess.run([os.path.join(ROOT, '.venv_fwd/bin/python'), '-c', CAP, os.path.join(SM, p), os.path.join(RUN, ARM, p), v4],
                           capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
        assert r.returncode == 0, r.stderr[-2000:]
        cap[p] = json.loads(r.stdout.strip().splitlines()[-1])
        cap[p]['ok'] = bool(cap[p]['mismatch'] == 0 and cap[p]['score_maxdiff'] <= 1e-6)
    out = dict(rule='submission-p102-s4-i6-rule (戻した版)', revert=REV, arm=ARM, capture_vs_s4i=cap)
    assert all(v['ok'] for v in cap.values()), f'提出物の capture が写しの腕と違う → 再生を回し直す必要 {cap}'
    sc = json.load(open(os.path.join(ROOT, 'experiments/evidence/p102-s4-i6/score.json')))
    assert sc['chosen_revert'] == REV, (sc['chosen_revert'], REV)
    a = sc['arms'][REV]
    PS.SUB = {'base': 'processed/p100/c1/base', 'own3d_nodv_q': 'processed/p102/c1/own3d_nodv_q', 'subr_q': 'processed/p102/psmoke_s4r/jnp_c1',
              'sub_q': 'processed/p102/psmoke_s4/jnp_c1'}
    C = PS.c1_rows()
    c1, _, bc1 = PS.stat(C, 'subr_q', 'own3d_nodv_q')
    c1_full, _, _ = PS.stat(C, 'sub_q', 'own3d_nodv_q')
    c1_vs_full, _, _ = PS.stat(C, 'subr_q', 'sub_q')
    i6 = round(PS.F1 * c1['d'] + a['I6p'], 5)
    s4 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p102-s4/score.json')))['verdict']
    out.update(layers=dict(a['layers'], jnp_c1=dict(n=c1['n'], d=c1['d'], ci=c1['ci'], touched=c1['touched'])), I6p_no_c1=a['I6p'],
               I6=i6, I6_ok=bool(i6 >= LINE), line=LINE,
               c1_full_train_vs_measure=dict(d=c1_full['d'], ci=c1_full['ci']), c1_reverted_vs_full_train=dict(d=c1_vs_full['d'], ci=c1_vs_full['ci'], touched=c1_vs_full['touched']),
               Pc_sub_r=round(s4['Pc_measure_nodv'] + i6, 5), P_keep_sub_r=round(PS.Phi((PS.G_STAR + s4['Pc_measure_nodv'] + i6) / PS.SIG), 3),
               Pc_measure_nodv=s4['Pc_measure_nodv'], Pc_sub_full=s4['Pc_sub'])
    print('[p102 s4r]', json.dumps({k: v for k, v in out.items() if k != 'layers'}, ensure_ascii=False), flush=True)
    print('[p102 s4r] layers', json.dumps(out['layers'], ensure_ascii=False), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'score.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
