"""PROP-129 段 3 (11-06): PROP-131 の改修 (p131_patch_nb) と発火の線 0.6 → 0.9 を当てた NB の smoke (data/processed/p129/smoke) と、
改修の前の smoke 2 回目 (data/processed/p129/smoke_pre131、NB 4ee2d333) の /kaggle/working の出力を比べる。

器は scripts/p131_i1.pair (PROP-131 の I1、rules_amend2 の解読した比較) をそのまま使い、比べる file に p129/ (lists.json・info.parquet・ctab.parquet) を足す。
司令の条件 (PROP-131 の 11-05 と同じ): 答えの file の strict (byte の hash) が 1 つでも違えば不通過。答えの file =
  p131_i1_cond.ANS (submission*.csv・eng_lists*.json・pc_lists*.json・p125/*・p128/*・p085_inj.pkl・p086_*.json・p096_qz.npz、gl/ice_add の meta を除く) + p129/*
例外は 1 つだけ名指しで: jnp_c1 の submission.csv は旧で健全性 (発火の線 0.6) が消した。新の submission は I4 (p129_identity --sub) で destereo(on) と一致し、
  on (p129/lists.json) が旧と byte 一致なら、旧が線 0.9 なら書いたはずの submission と同じ (jnp_c1_submission に記録)
出力: experiments/evidence/p129-smoke/i1_pre131.json (hash と差の key だけ、分子ごとの表は書かない)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p129_i1.py [run ...]
"""
import json, sys
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WT / 'scripts'))
import p131_i1 as I  # noqa: E402
import p131_i1_cond as C  # noqa: E402

P = (WT / 'data').resolve() / 'processed'
OLD, NEW = P / 'p129/smoke_pre131', P / 'p129/smoke'
EV = WT / 'experiments/evidence/p129-smoke'
RUNS = ['visible', 'jnp_c1', 'e180_400', 'rest_0', 'rest_1', 'rest_2', 'mb32']
I.PATS = list(I.PATS) + ['p129/**/*']
ANS = list(C.ANS) + ['p129/*']
C.ANS = ANS


def main():
    runs = sys.argv[1:] or RUNS
    res = {}
    for L in runs:
        wo, wn = OLD / L / 'kroot/kaggle/working', NEW / L / 'kroot/kaggle/working'
        roots = [str(OLD / L), str(NEW / L)]
        v = I.pair(wo, wn, roots, L)
        ans_diff = [d for d in v['diff'] if C.is_ans(d['f'])]
        exc = []
        if L == 'jnp_c1':
            exc = [d for d in ans_diff if d['f'] == 'submission.csv' and d['why'] == '片方に無い' and not d['old'] and d['new']]
            ans_diff = [d for d in ans_diff if d not in exc]
        n_ans = sum(1 for f in I.files(wn) if C.is_ans(f))
        p129_files = sorted(f for f in I.files(wn) if f.startswith('p129/'))
        assert len(p129_files) >= 3, ('p129/ の file が足りない (読み込みの失敗)', L, p129_files)
        v.update(n_answer_files=n_ans, p129_files=p129_files, answer_strict_diff=[d['f'] for d in ans_diff],
                 answer_strict_all_same=len(ans_diff) == 0, non_answer_strict_diff=[d['f'] for d in v['diff'] if not C.is_ans(d['f'])],
                 exception=[d['f'] for d in exc])
        v['pass_cond'] = bool(v['answer_strict_all_same'] and v['pass_v2'] if not exc else
                              v['answer_strict_all_same'] and all(d.get('decoded_same') for d in v['diff'] if d not in exc) and v['p059_ok'])
        res[L] = v
    out = dict(old=str(OLD), new=str(NEW), answer_patterns=ANS, runs=res,
               rule='司令の条件: 答えの file の strict が 1 つでも違えば不通過 (pass_cond)。答えでない file は rules_amend2 の解読した比較 (pass_v2)',
               jnp_c1_submission=('旧 (線 0.6) は jnp_c1 の健全性で submission.csv を消した。新の submission は I4 (sub.json) で destereo(on) と一致し、'
                                  'on は p129/lists.json の strict で旧と同じ → 旧が線 0.9 なら書いたはずの submission と同じ'),
               pass_cond=all(v['pass_cond'] for v in res.values()), pass_strict=all(v['pass_'] for v in res.values()))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(EV / 'i1_pre131.json', 'w'), indent=1, ensure_ascii=False)
    for L, v in res.items():
        print(L, 'cond', v['pass_cond'], 'strict', v['pass_'], 'v2', v['pass_v2'], v['same'], '/', v['n_files'], 'ans', v['n_answer_files'],
              'ans_diff', v['answer_strict_diff'], 'non_ans', v['non_answer_strict_diff'][:6], 'exc', v['exception'], v['p131']['mode'])
    print('[p129 i1] pass_cond', out['pass_cond'], 'pass_strict', out['pass_strict'], flush=True)
    return 0 if out['pass_cond'] else 1


if __name__ == '__main__':
    sys.exit(main())
