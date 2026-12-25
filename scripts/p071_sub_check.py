"""PROP-071: offline smoke の最終 list (提出 NB の文字列で回した部分再生、rank2 の key = metric_identity) を
(1) p045_sub_check の検査 (公式 metric live の e2e・key None・行内 key 重複・stereo 残り) に通し、
(2) gate 0 の new:r150:post (rank2 の key = score_key) と公式 key での正解の順位を分子ごとに比べる (mi の Δ が 0 であることの再確認)。
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p071_sub_check.py
出力: experiments/evidence/p071-nb/sub_check/ (p045 の出力)・experiments/evidence/p071-nb/mi_rank_check.json
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
import p045_sub_check as S

F = 'experiments/evidence/p071-nb/smoke_final.parquet'
S.TARGETS = [('p071_smoke_final', F + ':p71:post', 'local')]
S.OUT = S.ROOT / 'experiments/evidence/p071-nb/sub_check'
_CAND = S.ROOT / 'data/processed/p071/p071_cand_props.parquet'
_orig_to_parquet = pd.DataFrame.to_parquet


def _to_parquet(self, path, *a, **kw):   # p045 の候補の性質表を上書きしない
    if str(path).endswith('p045_cand_props.parquet'):
        path = _CAND
    return _orig_to_parquet(self, path, *a, **kw)


def rank_check():
    from casmi.metric import dedupe_candidates, metric_key, rdkit_version_ok
    import p071_replay as R
    assert rdkit_version_ok()
    sm = pd.read_parquet(os.path.join(ROOT, F))
    out = {}
    for panel, g in sm.groupby('panel'):
        V = pd.read_parquet(os.path.join(R.pdir(panel), 'p071_variants.parquet'))
        ref = dict(zip(*V[V.variant == 'new:r150:post'][['molecule_id', 'smiles']].astype(str).values.T))
        tdir = 'mb116' if panel == 'mb116' else 'e180_all1572'
        truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', tdir, 'truth.parquet'))
        truth = dict(zip(truth.molecule_id.astype(str), truth.key))

        def rk(s, t):
            L = [metric_key(x) for x in dedupe_candidates([x for x in str(s).split(';') if x and x != 'CCO'], 25)]
            return L.index(t) + 1 if t in L else 26
        d = [(m, rk(s, truth[m]), rk(ref[m], truth[m])) for m, s in zip(g.molecule_id.astype(str), g.smiles)]
        out[panel] = dict(n=len(d), rank_diff=sum(a != b for _, a, b in d), examples=[x for x in d if x[1] != x[2]][:5])
    json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p071-nb/mi_rank_check.json'), 'w'), indent=1)
    print('[p071 sub_check] mi rank', json.dumps(out), flush=True)
    assert all(v['rank_diff'] == 0 for v in out.values()), out


if __name__ == '__main__':
    pd.DataFrame.to_parquet = _to_parquet
    S.main()
    rank_check()
