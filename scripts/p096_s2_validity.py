"""PROP-096 段 2: p096-s2 の (a) の発火が再生の近似から来ていないかの計器の検査 (ledger p096-s2-validity、規則は数える前に登録済み)。

E180 MH で腕 Q の最終の 25 本から正解が落ちた分子それぞれについて:
 (i)  腕 Q で GL2 (XF の 2 回目の GL、保存物 data/processed/p062/g01/<panel>/gl_work/gl_out.json) の点が欠けた候補が、正解か c19 の 1 位にある
      (XF の対象 = c19 の上位 10 本。p079_replay.run_arm の fake_run_gl と同じく、保存物に無い文字列は None)
 (ii) 合意が引けなかった: 腕 Q の枠の 1 位が p086_agree (AB の枠で作った保存物) の注入 25 本に無い
 (iii) それ以外
参考 (分類には使わない): 正解の文字列の GL・ICE の点 (腕 Q の入力 = 保存物 ∪ 足した点)、none と Q の段ごとの正解の順位。
CPU のみ (.venv、casmi.metric の key)。出力: experiments/evidence/p096-s2/validity.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p096_s2_validity.py
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
RP = os.path.join(MAIN, 'processed/p096/replay')
EV = os.path.join(ROOT, 'experiments/evidence/p096-s2')


def main():
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    R = pd.read_parquet(os.path.join(MAIN, 'processed/p096/s2_per_molecule.parquet'))
    g = R[R.panel.str.startswith('e180') & R.has_mh]
    lost = g[(g.rec_none > 0) & (g.rec_Q == 0)]
    assert len(lost) == 7, len(lost)
    tt = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels/e180_all1572/truth.parquet'))
    TK = dict(zip(tt.molecule_id.astype(str), tt.key))
    kc = {}

    def key(s):
        if s not in kc:
            kc[s] = metric_key(s)
        return kc[s]

    def toks(s):
        return [x for x in str(s).split(';') if x and x != 'CCO']

    def rank(L, tk):
        seen = []
        for s in L:
            k = key(s)
            if k and k not in seen:
                seen.append(k)
                if k == tk:
                    return len(seen)
        return None
    out = []
    cache = {}
    for r in lost.itertuples():
        p, m = r.panel, r.molecule_id
        if p not in cache:
            V = pd.read_parquet(os.path.join(RP, 'replay', p, 'p096_variants.parquet'))
            cache[p] = dict(V={(a, v): dict(zip(x.molecule_id.astype(str), x.smiles.astype(str))) for (a, v), x in V.groupby(['arm', 'variant'])},
                            GL2=json.load(open(os.path.join(MAIN, 'processed/p062/g01', p, 'gl_work/gl_out.json'))),
                            AG=json.load(open(os.path.join(MAIN, 'processed/p086/e2p84/e2k25', p, 'p086_agree.json'))),
                            PCq=json.load(open(os.path.join(RP, 'cands', p, 'pc_abq.json'))),
                            add=json.load(open(os.path.join(RP, 'cands', p, 'missing.json'))))
        C = cache[p]
        tk = TK[m]
        c19 = toks(C['V'][('Q', 'c19')][m])[:10]
        sv = C['GL2'].get(m) or {}
        miss = [s for s in c19 if s not in sv]
        truth_strs = [s for s in c19 if key(s) == tk]
        i_hit = bool(miss) and (any(s in miss for s in truth_strs) or (c19 and c19[0] in miss))
        pq = C['PCq'].get(m) or {}
        top = (pq.get('pc') or [None])[0]
        d = C['AG'].get(str(m))
        ii_hit = bool(top) and not (d and top in d.get('inj', []))
        ranks = {f'{a}_{v}': rank(toks(C['V'][(a, v)][m]), tk) for a in ('none', 'Q') for v in ('v4', 'c19', 'xf', 'post')}
        cls = 'i' if i_hit else ('ii' if ii_hit else 'iii')
        if i_hit and ii_hit:
            cls = 'i+ii'
        out.append(dict(panel=p, molecule_id=m, rr_none=r.rr_none, cls=cls, gl2_missing_in_c19top10=len(miss), truth_in_c19top10=bool(truth_strs),
                        truth_gl2_missing=any(s in miss for s in truth_strs), top1_gl2_missing=bool(c19) and c19[0] in miss,
                        pc_top1_in_agree_inj=not ii_hit, agree_found=bool(d), ranks=ranks))
    n_bad = sum(o['cls'] != 'iii' for o in out)
    from collections import Counter
    res = dict(rule='7 のうち (i) か (ii) が 4 以上 → 計器が無効、3 以下 → 発火は有効', n_lost=len(out), n_i_or_ii=n_bad,
               by_class=dict(Counter(o['cls'] for o in out)),
               verdict='計器が無効 (再生の近似が損を作った)' if n_bad >= 4 else '発火は有効',
               per_molecule='data/processed/p096/s2_validity_per_mol.json (git 外、分子 id を含む)')
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'validity.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    json.dump(out, open(os.path.join(MAIN, 'processed/p096/s2_validity_per_mol.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(res, ensure_ascii=False, default=str, indent=1))
    for o in out:
        print(o['cls'], o['rr_none'], 'gl2_miss', o['gl2_missing_in_c19top10'], 'truth_miss', o['truth_gl2_missing'], 'top1_miss', o['top1_gl2_missing'],
              'agree_inj', o['pc_top1_in_agree_inj'], o['ranks'])


if __name__ == '__main__':
    main()
