"""PROP-032: B (PROP-031 の hus420 複製、提出版 14 セル) に移植 arm を 1 つ足した NB を作る。

土台は scripts/p031_make_nb.py --mode submit の出力そのもの (= Web の fork-of-casmi26-p031-hus420-full v3 と同じ 14 セル)。
その 14 セルは sha256 で無改変を assert し、arm のセル (先頭が '# [PROP-032 追加') だけを差す。
  a1: config (元の cell 1) の直後に POST_ICE_LAM = 0.0 / fusion の直後に配線検査 (R3: λ0 の出力 == 段 C の ICE を {} にした出力)
usage: .venv/bin/python scripts/p032_make_nb.py --arm a1 --out <dir> --slug <kernel slug>
"""
import argparse, hashlib, json, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p031_make_nb as p031
from p032_guard import GUARD_CELL

TAG = '# [PROP-032 追加'

A1_CFG = '''# [PROP-032 追加] arm a1: 融合後 (段 C) の ICE を止める (= A (b421) の CELL19_ICE=False、PROP-029 で +0.0185)
# 段 A・PubChem list の ICE/GL、段 C の GL はそのまま。library 一致 (ICE_LAM_LIB=0) の分子は元から 0 なので、変わるのは lib_max < 0.9 の分子だけ
CFG['POST_ICE_LAM'] = 0.0
CFG['VERSION'] = CFG['VERSION'] + '+p032a1'
print('[p032] arm a1 POST_ICE_LAM', CFG['POST_ICE_LAM'])
'''

A1_CHECK = '''# [PROP-032 追加] a1 の配線検査 (R3)。採点の経路は変えない (submission.csv には触らない)
# 可視 test は全分子が library 一致で段 C の ICE は元から 0 → library の gate を外して fusion_core を 3 回回す:
#   (a) POST_ICE_LAM=None (元の B)  (b) POST_ICE_LAM=0.0 (本 arm)  (c) 段 C の ICE の dict だけ {} (= A の CELL19_ICE=False)
# assert: (b') == (c) (A と同じ部品を入れた。b' = (b) の段 C を tie_eps=0 で回したもの)、ICE の点がある分子が 3 以上なら (a) != (b)
# (b) と (c) の差は gl_fuse.rerank_multi の tie_eps (1e-9) の丸めだけ: λ0 の ICE 列が残ると「有効な列 2 本」になり、
# 理論上ちょうど同点 (例: 2 本のグループで GL が RRF と真逆) を丸めて今の順 (RRF の順) に保つ。A は浮動小数の誤差で決まる。
# B の commit dump の 12 分子で 1 分子 (m_043e86 の 22 位) がこれ (experiments/evidence/p032-a1/test_a1_check.py)
_SENT = 0.123456789          # (c) の段 C の呼び出しを λ で見分ける (段 A は ICE_LAM=1.0、PubChem list も同じ)
class _IceC:
    def __init__(self, m): self.m = m
    def __getattr__(self, k): return getattr(self.m, k)
    def rerank(self, smis, keys, scs, forms, ice, lam=0.5, top_n=60, **kw):
        if lam == _SENT: ice, lam = {}, 1.0
        return self.m.rerank(smis, keys, scs, forms, ice, lam=lam, top_n=top_n, **kw)
class _GlC:
    def __init__(self, m): self.m = m
    def __getattr__(self, k): return getattr(self.m, k)
    def rerank_multi(self, smis, keys, scs, forms, dicts, lams, top_n=60, **kw):
        if len(lams) and lams[0] == _SENT: dicts, lams = [{}] + list(dicts[1:]), [1.0] + list(lams[1:])
        return self.m.rerank_multi(smis, keys, scs, forms, dicts, lams, top_n=top_n, **kw)
class _GlT:                  # (b'): 段 C (λ_ICE = 0.0 で呼ばれる) だけ tie_eps=0
    def __init__(self, m): self.m = m
    def __getattr__(self, k): return getattr(self.m, k)
    def rerank_multi(self, smis, keys, scs, forms, dicts, lams, top_n=60, **kw):
        if len(lams) and lams[0] == 0.0: kw = dict(kw, tie_eps=0)
        return self.m.rerank_multi(smis, keys, scs, forms, dicts, lams, top_n=top_n, **kw)
def _a1_run(post, im, gm):
    _c = dict(CFG, ICE_LAM_LIB=None, GL_LAM_LIB=None, POST_ICE_LAM=post)
    _s, _st = fusion_core.build_submission(BASE, PC, ENG, ICE_SCORES, GL_SCORES, _c, MOL_ORDER, list(samp.molecule_id),
                                           ice_fuse=im, gl_fuse=gm, score_key=chem.score_key, formula=formula_of,
                                           log=lambda *a: None, pool_pop=POOL_POP, frag_scores=FRAG)
    return dict(zip(_s.molecule_id.astype(str), _s.smiles)), _st
assert CFG['POST_ICE_LAM'] == 0.0, CFG['POST_ICE_LAM']
_ra, _sa = _a1_run(None, ice_fuse, gl_fuse)
_rb, _sb = _a1_run(0.0, ice_fuse, gl_fuse)
_rb0, _ = _a1_run(0.0, ice_fuse, _GlT(gl_fuse))
_rc, _sc = _a1_run(_SENT, _IceC(ice_fuse), _GlC(gl_fuse))
_n_ice = sum(1 for _m in MOL_ORDER if any(v is not None for v in (ICE_SCORES.get(str(_m)) or {}).values()))
_A1 = dict(n_mol=len(_rb), n_ice_mols=_n_ice, diff_a_b=sum(_ra[k] != _rb[k] for k in _rb), diff_b_c_tie=sum(_rb[k] != _rc[k] for k in _rb), diff_b0_c=sum(_rb0[k] != _rc[k] for k in _rb),
           top1_a_b=sum(_ra[k].split(';')[0] != _rb[k].split(';')[0] for k in _rb),
           fuse_reordered=dict(a=_sa['fuse']['ice_reordered'], b=_sb['fuse']['ice_reordered'], c=_sc['fuse']['ice_reordered']),
           submitted_post_ice_lam=CFG['POST_ICE_LAM'])
json.dump(_A1, open(os.path.join(WORK, 'p032_a1_check.json'), 'w'), indent=1)
print('[p032] a1 check', _A1)
assert _A1['diff_b0_c'] == 0, f'POST_ICE_LAM=0 が A の CELL19_ICE=False と一致しない (tie_eps 以外の差): {_A1}'
assert _n_ice < 3 or _A1['diff_a_b'] > 0, f'POST_ICE_LAM の配線が効いていない: {_A1}'
'''

ARMS = {'a1': [(1, A1_CFG), (9, A1_CHECK)]}   # (元の v1 のセル番号, 直後に差すセル)


def build_base(slug):
    d = tempfile.mkdtemp(prefix='p032_base_')
    argv = sys.argv
    sys.argv = ['p031_make_nb.py', '--mode', 'submit', '--out', d, '--slug', slug]
    try:
        p031.main()
    finally:
        sys.argv = argv
    nb = json.load(open(os.path.join(d, 'casmi26-p031-hus420.ipynb')))
    md = json.load(open(os.path.join(d, 'kernel-metadata.json')))
    return nb, md


def src_sha(c):
    return hashlib.sha256(''.join(c['source']).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=sorted(ARMS), required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    nb, md = build_base(a.slug)
    base = nb['cells']
    assert len(base) == 14, len(base)
    base_sha = [src_sha(c) for c in base]
    v1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p031-s1/versions.json')))['v1']['code_sha256']
    pos = {h: i for i, h in enumerate(base_sha)}
    after = {}
    for k, text in ARMS[a.arm]:
        assert text.startswith(TAG)
        after.setdefault(pos[v1[k]], []).append(text)       # 元の v1 の cell k の、提出版での位置
    new = []
    for i, c in enumerate(base):
        new.append(c)
        for text in after.get(i, []):
            new.append(p031.p026.code_cell(text))
    kept = [src_sha(c) for c in new if not ''.join(c['source']).startswith(TAG)]
    assert kept == base_sha, 'PROP-031 の提出版のセルが変わった'
    new = [p031.p026.code_cell(GUARD_CELL)] + new         # 先頭: CPU 版の即終了 (p032_guard.py)
    nb['cells'] = new
    os.makedirs(a.out, exist_ok=True)
    name = f'casmi26-p032-{a.arm}.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name)
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(arm=a.arm, slug=a.slug, n_cells_base=len(base), n_cells_out=len(new), base_cell_sha256=base_sha,
                added=[src_sha(c) for c in new if ''.join(c['source']).startswith(TAG)])
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != 'base_cell_sha256'}))


if __name__ == '__main__':
    main()
