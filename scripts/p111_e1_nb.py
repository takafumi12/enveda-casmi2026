"""PROP-111 段 1・2b: δ′ の提出 NB (casmi26-p103s-src v4、sha 3974382a) の engine 1 の部分だけを回す写しを作る (p110_e1_nb.py の型)。
cell 0-3 そのまま / cell 4 は枠の runner ('PC = {}\\ntry:' 以降) を除く / cell 5-7 は見出しと注記だけ / cell 8・9 / 計測セル / cell 10 (BASE を作る、
採点の経路は変えない) / 書き出しセル / cell 11 以降は --stop-after で走らない。
計測セル: (1) LOADED: casmi26-p103-own の MANIFEST の sha256 と find() が返す重み (Q 4 net・own D full・ranker) の sha256 を照合 (assert)
          (2) rank_score を包み、分子ごとに候補の pid・engine key・smiles・formula・ranker の点と、**ranker の入力の行列 M 全列** (float32、
              窓の全候補 × (FEATURES + 家族の列)、60 本で切る前) を記録。列名は 1 回だけ (全分子で同じことを assert)。rank_score の呼び出し回数も
書き出しセル: 記録と BASE (60 本、知名度 μ 0.15 の後 = e1) と装置の文字列の件数を working/p111_feats.pkl へ
出力: data/processed/p111/nb/dprime_e1.ipynb・nb_build.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p111_e1_nb.py
"""
import hashlib, json, os

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
NBP = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p103s-src/casmi26-p103s.ipynb'); NB_WANT = '3974382a'
OWN = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p103-own/MANIFEST.json')
OUT = os.path.join(MAIN, 'processed/p111/nb')
WEIGHTS = ('fp_single_all_qfull_s7_last.pt', 'fp_single_all_qfull_s17_last.pt', 'fp_merged_all_qfull_s7_last.pt',
           'fp_merged_all_qfull_s17_last.pt', 'p103_own_d_full.pt', 'p103_p2nodv_s11.pkl')

MEAS_CELL = r'''# [p111 計測] 採点の経路は変えない: rank_score を包んで候補ごとの点と ranker の入力の行列を記録するだけ
import numpy as _np5, pickle as _pk5, hashlib as _h5
_P111 = dict(mol={}, engine='dprime', sha={}, cols=None, n_rank_calls=0)
def _sha5(p):
    h = _h5.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()
for _n5, _w5 in P111_SHA.items():
    _p5 = find(_n5); _s5 = _sha5(_p5); _P111['sha'][_n5] = (_p5, _s5)
    assert _s5 == _w5, ('[p111] LOADED の sha が MANIFEST と違う', _n5, _p5, _s5, _w5)
print('[p111] LOADED', {k: v[1][:8] for k, v in _P111['sha'].items()}, flush=True)
_rs5 = rank_score
def rank_score(M, cols):
    s = _rs5(M, cols)
    C_ = globals()['C']; m_ = str(globals()['mid'])
    cols = list(cols)
    if _P111['cols'] is None:
        _P111['cols'] = cols
    assert cols == _P111['cols'], '[p111] 列名が分子で違う'
    assert m_ not in _P111['mol'], ('[p111] 同じ分子で rank_score が 2 回', m_)
    _P111['n_rank_calls'] += 1
    _P111['mol'][m_] = dict(pid=_np5.asarray(C_.pid, _np5.int64), key=list(C_.key), smiles=list(C_.smiles), formula=list(C_.formula),
                            score=_np5.asarray(s, _np5.float64), lib_max=float(globals()['info'].get('lib_max', 0.0)),
                            M=_np5.ascontiguousarray(M, dtype=_np5.float32))
    return s
print('[p111] 計測を差した', flush=True)
'''
DUMP_CELL = r'''# [p111 書き出し]
import pickle as _pk6, collections as _c6
_P111['instr'] = dict(_c6.Counter(te.instrument_type.astype(str))); _P111['n_mol'] = len(mols); _P111['n_err'] = n_err
_P111['BASE'] = {str(k): dict(smis=list(v[0]), keys=list(v[1]), lib_max=float(v[2]), scs=[float(x) for x in v[3]], forms=list(v[4]))
                 for k, v in BASE.items()}
_P111['rk_feats'] = list(RK_FEATS)
_pk6.dump(_P111, open('p111_feats.pkl', 'wb'), protocol=4)
print('[p111] feats', len(_P111['mol']), 'mol / calls', _P111['n_rank_calls'], '/ BASE', len(_P111['BASE']), '/ err', n_err, '/ instr', _P111['instr'], flush=True)
assert len(_P111['mol']) > 0 and len(_P111['BASE']) == len(mols), '[p111] 計測が空か BASE が欠ける'
assert _P111['n_rank_calls'] == len(_P111['mol']), '[p111] rank_score の呼び出し回数'
'''


def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    man = json.load(open(OWN))['sha256']
    sha = {k: man[k] for k in WEIGHTS}
    assert sha['p103_p2nodv_s11.pkl'].startswith('aa48ddfb'), sha
    assert fsha(NBP).startswith(NB_WANT), fsha(NBP)
    nb = json.load(open(NBP))
    S = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    assert S[4].startswith('V17_PATCH = ') and S[5].startswith('# Our engine (two-ranker') and S[8].startswith('# v1 engine code')
    assert S[9].startswith('# v1 engine exactly') and S[10].startswith('# all molecules -> base lists') and 'def rank_score(X, names)' in S[9]
    assert S[10].count('score = rank_score(') == 1
    c = list(S)
    i = c[4].index('PC = {}\ntry:')
    c[4] = c[4][:i] + "PC = {}   # [p111] 写しでは枠の runner を走らせない (engine 1 は枠に依らない)\n"
    for k in (5, 6, 7):
        c[k] = c[k].split('\n', 1)[0] + '\n# [p111] 写しでは走らせない' + ('  (workers=os.cpu_count())' if k == 5 else '') + '\n'
    pre = f"P111_SHA = {json.dumps(sha)}\n"
    cells = c[:10] + [pre + MEAS_CELL, c[10], DUMP_CELL] + c[11:]
    out = dict(nb, cells=[dict(cell_type='code', metadata={}, outputs=[], execution_count=None, source=x.splitlines(True)) for x in cells])
    p = os.path.join(OUT, 'dprime_e1.ipynb')
    json.dump(out, open(p, 'w'), indent=1, ensure_ascii=False)
    build = dict(src=NBP, src_sha=fsha(NBP), sha=fsha(p), weights_sha=sha)
    json.dump(build, open(os.path.join(OUT, 'nb_build.json'), 'w'), indent=1)
    print('[p111 e1 nb]', build['sha'][:8])


if __name__ == '__main__':
    main()
