"""PROP-102 段 4 の I6 の切り分け (`submission-p102-s4-i6-rule`): 提出 NB の engine 1 の部分だけを回す写しを、腕 (部品 Q・D・F の全 train / 測る版) ごとに作る。

写し = 提出 NB (casmi26-p102s.ipynb) の code cell のうち
  cell 0-3 そのまま / cell 4 は枠の runner の起動 ('PC = {}\\ntry:' 以降) を除く / cell 5-7 (engine 2・BIO・PCL) は中身を空に
  (p096_nbrun.patched が見出しと 'workers=os.cpu_count()' を探すので、見出しと 1 行の注記だけ残す) / cell 8・9 / 計測セル / cell 10 (capture) /
  書き出しセル / cell 11 (E1 の健全性、ここで止める)。cell 12 以降は --stop-after で走らない
腕ごとの置換 (一致数を assert):
  Q 測る版: cell 4・9 の fp_*_all_qfull_* → fp_*_all_q_* と sha256 (casmi26-p096-q、--input で置く)
  D 測る版: cell 9 の _FE102 と sha256 → data/processed/p102/dft/own_d_s11/dft_ema.pt
  F 測る版: cell 9 の _FRAG102S → data/processed/p102/s4i/frag_jh_ownrec (stageA・stageB は tables/jh、rec_* は自作 = 提出物と同じ)
            腕 revQDF (H2) だけは tables/jh/res/fragnet をそのまま (rec も測る版の行と同じ)
計測セル: _v102_run と _Q102.set_query を包み、分子ごとに pid・key・engine の fz・D7・fragnet 14 列・ranker の点、query ごとに Q の single の logits
          (seed 7・17、bit を 8 つおき) を記録 → working/p102_s4i_feats.pkl (採点の経路は変えない)
出力: data/processed/p102/s4i/nb/<arm>.ipynb・nb_build.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p102_s4i_nb.py
"""
import hashlib, json, os

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
P102 = os.path.join(MAIN, 'processed/p102')
NB = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p102s-src/casmi26-p102s.ipynb')
NB_SHA = '23ad8067'
OUT = os.path.join(P102, 's4i')
QDS = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p096-q')
DS = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p102-own')
D_MEAS = os.path.join(P102, 'dft/own_d_s11/dft_ema.pt')
F_JH = os.path.join(P102, 'tables/jh/res/fragnet')
F_OWNREC = os.path.join(P102, 'tables/full/res/fragnet_rec_own')
F_MEAS = os.path.join(OUT, 'frag_jh_ownrec')
ARMS = {a: set(a[3:]) if a.startswith('rev') else set() for a in ('sub', 'revQ', 'revD', 'revF', 'revQD', 'revQF', 'revDF', 'revQDF')}
QF = [f'fp_{k}_all_q{{}}_s{s}_last.pt' for k in ('single', 'merged') for s in (7, 17)]

MEAS_CELL = r'''# [p102 s4i 計測] 採点の経路は変えない: _v102_run と _Q102.set_query を包んで記録するだけ
import numpy as _np4
_S4I = dict(mol={}, z={}, arm=P102S4I_ARM)
_S4I_D7 = ['model_views__fzD_gap', 'model_views__fzD_rank', 'model_views__fzD_z', 'model_views__rank_spread', 'model_views__rank_worst',
           'model_views__fzABD_gap', 'model_views__fzABD_rank']
_s4i_run0, _s4i_sq0 = _v102_run, _Q102.set_query
def _s4i_set_query(rows):
    _s4i_sq0(rows)
    _S4I['z'][str(globals().get('mid'))] = {s: _np4.asarray(_Q102.S[s][:, ::8], _np4.float16) for s in _Q102.S}
_Q102.set_query = _s4i_set_query
def _v102_run(spectra, target):
    C, X, F, names, info = _s4i_run0(spectra, target)
    if len(C.pid):
        cols = [c for c in names if c.startswith('fragnet__')] + _S4I_D7
        ix = [names.index(c) for c in cols]
        sc = rank_score(_np4.concatenate([X, F], 1), list(FEATURES) + list(names))
        _S4I['mol'][str(globals().get('mid'))] = dict(pid=_np4.asarray(C.pid, _np4.int64), key=list(C.key), cols=cols,
                                                      fz=_np4.asarray(X[:, list(FEATURES).index('fz')], _np4.float32),
                                                      F=_np4.asarray(F[:, ix], _np4.float32), score=_np4.asarray(sc, _np4.float64))
    return C, X, F, names, info
print('[p102 s4i] 計測を差した', P102S4I_ARM, flush=True)
'''
DUMP_CELL = r'''# [p102 s4i 書き出し]
import pickle as _pk4
_pk4.dump(_S4I, open('p102_s4i_feats.pkl', 'wb'), protocol=4)
print('[p102 s4i] feats', len(_S4I['mol']), 'mol', len(_S4I['z']), 'query', flush=True)
assert len(_S4I['mol']) > 0 and len(_S4I['z']) > 0, '[p102 s4i] 計測が空'
'''


def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def rep(s, old, new, what, n=1):
    assert s.count(old) == n, (what, s.count(old), old[:120])
    return s.replace(old, new)


def frag_meas():
    os.makedirs(F_MEAS, exist_ok=True)
    for f in ('stageA.npz', 'stageB.txt'):
        dst = os.path.join(F_MEAS, f)
        if not os.path.islink(dst):
            os.symlink(os.path.realpath(os.path.join(F_JH, f)), dst)
    for x in ('ok', 'aoff', 'atom', 'boff', 'bond'):
        dst = os.path.join(F_MEAS, f'rec_{x}.npy')
        if not os.path.islink(dst):
            os.symlink(os.path.realpath(os.path.join(F_OWNREC, f'rec_{x}.npy')), dst)
    man = json.load(open(os.path.join(DS, 'MANIFEST.json')))['sha256']
    for x in ('ok', 'aoff', 'atom', 'boff', 'bond'):   # rec は提出物と同じバイト列
        assert fsha(os.path.join(F_MEAS, f'rec_{x}.npy')) == man[f'fragnet/rec_{x}.npy'], x


def main():
    assert fsha(NB).startswith(NB_SHA), fsha(NB)
    frag_meas()
    nb = json.load(open(NB))
    codes = [c for c in nb['cells'] if c['cell_type'] == 'code']
    S = [''.join(c['source']) for c in codes]
    man = json.load(open(os.path.join(DS, 'MANIFEST.json')))['sha256']
    qfull = {f.format('full'): man[f.format('full')] for f in QF}
    qmeas = {f.format(''): fsha(os.path.join(QDS, f.format(''))) for f in QF}
    d_full_sha, d_meas_sha = man['p102_own_d_full.pt'], fsha(D_MEAS)
    assert S[4].startswith('V17_PATCH = ') and S[5].startswith('# Our engine (two-ranker') and S[8].startswith('# v1 engine code')
    assert S[9].startswith('# v1 engine exactly') and S[10].startswith('# all molecules -> base lists') and S[11].startswith('# [PROP-102p 追加] engine 1')
    os.makedirs(os.path.join(OUT, 'nb'), exist_ok=True)
    build = dict(nb=NB, nb_sha=fsha(NB), arms={})
    for arm, rev in ARMS.items():
        c = list(S)
        i = c[4].index('PC = {}\ntry:')
        c[4] = c[4][:i] + "PC = {}   # [p102 s4i] 写しでは枠の runner を走らせない (engine 1 は枠に依らない)\n"
        for k in (5, 6, 7):
            c[k] = c[k].split('\n', 1)[0] + '\n# [p102 s4i] 写しでは走らせない' + ('  (workers=os.cpu_count())' if k == 5 else '') + '\n'
        if 'Q' in rev:
            for k in (4, 9):
                for f in QF:
                    c[k] = c[k].replace(qfull[f.format('full')], qmeas[f.format('')])
                c[k] = c[k].replace('_all_qfull_s', '_all_q_s')
                assert 'qfull' not in c[k], (arm, k)
            assert c[4].count('P096_Q_DIR = os.path.dirname(find(\'fp_single_all_q_s7_last.pt\'))') == 1
        if 'D' in rev:
            c[9] = rep(c[9], "_FE102 = [os.path.join(P102S_DS, 'p102_own_d_full.pt')]\n", f"_FE102 = ['{D_MEAS}']   # [p102 s4i] D = 測る版\n", 'D path')
            c[9] = rep(c[9], d_full_sha, d_meas_sha, 'D sha')
        if 'F' in rev:
            fdir = F_JH if rev == {'Q', 'D', 'F'} else F_MEAS
            c[9] = rep(c[9], "_FRAG102S = os.path.join(P102S_DS, 'fragnet')\n", f"_FRAG102S = '{fdir}'   # [p102 s4i] fragnet = 測る版\n", 'F path')
        cells = c[:10] + [f"P102S4I_ARM = '{arm}'\n" + MEAS_CELL, c[10], DUMP_CELL] + c[11:]   # cell 12 以降は --stop-after で走らない (patched が見出しを探す)
        out = dict(nb, cells=[dict(cell_type='code', metadata={}, outputs=[], execution_count=None, source=x.splitlines(True)) for x in cells])
        p = os.path.join(OUT, 'nb', f'{arm}.ipynb')
        json.dump(out, open(p, 'w'), indent=1, ensure_ascii=False)
        build['arms'][arm] = dict(rev=sorted(rev), sha=fsha(p), q='meas' if 'Q' in rev else 'full', d='meas' if 'D' in rev else 'full',
                                  f=('jh_dir' if rev == {'Q', 'D', 'F'} else 'jh_ownrec') if 'F' in rev else 'full')
    build.update(qfull=qfull, qmeas=qmeas, d_full_sha=d_full_sha, d_meas_sha=d_meas_sha, f_meas=F_MEAS, f_jh=F_JH)
    json.dump(build, open(os.path.join(OUT, 'nb', 'nb_build.json'), 'w'), indent=1)
    print('[p102 s4i nb]', json.dumps({a: (v['q'], v['d'], v['f']) for a, v in build['arms'].items()}))


if __name__ == '__main__':
    main()
