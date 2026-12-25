"""PROP-110 段 1: 提出 NB の engine 1 の部分だけを回す写しを作る (P = casmi26-p097-src v2、δ = casmi26-p102s-src v2)。
p102_s4i_nb.py の型 (cell 0-3 そのまま / cell 4 は枠の runner ('PC = {}\\ntry:' 以降) を除く / cell 5-7 は見出しと注記だけ /
cell 8・9 / 計測セル / cell 10 (BASE を作る、採点の経路は変えない) / 書き出しセル / cell 11 以降は --stop-after で走らない)。
計測セル: (1) LOADED: 提出版の Dataset の MANIFEST の sha256 と、find() が返す重みの sha256 を照合 (assert)
          (2) rank_score を包み、分子ごとに候補の pid・engine key・smiles・formula・ranker の点を記録。P では同じ入力の行列に
              repro の ranker (PROP-100、data/processed/p100/rankers/repro.pkl、ranker_v4b と同じ 160 特徴) の点も足す
書き出しセル: 記録と BASE (60 本、知名度 μ 0.15 の後 = e1 の測る点) と装置の文字列の件数を working/p110_feats.pkl へ
出力: data/processed/p110/nb/{P,delta}_e1.ipynb・nb_build.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p110_e1_nb.py
"""
import hashlib, json, os

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
PUSH = os.path.join(MAIN, 'processed/kaggle_push')
AS = os.path.join(MAIN, 'processed/kaggle_assets')
OUT = os.path.join(MAIN, 'processed/p110/nb')
REPRO = os.path.join(MAIN, 'processed/p100/rankers/repro.pkl')
NBS = {'P': (os.path.join(PUSH, 'casmi26-p097-src/casmi26-p097.ipynb'), 'c83a4a3a'),
       'delta': (os.path.join(PUSH, 'casmi26-p102s-src/casmi26-p102s.ipynb'), 'ba1de4ee')}

MEAS_CELL = r'''# [p110 計測] 採点の経路は変えない: rank_score を包んで候補ごとの点を記録するだけ
import numpy as _np5, pickle as _pk5, hashlib as _h5
_P110 = dict(mol={}, engine=P110_ENGINE, sha={})
def _sha5(p):
    h = _h5.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()
for _n5, _w5 in P110_SHA.items():
    _p5 = find(_n5); _s5 = _sha5(_p5); _P110['sha'][_n5] = (_p5, _s5)
    assert _s5 == _w5, ('[p110] LOADED の sha が MANIFEST と違う', _n5, _p5, _s5, _w5)
print('[p110] LOADED', {k: v[1][:8] for k, v in _P110['sha'].items()}, flush=True)
_REPRO5 = None
if P110_REPRO:
    import lightgbm as _lgb5
    _d5 = _pk5.load(open(P110_REPRO, 'rb'))
    _REPRO5 = (list(_d5['features']), [_lgb5.Booster(model_str=s) for s in _d5['boosters']])
    _P110['repro_sha'] = _sha5(P110_REPRO)
_rs5 = rank_score
def rank_score(M, cols):
    s = _rs5(M, cols)
    C_ = globals()['C']; m_ = str(globals()['mid'])
    rec = dict(pid=_np5.asarray(C_.pid, _np5.int64), key=list(C_.key), smiles=list(C_.smiles), formula=list(C_.formula),
               score=_np5.asarray(s, _np5.float64), lib_max=float(globals()['info'].get('lib_max', 0.0)))
    if _REPRO5 is not None:
        pos = {c: i for i, c in enumerate(cols)}
        X_ = _np5.ascontiguousarray(M[:, [pos[f] for f in _REPRO5[0]]], dtype=_np5.float32)
        rec['repro'] = _np5.mean([b.predict(X_, num_threads=4) for b in _REPRO5[1]], 0).astype(_np5.float64)
    _P110['mol'][m_] = rec
    return s
print('[p110] 計測を差した', P110_ENGINE, flush=True)
'''
DUMP_CELL = r'''# [p110 書き出し]
import pickle as _pk6, collections as _c6
_P110['instr'] = dict(_c6.Counter(te.instrument_type.astype(str))); _P110['n_mol'] = len(mols); _P110['n_err'] = n_err
_P110['BASE'] = {str(k): dict(smis=list(v[0]), keys=list(v[1]), lib_max=float(v[2]), scs=[float(x) for x in v[3]], forms=list(v[4]))
                 for k, v in BASE.items()}
_pk6.dump(_P110, open('p110_feats.pkl', 'wb'), protocol=4)
print('[p110] feats', len(_P110['mol']), 'mol / BASE', len(_P110['BASE']), '/ err', n_err, '/ instr', _P110['instr'], flush=True)
assert len(_P110['mol']) > 0 and len(_P110['BASE']) == len(mols), '[p110] 計測が空か BASE が欠ける'
'''


def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    m4b = json.load(open(os.path.join(AS, 'casmi26-p071-assets/casmi26-v4b-models/MANIFEST.json')))
    m71 = json.load(open(os.path.join(AS, 'casmi26-p071-assets/MANIFEST_p071.json')))
    mown = json.load(open(os.path.join(AS, 'casmi26-p102-own/MANIFEST.json')))['sha256']

    def pick(man, name):
        # MANIFEST の形は版で違う (dict の入れ子・list) ので、name で終わる key の sha を探す
        hits = []
        def walk(x, path=''):
            if isinstance(x, dict):
                for k, v in x.items():
                    if isinstance(v, str) and len(v) == 64 and (k == name or k.endswith('/' + name)):
                        hits.append(v)
                    elif isinstance(v, dict) and v.get('sha256') and (k == name or k.endswith('/' + name)):
                        hits.append(v['sha256'])
                    else:
                        walk(v)
            elif isinstance(x, list):
                for v in x:
                    if isinstance(v, dict) and str(v.get('name', v.get('path', ''))).endswith(name) and v.get('sha256'):
                        hits.append(v['sha256'])
                    else:
                        walk(v)
        walk(man)
        assert len(set(hits)) == 1, (name, hits)
        return hits[0]
    sha_P = {'fpnet_full1.pt': pick(m71, 'fpnet_full1.pt'), 'ranker_v4b.pkl': pick(m4b, 'ranker_v4b.pkl'),
             'fe_A.pt': pick(m4b, 'fe_A.pt'), 'fe_B.pt': pick(m4b, 'fe_B.pt'), 'fe_D.pt': pick(m4b, 'fe_D.pt')}
    sha_D = {k: mown[k] for k in ('fp_single_all_qfull_s7_last.pt', 'fp_single_all_qfull_s17_last.pt', 'fp_merged_all_qfull_s7_last.pt',
                                  'fp_merged_all_qfull_s17_last.pt', 'p102_own_d_full.pt', 'p102_own3d_nodv.pkl')}
    build = dict(repro=REPRO, repro_sha=fsha(REPRO), nbs={})
    for eng, (nbp, want) in NBS.items():
        assert fsha(nbp).startswith(want), (eng, fsha(nbp))
        nb = json.load(open(nbp))
        S = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        assert S[4].startswith('V17_PATCH = ') and S[5].startswith('# Our engine (two-ranker') and S[8].startswith('# v1 engine code')
        assert S[9].startswith('# v1 engine exactly') and S[10].startswith('# all molecules -> base lists')
        c = list(S)
        i = c[4].index('PC = {}\ntry:')
        c[4] = c[4][:i] + "PC = {}   # [p110] 写しでは枠の runner を走らせない (engine 1 は枠に依らない)\n"
        for k in (5, 6, 7):
            c[k] = c[k].split('\n', 1)[0] + '\n# [p110] 写しでは走らせない' + ('  (workers=os.cpu_count())' if k == 5 else '') + '\n'
        sha = sha_P if eng == 'P' else sha_D
        pre = f"P110_ENGINE = '{eng}'\nP110_SHA = {json.dumps(sha)}\nP110_REPRO = {repr(REPRO) if eng == 'P' else 'None'}\n"
        cells = c[:10] + [pre + MEAS_CELL, c[10], DUMP_CELL] + c[11:]
        out = dict(nb, cells=[dict(cell_type='code', metadata={}, outputs=[], execution_count=None, source=x.splitlines(True)) for x in cells])
        p = os.path.join(OUT, f'{eng}_e1.ipynb')
        json.dump(out, open(p, 'w'), indent=1, ensure_ascii=False)
        build['nbs'][eng] = dict(src=nbp, src_sha=fsha(nbp), sha=fsha(p), weights_sha=sha)
    json.dump(build, open(os.path.join(OUT, 'nb_build.json'), 'w'), indent=1)
    print('[p110 e1 nb]', json.dumps({k: v['sha'][:8] for k, v in build['nbs'].items()}))


if __name__ == '__main__':
    main()
