"""PROP-128 段 0 (K1・K5): δ′ の e1 の写し NB (p111 dprime_e1.ipynb、9 lane の capture と同じ NB) に注入のセル (src/c128/inject.py をそのまま埋める)
を足した NB を作る / 注入の入力 (A の集合の候補) の表を作る。
  --stage nb    : data/processed/p128/nb/p128_e1.ipynb (P111 の計測セルの後・cell 11 (all molecules) の前に注入のセル、書き出しセルに注入の記録)
                  NB の中の切り替えは env: P128_MODE = set (A の集合を注入、生成なし) / identity (元の窓を SMILES の経路で、生成はそのまま)
                  P128_CANDS = set のときの候補の表 (molecule_id・smiles、A の集合の行の順)
  --stage cands --lane <lane> : data/processed/p128/cands/<lane>.parquet (9 lane = p120/feat/<lane> の行 = β″_abs の表と同じ集合)
走らせ方 (K5 = e180_400、9 lane の capture と同じ組):
  P128_MODE=set P128_CANDS=data/processed/p128/cands/e180_400.parquet CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 \
    scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p103_s3_nbrun.py --nb data/processed/p128/nb/p128_e1.ipynb \
    --comp data/processed/p033/panels/e180_400 --work data/processed/p128/k5/e180_400 --stop-after '# [p111 書き出し]'
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p128_inject.py --stage nb|cands [--lane e180_400]
"""
import argparse, hashlib, json, os

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
SRC_NB = os.path.join(MAIN, 'processed/p111/nb/dprime_e1.ipynb'); SRC_SHA = 'e927ed0f'   # p112/e1/dprime の run.json の nb_sha256
OUT = os.path.join(MAIN, 'processed/p128')
INJ = os.path.join(ROOT, 'src/c128/inject.py')

GLUE = r'''
# ---- [p128] 注入の glue (採点の経路の外: 候補だけを差し替える)
import casmi.engine as _ce128, casmi.frag as _fr128, time as _t128
P128_MODE = os.environ.get('P128_MODE', 'set')
_INJ = Injector(E, chem, _fr128, _ce128, P128_MODE)
P128 = dict(mode=P128_MODE, ok={}, pid={}, secs={})
if P128_MODE == 'set':
    _c128 = pd.read_parquet(os.environ['P128_CANDS'], columns=['molecule_id', 'smiles'])
    _c128['molecule_id'] = _c128.molecule_id.astype(str)
    P128_C = {m: list(g.smiles) for m, g in _c128.groupby('molecule_id', sort=False)}
    assert len(P128_C) > 0, '[p128] 候補の表が空'
_v102_run_p128 = _v102_run
def _v102_run(spectra, target):
    m_ = str(globals()['mid']); t_ = _t128.time()
    if P128_MODE == 'set':
        assert m_ in P128_C, ('[p128] 候補の表に居ない分子', m_)
        P128['ok'][m_] = _INJ.set_query(P128_C[m_])
    r_ = _v102_run_p128(spectra, target)
    if P128_MODE == 'identity':
        P128['pid'][m_] = _INJ.last_pid
    P128['secs'][m_] = round(_t128.time() - t_, 3)
    return r_
print('[p128] 注入を差した mode', P128_MODE, 'pool の写像', len(_INJ.k2sid), flush=True)
'''
DUMP_OLD = "_pk6.dump(_P111, open('p111_feats.pkl', 'wb'), protocol=4)"
DUMP_NEW = "_P111['p128'] = dict(P128, stats=dict(_INJ.stats))\nprint('[p128] stats', _INJ.stats, flush=True)\n" + DUMP_OLD


def fsha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def stage_nb():
    assert fsha(SRC_NB).startswith(SRC_SHA), fsha(SRC_NB)
    nb = json.load(open(SRC_NB))
    S = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    assert S[10].startswith('P111_SHA = ') and S[11].startswith('# all molecules -> base lists') and S[12].startswith('# [p111 書き出し]')
    assert S[11].count('_v102_run(spectra, target)') == 1 and S[12].count(DUMP_OLD) == 1
    inj = open(INJ).read()
    cell = '# [p128 注入] src/c128/inject.py (sha ' + fsha(INJ)[:8] + ') をそのまま + glue\n' + inj + GLUE
    c = S[:11] + [cell, S[11], S[12].replace(DUMP_OLD, DUMP_NEW)] + S[13:]
    out = dict(nb, cells=[dict(cell_type='code', metadata={}, outputs=[], execution_count=None, source=x.splitlines(True)) for x in c])
    os.makedirs(os.path.join(OUT, 'nb'), exist_ok=True)
    p = os.path.join(OUT, 'nb/p128_e1.ipynb')
    json.dump(out, open(p, 'w'), indent=1, ensure_ascii=False)
    b = dict(src=SRC_NB, src_sha=fsha(SRC_NB), inject_sha=fsha(INJ), sha=fsha(p))
    json.dump(b, open(os.path.join(OUT, 'nb/nb_build.json'), 'w'), indent=1)
    print('[p128 nb]', b)


SRC_T = {'h': [('h', 'p120/feat/h'), ('h_c1', 'p123/featc/h_c1')], 'j_c1np': [(None, 'p122/featc/j_c1np')], 'j_c1x': [(None, 'p123/featc/j_c1x')]}


def stage_cands(lane):
    """9 lane = p120/feat/<lane> の行 (β″_abs の表と同じ集合)。h = h (p120/feat/h) ∪ h_c1″ (p123/featc/h_c1) で molecule_id = qid ('<lane>:<id>')、
    J = p122/featc/j_c1np・p123/featc/j_c1x (p123_fit の JC1NP・JC1X と同じ表)。SMILES の欠けの行は残す (注入で落ち、ok の印で揃える)"""
    import pandas as pd
    out = []
    for ln, rel in SRC_T.get(lane, [(None, f'p120/feat/{lane}')]):
        F = pd.read_parquet(os.path.join(MAIN, 'processed', rel + '.parquet'), columns=['molecule_id', 'key', 'mkey', 'smiles'])
        F['molecule_id'] = F.molecule_id.astype(str)
        if ln is not None:
            F['molecule_id'] = ln + ':' + F.molecule_id
        out.append(F)
    F = pd.concat(out, ignore_index=True)
    assert len(F) and F.smiles.notna().mean() > 0.999, (lane, '候補の SMILES の欠け', int(F.smiles.isna().sum()))
    F['smiles'] = F.smiles.fillna('')
    os.makedirs(os.path.join(OUT, 'cands'), exist_ok=True)
    F.to_parquet(os.path.join(OUT, 'cands', f'{lane}.parquet'), index=False)
    print('[p128 cands]', lane, len(F), '行', F.molecule_id.nunique(), '分子', 'SMILES 欠け', int((F.smiles == '').sum()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['nb', 'cands'])
    ap.add_argument('--lane', default='e180_400')
    a = ap.parse_args()
    stage_nb() if a.stage == 'nb' else stage_cands(a.lane)
