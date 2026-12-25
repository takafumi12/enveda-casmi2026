"""PROP-056 段 1: 攻めの PubChem 25 本の基準点と順を P⊥ などの arm で替えて、cell 15 後半・17・19 を CPU で再生する。

土台は PROP-054 の p054_replay (読むだけ、import して module の ARMS・s_new・OUT を差し替える)。arm の定義は p056_common (唯一の場所)。
  主の再生:   ARMS = base / P⊥ / C-shuf⊥ / C-pop / P-coef / S3、出力 data/processed/p056/replay/<panel>/ (ファイル名は p054 の hook のまま p054_*)
  noGL15:     ARMS = base / P⊥、cell 15 の PubChem list の GL 並べ替え (gl_rerank(... 'pc_')) だけを恒等にした cell で、
              出力 data/processed/p056/replay_noGL15/<panel>/ (E180 だけ。identity は GL を外すので p042 と一致しない = 記述用)
R0-b (実装の検査): 再生で作った s_new から ρ25(s, pop) の中央値と famous が 1 位の割合を arm ごとに数え、
                    experiments/evidence/p056-prereg/describe.json と ±0.01 で一致すること (P⊥、mi が違う C-shuf⊥ は記録のみ) を assert。
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p056_replay.py [main|nogl] [panel ...]
"""
import json, os, sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p054_replay as R54                                    # noqa: E402
import p056_common as C                                      # noqa: E402

ROOT = R54.ROOT
OUT_MAIN = os.path.join(ROOT, 'data/processed/p056/replay')
OUT_NOGL = os.path.join(ROOT, 'data/processed/p056/replay_noGL15')
DESC = os.path.join(ROOT, 'experiments/evidence/p056-prereg/describe.json')
GL_PC_LINE = "            o = gl_rerank(o, p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, gl, 25, 'pc_')\n"
STATS = {}


def s_new_hook(arm, p, t, mi):
    """p054_replay.run_panel が呼ぶ形 (arm, PC[m], mf 表, 分子番号) → p056_common.s_new。R0-b 用に統計も取る。"""
    fz = np.asarray(p['pc_fz'], np.float64)
    pop = t['pop'].to_numpy(np.float64)
    sc = C.s_new(arm, fz, t['mf'].to_numpy(np.float64), pop, mi)
    if len(fz) >= 3:
        o = np.argsort(-sc, kind='stable')
        r = spearmanr(sc, pop)[0] if sc.std() > 1e-9 and pop.std() > 1e-9 else np.nan
        STATS.setdefault(arm, []).append((r, int(o[0] == int(np.argmax(pop)))))
    return sc


def r0b(panel, mode):
    d = json.load(open(DESC))[panel]['arms']
    out = {}
    for arm, v in STATS.items():
        a = np.array(v, float)
        rho, fam1 = float(np.nanmedian(a[:, 0])), float(a[:, 1].mean())
        ok = abs(rho - d[arm]['rho']) <= 0.01 and abs(fam1 - d[arm]['famous_top1']) <= 0.01
        out[arm] = dict(rho=rho, famous_top1=fam1, desc_rho=d[arm]['rho'], desc_famous_top1=d[arm]['famous_top1'], match=bool(ok))
        if arm in ('base', C.MAIN):
            assert ok, f'R0-b: {panel} {mode} {arm} が describe と合わない {out[arm]}'
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ('main', 'nogl') else 'main'
    panels = [x for x in sys.argv[1:] if x not in ('main', 'nogl')] or list(R54.PANELS)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    cells = R54.R46.code_cells()
    if mode == 'nogl':
        assert cells[7].count(GL_PC_LINE) == 1, 'cell 15 の PubChem の GL 並べ替えの行が 1 つでない'
        cells = list(cells)
        cells[7] = cells[7].replace(GL_PC_LINE, "            o = o   # PROP-056 noGL15: PubChem list の GL 並べ替えだけ外す\n")
        R54.ARMS, R54.OUT = ['base', C.MAIN], OUT_NOGL
    else:
        R54.ARMS, R54.OUT = list(C.ARMS), OUT_MAIN
    assert R54.ARMS[0] == 'base'
    R54.s_new = s_new_hook
    for p in panels:
        STATS.clear()
        M = R54.run_panel(p, R54.PANELS[p], cells, workers)
        od = os.path.join(R54.OUT, p)
        chk = r0b(p, mode)
        M['r0b'] = chk
        M['mode'] = mode
        json.dump(M, open(os.path.join(od, 'p054_replay_meta.json'), 'w'), indent=1, default=str, ensure_ascii=False)
        print(f'[p056 replay {mode}] {p} R0-b ' + json.dumps({a: v['match'] for a, v in chk.items()}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
