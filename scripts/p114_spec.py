"""PROP-114 段 2b の spec と腕の定義 (rdkit を import しない: .venv と .venv_fwd の両方から読む)。

spec = δ′ v5 の保存の run (p112/runs/9c/<lane>) と MM2-A 3 lane (v5 の run が無いので PROP-111 judge の base ∪ new の点)。
腕 = 提出 NB のセルの文字列の置換 (各 1 か所を assert)。PROP §2.3・rules.json thresholds.grid・rules_amend.json replay_arms。
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
from srcload import load as _p132_load, guard as _p132_guard  # noqa: E402  (PROP-132 R1)
_L = _p132_load('lanes')   # lane の登録 (src/casmi/lanes.py)。rp を唯一の入口に
MAIN, PR, _RD, rp = _L.MAIN, _L.PR, _L._RD, _L.rp
OUT = os.path.join(PR, 'p114')
NB_V5, RANKER_9C, FEATS_MM2A = _L.NB_V5, _L.RANKER_9C, _L.FEATS_MM2A
V5, MM2A, SPECS, LAYER, _wk = _L.V5, _L.MM2A, _L.SPECS, _L.LAYER, _L._wk


def spec(name):
    if name in V5:
        root = os.path.join(PR, 'p112/runs/9c', name)
        comp = json.load(open(os.path.join(root, 'run.json')))['comp']
        cap_root = 'p111/e1/dprime' if name == 'jnp_c1' else 'p112/e1/dprime'
        return dict(name=name, kw=_wk(root), kw_add=[], comp=comp, identity=True,
                    capture=os.path.join(PR, cap_root, name, 'kroot/kaggle/working/p111_feats.pkl'), layer=LAYER[name])
    if name in MM2A:
        return dict(name=name, kw=_wk(os.path.join(PR, 'p111/judge/runs/base', name)), kw_add=[_wk(os.path.join(PR, 'p111/judge/runs/new', name))],
                    comp=os.path.join(PR, 'p111/judge/comp', name), identity=False, capture=FEATS_MM2A, layer='mm2a')
    raise KeyError(name)


def truth(name):
    import pandas as pd
    t = pd.read_parquet(os.path.join(spec(name)['comp'], 'truth.parquet'))
    return {str(m): (k, s) for m, k, s in zip(t.molecule_id, t.key, t.smiles)}


# ------------------------------------------------------------------ 腕
CUR = dict(rrf_k=3.0, rrf_w2=0.6, promote_rel=143.1243, agg_rel=653.0493, lib_tau=0.9, gl_lam=1.0, fraggap=0.5, xf_z=1.0)
INF = 1e18
STAGE_ARMS = ['base', 'noframe', 'nopromo', 'norrf', 'noe2', 'nopromo_norrf', 'noc19', 'noxf', 'nor2', 'gate107']
TIE_ARMS = [f'tie{r:02d}' for r in range(20)]
GRID = {   # rules.json thresholds.grid の今の値以外 (rrf_w2 の 0 = norrf の腕と同じ)
    'rrf_k': [1.0, 10.0, 30.0], 'rrf_w2': [0.3, 1.0], 'promote_rel_x': [0.5, 2.0, 'inf'], 'agg_rel_x': [0.5, 2.0, 'inf'],
    'lib_tau': [0.8, 0.95, 1.0], 'gl_lam': [0.0, 0.5, 1.5], 'fraggap': [0.0, 1.0], 'xf_z': [0.5, 1.5, 'inf']}
CALIB = ['promote_rel_x1.6667', 'gl_lam1.3']   # §3.2 の較正 (LB で向きが分かった変更: rel 250 (= 150 × 250/150 の換算) と GL λ 1.3)


def grid_arms():
    out = []
    for k, vs in GRID.items():
        for v in vs:
            out.append(f'{k}{v}')
    return out + CALIB


ALL_ARMS = None  # 下で定義


ID_ARMS = ['promote_rel_x1.0', 'rrf_k3.0', 'gl_lam1.0', 'fraggap0.5', 'xf_z1.0', 'gate107_0']   # 置換の経路を今の値で通す identity control (= base のはず)


def parse(arm):
    """arm → cfg (置換に使う値。今の値は CUR)。touch = 置換を当てる knob (今の値でも置換の経路を通す)"""
    c = dict(CUR, noframe=False, promo=True, rrf=True, r2=True, c19=True, xf=True, gate=None, tie=None, touch=set())
    t = c['touch']
    if arm == 'base':
        return c
    flags = {'noframe': dict(noframe=True), 'nopromo': dict(promo=False), 'norrf': dict(rrf=False), 'noe2': dict(rrf=False, r2=False),
             'nopromo_norrf': dict(promo=False, rrf=False), 'noc19': dict(c19=False), 'noxf': dict(xf=False), 'nor2': dict(r2=False)}
    if arm in flags:
        c.update(flags[arm]); t.update(flags[arm]); return c
    if arm.startswith('gate107'):
        c['gate'] = int(arm.split('_')[1]) if '_' in arm else 8; t.add('gate'); return c
    if arm.startswith('tie'):
        c['tie'] = int(arm[3:]); t.add('tie'); return c
    for k in sorted(GRID, key=len, reverse=True):
        if arm.startswith(k):
            v = arm[len(k):]
            v = INF if v == 'inf' else float(v)
            if k in ('promote_rel_x', 'agg_rel_x'):
                kk = k[:-2]
                c[kk] = CUR[kk] * v if v < INF else INF; t.add(kk)
            else:
                c[k] = v; t.add(k)
            return c
    raise KeyError(arm)
ALL_ARMS = STAGE_ARMS + ID_ARMS + grid_arms() + TIE_ARMS
# spec・truth・OUT は外から書き換えられる (p123_v5j_spec・p124_v5jp_spec) ので元に残す。移した名前への代入は落とす (PROP-132)
_p132_guard(__name__, {'MAIN', 'PR', '_RD', 'rp', 'NB_V5', 'RANKER_9C', 'FEATS_MM2A', 'V5', 'MM2A', 'SPECS', 'LAYER', '_wk'})
