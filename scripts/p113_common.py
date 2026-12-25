"""PROP-113 段 0 の共通の定義 (rdkit を import しない: .venv と .venv_fwd の両方から読む)。
spec = 再生する run の組 (δ′ v4 の提出 NB の保存の run)。
  mode 'cap'  : capture (cell 10・12・26 の pkl) のある run (PROP-104 T0・PROP-105 段 1)。p105_replay_d と同じ入力
  mode 'files': capture の無い run (PROP-111 judge の base の MM2-A)。cell 12 の名前を保存のファイルから作る
                (GL = gl_work/gl_out.json・ICE = ice_work/ice_out.json・GL2 = gl_work2/gl_out.json、BASE = PROP-111 の e1 の run の p111_feats.pkl)
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
PR = os.path.join(MAIN, 'processed')
OUT = os.path.join(PR, 'p113')
EV = os.path.join(ROOT, 'experiments/evidence')

J111 = os.path.join(PR, 'p111/judge')
FEATS_MM2A = os.path.join(PR, 'p111/e1/dprime/mm2a/kroot/kaggle/working/p111_feats.pkl')
TRUTH_MM2A = os.path.join(PR, 'p110/panels/mm2a/truth.parquet')


def spec(name):
    """name → dict(mode, root, panel, comp, base10, gl2add, mids, layer)"""
    if name.startswith('mm2a_'):
        return dict(mode='files', root=os.path.join(J111, 'runs/base'), panel=name, comp=os.path.join(J111, 'comp', name), base10='',
                    gl2add=[], mids='', layer='mm2a')
    if name == 'e180_400':
        return dict(mode='cap', root=os.path.join(PR, 'p104/t0'), panel='e180_400', comp=os.path.join(PR, 'p033/panels/e180_400'),
                    base10=os.path.join(PR, 'p103/s3/psmoke/e180_400/capture/cell10.pkl'), gl2add=[os.path.join(PR, 'p105/add/d_e180_400/gl2_out.json')],
                    mids='', layer='e180_400')
    if name == 'e180_400f':     # files の組み立ての検査 (同じ run を capture でなくファイルから)
        s = spec('e180_400'); s.update(mode='files', layer='e180_400'); return s
    if name == 'mb32':
        return dict(mode='cap', root=os.path.join(PR, 'p104/t0'), panel='mb116', comp=os.path.join(PR, 'p033/panels/mb116'),
                    base10=os.path.join(PR, 'p103/s3/psmoke/mb116/capture/cell10.pkl'),
                    gl2add=[os.path.join(PR, 'p105/add/d_mb116/gl2_out.json'), os.path.join(PR, 'p107/add/d_mb116/gl2_out.json')], mids='pep_free', layer='mb32')
    if name.startswith('rest_'):
        return dict(mode='cap', root=os.path.join(PR, 'p105/s1/nb'), panel=name, comp=os.path.join(PR, 'p105/s1/comp', name),
                    base10=os.path.join(PR, 'p105/s1/nb', name, 'capture/cell10.pkl'),
                    gl2add=[os.path.join(PR, f'p105/add/d_s1_{name}/gl2_out.json'), os.path.join(PR, f'p107/add/d_{name}/gl2_out.json')],
                    mids='', layer='rest1172')
    raise KeyError(name)


SPECS_ALL = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'e180_400', 'rest_0', 'rest_1', 'rest_2', 'mb32']
LAYERS = {'mm2a': ['mm2a_0', 'mm2a_1', 'mm2a_2'], 'e180_400': ['e180_400'], 'rest1172': ['rest_0', 'rest_1', 'rest_2'], 'mb32': ['mb32']}

# 合成 XS の地図の格子 (PROP §2 段 0 (viii))
A_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
LAM_GRID = [0.5, 1.0, 1.5]
BR_SETS = {'ALL': ('gl', 'ice', 'fg', 'none'), 'NOGL': ('ice', 'fg', 'none'), 'NONE': ('none',)}
N_RNG = 20
AH_GRID = [0.6, 0.75, 0.9]       # (a_g, a_h) を別にした格子 (得の側と害の側)


def mu_of(a):
    """P(N(μ,1) > N(0,1)) = a → μ = √2 Φ⁻¹(a)。a = 1 は μ 8 (実質 1)"""
    from statistics import NormalDist
    if a >= 1.0:
        return 8.0
    return 2 ** 0.5 * NormalDist().inv_cdf(a)


def arm_name(a_g, a_h, lam, br, r):
    return f's_g{a_g:.2f}_h{a_h:.2f}_l{lam:.1f}_{br}_r{r:02d}'


def map_arms(asym=True):
    arms = []
    for a in A_GRID:
        for br in BR_SETS:
            for lam in LAM_GRID:
                for r in range(N_RNG):
                    arms.append(arm_name(a, a, lam, br, r))
    if asym:
        for ag in AH_GRID:
            for ah in AH_GRID:
                if ag == ah:
                    continue
                for br in ('ALL', 'NOGL'):
                    for lam in LAM_GRID:
                        for r in range(N_RNG):
                            arms.append(arm_name(ag, ah, lam, br, r))
    return arms


def parse_arm(name):
    """'base' / 'lam0' / 'const' / 's_g.._h.._l.._BR_rNN' → cfg"""
    if name == 'base':
        return dict(mode='off')
    if name == 'lam0':        # XS (a = 1.0) を重み 0 で全分岐に (p113_replay.XS.active で列は渡さない = 経路の検査)
        return dict(mode='synth', a_g=1.0, a_h=1.0, lam=0.0, br=BR_SETS['ALL'], r=0)
    if name == 'const':       # XS 定数 (z = 0) を重み 1 で全分岐に
        return dict(mode='const', lam=1.0, br=BR_SETS['ALL'], r=0)
    p = name.split('_')
    assert p[0] == 's', name
    return dict(mode='synth', a_g=float(p[1][1:]), a_h=float(p[2][1:]), lam=float(p[3][1:]), br=BR_SETS[p[4]], r=int(p[5][1:]))
