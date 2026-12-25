"""engine (v3 の code/casmi)・ICE (fuse)・GL (gl_fuse) の module の読み込み (PROP-132 R1 K1、元 = p071_replay._mods・p070_gate0.ASSET/WK)。

**`casmi` (この src の package) を import しない**: engine の code も `casmi` という package なので、src の casmi が sys.modules に在ると
`from casmi import chem` が落ちる。scripts/srcload.load で path から読む。
"""
import functools, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# PROP-147 (11-14): casmi26-p026-b420-assets が data から消えていた (11-09 の hx の glice plan までは在った)。env CASMI_FWD_ASSET で
# 同じ file を持つ dir (casmi26-p071-assets: MANIFEST_p026 の 190 file のうち 187 が sha 一致、欠けは chebi-lipidmaps の 3 つで engine・GL/ICE は読まない) へ向ける
ASSET = os.environ.get('CASMI_FWD_ASSET') or os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets')
WK = 'kroot/kaggle/working'


def mods(asset):
    """(chem, ice_fuse, gl_fuse)。chem.score_key は process 全体で 1 回だけ lru で包む (再生だけの memo、値は変わらない)"""
    sys.path.insert(0, os.path.join(asset, 'casmi26-v3-models/code'))
    sys.path.append(os.path.join(asset, 'casmi26-iceberg'))
    sys.path.append(os.path.join(asset, 'casmi26-glacier'))
    from casmi import chem
    import fuse as ice_fuse, gl_fuse
    if not hasattr(chem.score_key, 'cache_info'):
        chem.score_key = functools.lru_cache(maxsize=None)(chem.score_key)
    return chem, ice_fuse, gl_fuse
