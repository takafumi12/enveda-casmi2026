"""PROP-067 提出 NB の部品の文字列 (唯一の場所): GLACIER の重みの差し替えセル・cell 15 の 1 行の置き換え・健全性セル。

FT の重み = F25_s1 (p067-judge の choice、data/processed/p067/ckpt/F25_s1.pt) を private Dataset casmi26-p067-glacier-ft の
glacier_ft.pt として置き、攻めの casmi26-glacier の package を /kaggle/working に写して ckpt/glacier.pt だけ差し替える。
cell 15 の GL (gl_work) と N0F2 の 2 回目の GL (gl_work2) はどちらも GL_PKG を使うので、1 行の置き換えで両方が FT を読む。
差し替えに失敗したら公式の重みに黙って戻らずに止める (cell 15 の try/except の外で assert)。
"""

TAG = '# [PROP-067'
FT_SHA = 'e685a927f74088b8c83024246eb817cbd7a684ce986fa8e816174b87d0c3ae8c'

PREP = '''# [PROP-067 追加] GLACIER の重みを train で fine-tune したもの (F25_s1、ledger p067-judge) に差し替える。
# 攻めの casmi26-glacier の package を /kaggle/working に写し、ckpt/glacier.pt だけ private Dataset casmi26-p067-glacier-ft の
# glacier_ft.pt に置き換える。cell 15 の GL と N0F2 の 2 回目の GL はどちらも GL_PKG (= P67_GL_PKG) を使う。
# 失敗したら公式の重みに黙って戻らずに止める (下の cell 15 の try/except に入る前に assert)。
import shutil as _sh67, hashlib as _hl67
P67_FT_SHA = '{sha}'
def _sha67(p, n=1 << 22):
    h = _hl67.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()
_src67 = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))
_ck67 = find('casmi26-p067-glacier-ft/**/glacier_ft.pt')
assert _sha67(_ck67) == P67_FT_SHA, f'[p067] FT の重みの sha256 が違う: {{_ck67}}'
P67_GL_PKG = '/kaggle/working/p067_gl/casmi26-glacier'
if os.path.exists(P67_GL_PKG):
    _sh67.rmtree(P67_GL_PKG)
_sh67.copytree(_src67, P67_GL_PKG, ignore=_sh67.ignore_patterns('glacier.pt', '__pycache__'))
os.makedirs(os.path.join(P67_GL_PKG, 'ckpt'), exist_ok=True)
_sh67.copy(_ck67, os.path.join(P67_GL_PKG, 'ckpt', 'glacier.pt'))
assert _sha67(os.path.join(P67_GL_PKG, 'ckpt', 'glacier.pt')) == P67_FT_SHA, '[p067] 写した重みの sha256 が違う'
assert os.path.exists(os.path.join(P67_GL_PKG, 'gl_runner.py')) and os.path.exists(os.path.join(P67_GL_PKG, 'gl_fuse.py'))
print('[p067] GLACIER の重みを差し替えた:', P67_GL_PKG, 'src', _src67, 'ckpt', _ck67, flush=True)
'''.format(sha=FT_SHA)

C15_OLD = "    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))\n"
C15_NEW = "    GL_PKG = P67_GL_PKG   # [PROP-067 置換] fine-tune した重みを置いた package (元: os.path.dirname(find('casmi26-glacier/**/gl_runner.py')))\n"

HEALTH = '''# [PROP-067 追加] GLACIER の重みの差し替えの健全性 — 記録してから assert。採点の経路は変えない
_h67 = dict(gl_pkg=globals().get('GL_PKG'), expected=P67_GL_PKG,
            ckpt_sha=_sha67(os.path.join(P67_GL_PKG, 'ckpt', 'glacier.pt')),
            n_gl_items=len(globals().get('gl_items') or []),
            n_gl_mol=sum(1 for v in GL_SCORES.values() if isinstance(v, dict) and any(x is not None for x in v.values())) if isinstance(GL_SCORES, dict) else 0,
            gl_health=str(globals().get('CLAW_GL_HEALTH')))
json.dump(_h67, open('/kaggle/working/p067_health.json', 'w'), indent=1)
print('[p067] health', _h67, flush=True)
assert _h67['gl_pkg'] == P67_GL_PKG, '[p067] cell 15 の GL_PKG が差し替え先でない'
assert _h67['ckpt_sha'] == P67_FT_SHA, '[p067] GL_PKG の重みが FT でない'
assert _h67['n_gl_items'] > 0 and _h67['n_gl_mol'] > 0, '[p067] GL の点が 0 分子 (GL が落ちて公式も FT も使われていない)'
print('[p067] HEALTH_OK', flush=True)
'''
