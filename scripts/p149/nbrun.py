"""PROP-149 の smoke の nbrun (提出 NB casmi26-p149-src): δ_R の scripts/p136/nbrun_d.py をそのまま回す薄い包み (Dataset 8 本は δ_R と同じ)。

足すのは 1 つだけ: panel の区画 (mm2a_*) では、最後の段の健全性 (F1 版の NB でセル 57、code の序数 45。土台では cell 56・code 44) が panel の性質で落ちる (ICE の採点済み分子が足りない等、
δ_R の smoke p136/smoke_d と PROP-143・145 の smoke で 3 回とも同じ文言) ので、その AssertionError を参照の smoke の run.json の error と
完全に一致するときだけ記録して続ける (--soft と --soft-from、見出しで決めるので序数に依らない)。F1 版では P1 (セル 56) はその前に走るので、
soft はその後ろの最後のセルを通すだけ (soft の後ろに答えを書き換えるセルが無いことは scripts/p149/usable.py の (4) が見る)。違う失敗・visible・fault ではこれまでどおり落ちる。
kernel-metadata (casmi26-p149-src) の dataset_sources が δ_R (casmi26-p136d-src) と同じことを assert する (nbrun_d は δ_R の物を見る)。
usage: scripts/p149/nbrun.py [--fault] <p096_nbrun の引数...>
"""
import json, os, runpy, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
H56 = '# [PROP-026 追加] 段の健全性 — 記録してから assert する (B3)。採点の経路は変えない'
km = {k: json.load(open(os.path.join(PR, 'kaggle_push', k, 'kernel-metadata.json'))) for k in ('casmi26-p149-src', 'casmi26-p136d-src')}
assert km['casmi26-p149-src']['dataset_sources'] == km['casmi26-p136d-src']['dataset_sources'], 'p149 と δ_R の dataset_sources が違う'
a = sys.argv[1:]
lane = os.path.basename(a[a.index('--work') + 1].rstrip('/'))
if lane.startswith('mm2a_') and '--fault' not in a:
    ref = os.path.join(PR, 'p136/smoke_d', lane, 'run.json')
    e = json.load(open(ref)).get('error') or ''
    assert e.startswith('AssertionError(') and 'ICE の採点済み分子が入力に足りない' in e, ('参照の smoke の cell 56 の落ちが既知の型でない', ref, e[:200])
    sys.argv += ['--soft', H56, '--soft-from', ref]
    print('[p149 nbrun]', lane, 'cell 56 の panel の落ちを許す (参照', ref, ')', e[:200], flush=True)
runpy.run_path(os.path.join(ROOT, 'scripts/p136/nbrun_d.py'), run_name='__main__')
