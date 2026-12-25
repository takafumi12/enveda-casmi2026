"""PROP-032: 「置くだけの <slug>-src」の CPU 版 (API で push した v1) を数秒で終わらせる先頭セル。GPU の本番版 (Web の Save Version・hidden rerun) では素通りする。
仮説 (10-09): 同じ kernel の前の版 (CPU v1) が RUNNING の間に、Web で新しい GPU 版を起動すると数分で ERROR・log 空になる → v1 を即終了させて重ならないようにする。
"""
GUARD_CELL = '''# [PROP-032 追加] src の CPU 版 (API で置くだけの v1) はここで止める。GPU (T4) の版・hidden rerun では素通り
import subprocess as _sp
_r = _sp.run(['nvidia-smi', '-L'], capture_output=True, text=True)
CASMI_GPU_GUARD = (_r.returncode == 0 and 'GPU' in _r.stdout)
print('[p032] gpu guard', CASMI_GPU_GUARD, _r.stdout.strip()[:120], flush=True)
if not CASMI_GPU_GUARD:
    import os as _os
    print('[p032] GPU が無い = API で置いただけの CPU 版。kernel ごと止める (Web で GPU T4 にして Save Version)', flush=True)
    _os._exit(3)                 # SystemExit は IPython が捕まえて次のセルへ進みうるので、kernel を終わらせる
assert CASMI_GPU_GUARD
'''
