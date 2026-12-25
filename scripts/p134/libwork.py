"""PROP-134 段 2 (c): p116_r0 / p117_feat の library の WORK (p112/runs/9c/e180_400/kroot/kaggle/working/work) は spec_it・spec_mz・spec_off が
11-03 の片付け (disk_rules の kroot_spec_npy) で消えている → p130_t300.work_dir と同じ型で、WORK の残りの file + spec_* を
p042/local/mb116 の実体 (disk_rules の keep、spec_meta.parquet の sha が同じ) へのリンクで data/processed/p134/libwork/ に組む。
p116_r0 は env P116_WORK でこの dir を読む。identity は scripts/p134/feat117_id.py (11-01 の p117/feat と全列一致)。
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p134/libwork.py
"""
import hashlib, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
SRC = os.path.join(PR, 'p112/runs/9c/e180_400/kroot/kaggle/working/work')
SPEC_SRC = os.path.join(PR, 'p042/local/mb116/kroot/kaggle/working/work')
OUT = os.path.join(PR, 'p134/libwork')
SPEC = ('spec_it.npy', 'spec_mz.npy', 'spec_off.npy')


def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as fo:
        for b in iter(lambda: fo.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    assert sha(os.path.join(SRC, 'spec_meta.parquet')) == sha(os.path.join(SPEC_SRC, 'spec_meta.parquet')), 'spec_meta が違う'
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(SRC):
        assert f not in SPEC, f
        t = os.path.join(OUT, f)
        if not os.path.lexists(t):
            os.symlink(os.path.realpath(os.path.join(SRC, f)), t)
    for f in SPEC:
        t = os.path.join(OUT, f)
        if not os.path.lexists(t):
            os.symlink(os.path.realpath(os.path.join(SPEC_SRC, f)), t)
    print('[p134 libwork]', OUT, sorted(os.listdir(OUT)))


if __name__ == '__main__':
    main()
