"""train.parquet -> work/spec_meta.parquet + work/spec_{off,mz,it}.npy (see casmi/build.py)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from casmi.build import build_spec_cache

if __name__ == '__main__':
    build_spec_cache('data/train.parquet', 'work')
