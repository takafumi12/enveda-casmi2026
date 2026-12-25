"""PROP-087 段 0 の前: 取得した資産を U5 の手順で検査して開く (md5 の照合 → 空の専用ディレクトリに解凍 → 中身の棚卸し → 読み込みの安全)。

信頼しないデータとして扱う: この script は data/external/duallgd の外 (worktree の scripts) に置き、`python -I` で走らせ、
パスは引数で渡す。tar は展開先の外に出る成分 (絶対パス・..) を拒否する。ckpt は torch.load(weights_only=True) を先に試し、
通らなければ pickletools で opcode を調べて危ない呼び出し (os・subprocess・eval 等) が無いかだけを報告する (読み込みはしない)。
出力: experiments/evidence/p087-s0/unpack.json (md5・ファイル一覧・ckpt ごとの読み込みの結果)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python -I scripts/p087_unpack.py \\
         --zenodo /path/to/enveda/data/external/duallgd/zenodo/checkpoints_duallgd.tar.gz \\
         --dest   /path/to/enveda/data/external/duallgd/ckpt \\
         --md5 dbf0c8c10243001835f63f8f04ddaf2e
"""
import argparse, hashlib, io, json, os, pickletools, sys, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EVD = os.path.join(ROOT, 'experiments/evidence/p087-s0')
BAD = ('posix', 'os', 'subprocess', 'sys', 'shutil', 'builtins', 'eval', 'exec', 'system', 'popen', 'runpy', 'importlib')


def md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def safe_members(tf, dest):
    dest = os.path.realpath(dest)
    for m in tf.getmembers():
        p = os.path.realpath(os.path.join(dest, m.name))
        assert p == dest or p.startswith(dest + os.sep), f'展開先の外を指す成分: {m.name}'
        assert not (m.issym() or m.islnk()), f'リンクの成分: {m.name}'
        assert m.isfile() or m.isdir(), f'ふつうのファイルでない成分: {m.name} (type {m.type})'
        yield m


def globals_in_pickle(data):
    """pickle の opcode を読み、STACK_GLOBAL / GLOBAL が参照する (module, name) の組だけを集める (読み込みはしない)。"""
    out, strs = set(), []
    for op, arg, _ in pickletools.genops(io.BytesIO(data)):
        if op.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'BINUNICODE8', 'STRING', 'BINSTRING', 'SHORT_BINSTRING', 'UNICODE'):
            strs.append(arg)
        elif op.name == 'STACK_GLOBAL':
            if len(strs) >= 2:
                out.add((strs[-2], strs[-1]))
        elif op.name == 'GLOBAL':
            out.add(tuple(str(arg).split(' ', 1)) if arg else ('?', '?'))
    return out


def probe_pickle(path, max_bytes=1 << 24):
    """zip 形式の torch ckpt の中の data.pkl を pickletools で走査し、参照する global と危ない名前を報告する。"""
    import zipfile
    out = {}
    if not zipfile.is_zipfile(path):
        return dict(format='not-zip', note='pickletools で調べるには中の data.pkl が要る')
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith('.pkl')]
        out['pkl_entries'] = names[:10]
        hits = []
        for n in names:
            with z.open(n) as f:
                data = f.read(max_bytes)
            buf = io.StringIO()
            try:
                pickletools.dis(io.BytesIO(data), out=buf)
            except Exception as e:                      # 途中で切れた分は無視 (先頭の STACK_GLOBAL を見るのが目的)
                out.setdefault('dis_partial', []).append(f'{n}: {type(e).__name__}')
            gl = globals_in_pickle(data)
            out.setdefault('globals', []).extend(f'{m}.{nm}' for m, nm in sorted(gl))
            for m, nm in gl:
                if any(w == m or w == nm or m.startswith(w + '.') for w in BAD):
                    hits.append(f'{n}: {m}.{nm}')
        out['globals'] = sorted(set(out.get('globals', [])))
        out['suspicious'] = sorted(set(hits))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zenodo', required=True)
    ap.add_argument('--dest', required=True)
    ap.add_argument('--md5', required=True)
    ap.add_argument('--out', default=os.path.join(EVD, 'unpack.json'))
    ap.add_argument('--skip-extract', action='store_true')
    a = ap.parse_args()
    rep = dict(tarball=a.zenodo, dest=a.dest)
    got = md5(a.zenodo)
    rep['md5'] = dict(expected=a.md5, got=got, ok=(got == a.md5))
    assert rep['md5']['ok'], f'md5 が合わない: {got} != {a.md5}'
    if not a.skip_extract:
        assert not os.path.exists(a.dest) or not os.listdir(a.dest), f'展開先が空でない: {a.dest}'
        os.makedirs(a.dest, exist_ok=True)
        with tarfile.open(a.zenodo, 'r:*') as tf:
            tf.extractall(a.dest, members=safe_members(tf, a.dest))
    files = []
    for dp, _, fns in os.walk(a.dest):
        for fn in fns:
            p = os.path.join(dp, fn)
            files.append(dict(path=os.path.relpath(p, a.dest), bytes=os.path.getsize(p)))
    files.sort(key=lambda x: -x['bytes'])
    rep['files'] = files
    rep['n_files'] = len(files)
    ck = [f for f in files if f['path'].endswith(('.ckpt', '.pt', '.pth', '.bin'))]
    rep['checkpoints'] = []
    import torch
    for f in ck:
        p = os.path.join(a.dest, f['path'])
        e = dict(path=f['path'], bytes=f['bytes'], md5=md5(p))
        try:
            obj = torch.load(p, map_location='cpu', weights_only=True)
            e['weights_only'] = 'ok'
            e['top_keys'] = sorted(obj.keys())[:12] if hasattr(obj, 'keys') else type(obj).__name__
        except Exception as ex:
            e['weights_only'] = f'{type(ex).__name__}: {str(ex)[:200]}'
            e['pickle_probe'] = probe_pickle(p)
        rep['checkpoints'].append(e)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(rep, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in rep.items() if k != 'files'}, ensure_ascii=False)[:4000])
    print(f"[files] {len(files)} 本、上位: " + ', '.join(f"{x['path']} {x['bytes']/1e6:.1f}MB" for x in files[:8]))


if __name__ == '__main__':
    main()
