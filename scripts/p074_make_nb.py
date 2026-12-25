"""PROP-074: 攻めの本線 casmi26-p071-src v2 (LB 0.451、38 セル) の engine 2 の GBM の max_depth を 6 → 7 (2 か所) にし、健全性セル 1 つを足した提出 NB を作る。

変える場所 (文字列は scripts/p074_parts.py):
  - engine 2 のセル (code 4) の ENG_FILES の行の `max_depth=6` 2 か所 → 7 (+ その行の直前にコメント 1 行)。他の行は無改変
  - HEALTH (scripts/p074_parts.health) を BIO の健全性セル ([PROP-071 追加] 新 BIO) の直後に挿入
  - 陽性対照の期待値 = 本線 p071-src v2 の Kaggle の commit の eng_lists.json (data/processed/p074/k071out) の指紋 (これと違うこと) と
    手元の depth 7 の可視 12 分子の 1 位 (data/processed/p074/e2/d7/visible12)
他のセルは無改変 (sha256 で assert)、土台 = push 済み p071-src (nb_build.json の sha256 と照合)。kernel-metadata は slug と enable_gpu=False だけ替える。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p074_make_nb.py --out data/processed/kaggle_push/casmi26-p074-src --slug casmi26-p074-src
"""
import argparse, ast, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell
import p074_parts as Q

P071_DIR = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p071-src')
E2 = os.path.join(ROOT, 'data/processed/p074/e2')


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def eng_files(cell):
    line = [l for l in cell.splitlines() if l.startswith('ENG_FILES = {')]
    assert len(line) == 1
    return ast.literal_eval(line[0].split('=', 1)[1].strip()), line[0]


def runner_src(cell):
    head = "open(os.path.join(ENG_DIR, 'eng_runner.py'), 'w').write("
    j = cell.find(head)
    line = cell[j:cell.find('\n', j)]
    return eval(line[len(head):-1])


def expected():
    """可視 12 分子の陽性対照の期待値: 本線 p071-src v2 の Kaggle の commit の engine 2 の list の指紋 (data/processed/p074/k071out) と、
    手元の depth 7 の 1 位。手元の depth 6 は Kaggle と 1 位・候補の集合は同じだが 2-25 位の順が違う (control に記録)"""
    d7 = json.load(open(os.path.join(E2, 'd7/visible12/eng_lists.json')))
    d6 = json.load(open(os.path.join(E2, 'd6/visible12/eng_lists.json')))
    kg = json.load(open(os.path.join(ROOT, 'data/processed/p074/k071out/eng_lists.json')))
    mids = sorted(kg)
    assert len(mids) == 12 and sorted(d6) == mids and sorted(d7) == mids, (len(mids), sorted(d6)[:3])
    sig_k71 = {m: Q.list_sig(kg[m]['smiles']) for m in mids}
    top1 = {m: d7[m]['smiles'][0] for m in mids}
    ctl = dict(n=len(mids), local_d6_eq_kaggle_list=sum(Q.list_sig(d6[m]['smiles']) == sig_k71[m] for m in mids),
               local_d6_eq_kaggle_top1=sum(d6[m]['smiles'][0] == kg[m]['smiles'][0] for m in mids),
               local_d7_differ_local_d6=sum(Q.list_sig(d7[m]['smiles']) != Q.list_sig(d6[m]['smiles']) for m in mids),
               local_d7_top1_eq_kaggle_d6=sum(d7[m]['smiles'][0] == kg[m]['smiles'][0] for m in mids))
    assert ctl['local_d6_eq_kaggle_top1'] == 12, ctl
    return top1, sig_k71, ctl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    assert os.path.abspath(a.out) != os.path.abspath(P071_DIR), '土台の dir に書かない'
    nb = json.load(open(os.path.join(P071_DIR, 'casmi26-p071.ipynb')))
    md = json.load(open(os.path.join(P071_DIR, 'kernel-metadata.json')))
    b71 = json.load(open(os.path.join(P071_DIR, 'nb_build.json')))
    cells = nb['cells']
    srcs = [src(c) for c in cells]
    assert len(cells) == 38
    assert all(h in map(Q.sha, srcs) for h in list(b71['added'].values()) + list(b71['changed'].values())), '土台が push した p071-src と違う'
    assert not any(s.startswith(Q.TAG) for s in srcs)

    def one(head):
        i = [k for k, s in enumerate(srcs) if cells[k]['cell_type'] == 'code' and s.startswith(head)]
        assert len(i) == 1, (head, i)
        return i[0]
    ie, ib = one(Q.ENG_HEAD), one(Q.BIO_TAG)
    assert ib == ie + 1
    s_e = srcs[ie]
    EF, line = eng_files(s_e)
    assert line.count(Q.DEPTH_OLD) == 2 and line.count(Q.DEPTH_NEW) == 0
    assert EF['casmi_engine.py'].count(Q.DEPTH_OLD) == 1 and EF['pv.py'].count(Q.DEPTH_OLD) == 1
    n_line = line.replace(Q.DEPTH_OLD, Q.DEPTH_NEW)
    n_e = s_e.replace(line, Q.ENG_COMMENT + n_line)
    EF2, _ = eng_files(n_e)
    changed = {k for k in EF if EF[k] != EF2[k]}
    assert changed == {'casmi_engine.py', 'pv.py'}, changed
    for k in changed:
        assert EF2[k].replace(Q.DEPTH_NEW, Q.DEPTH_OLD) == EF[k]
    rs = runner_src(n_e)
    assert Q.sha(rs) == Q.RUNNER_SHA and runner_src(s_e) == rs
    # 手元の d7 (gate 0 の置き換えと同じ) の 2 file と一致することも確かめる (p074_e2.patched('d7') の時間の log 行を除く)
    import p074_e2 as P
    loc = P.patched('d7')
    for a_, b_ in P.TIMING:
        loc['casmi_engine.py'] = loc['casmi_engine.py'].replace(b_, a_)
    assert loc['casmi_engine.py'] == EF2['casmi_engine.py'] and loc['pv.py'] == EF2['pv.py'], '手元の d7 と提出の engine 2 が違う'
    orig = {k: Q.sha(EF[k]) for k in ('casmi_engine.py', 'pv.py', 'pv_fp.py')}
    orig['eng_runner.py'] = Q.RUNNER_SHA
    new = {k: Q.sha(EF2[k]) for k in ('casmi_engine.py', 'pv.py')}
    top1, sig_k71, ctl = expected()
    H = Q.health(orig, new, top1, sig_k71)
    compile(H, 'p074', 'exec')
    out = []
    for i, c in enumerate(cells):
        out.append(dict(c, source=n_e) if i == ie else c)
        if i == ib:
            out.append(code_cell(H))
    keep = [Q.sha(src(c)) for c in out if not src(c).startswith(Q.TAG)]
    ref = [Q.sha(s) for s in srcs]
    ref[ie] = Q.sha(n_e)
    assert keep == ref, '土台のセルが変わった'
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p074.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False)   # src 方式: CPU のみで置く
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(arm='本線 p071 + engine 2 の GBM の max_depth 6 → 7 (2 か所、seed の行なし)', slug=a.slug, base='casmi26-p071-src',
                n_cells_base=len(cells), n_cells_out=len(out), changed=dict(engine2=Q.sha(n_e)), added=dict(p074_health=Q.sha(H)),
                eng_sha_orig=orig, eng_sha_new=new, control=ctl, dataset_sources=md['dataset_sources'], insert_after=dict(p074_health=ib))
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
