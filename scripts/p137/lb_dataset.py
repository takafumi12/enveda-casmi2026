"""PROP-137 段 2 の 2-4: Dataset casmi26-p137-c (NP_full+守り) と故障注入の木を作る。scripts/p133/lb_dataset.build の写しを腕 NP_full で動かす
(scripts/p135/lb_dataset.py の型)。

写しは inspect で build の source を取り、Dataset 名・kernel 名・重みの出どころ (p137/lb/c0)・prop・故障注入の対象 (x == 'n') だけを置換して exec する
(差は experiments/evidence/p137-smoke/lb_dataset_diff.txt)。module の大域 C0・KIND・DESC・PROV は p137 の値に差し替える。
I5 (v): c128・c127 の部品は casmi26-p130-c と同じバイト (build の中の assert) かつ casmi26-p133a-c の木と同じ sha。違う file の一覧を記録する。
木に載せた重み 8 本に roles.assert_exportable (final_train) を 1 本ずつ。
出力: data/processed/kaggle_assets/casmi26-p137-c/casmi26-p137-c/・casmi26-p137-c-fault/、experiments/evidence/p137-smoke/dataset.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p137/lb_dataset.py
"""
import difflib, inspect, json, os, sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p133'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import lb_dataset as LD  # noqa: E402
from casmi import roles as R  # noqa: E402

WT = Path(ROOT)
EV = WT / 'experiments/evidence/p137-smoke'
REPL = [
    ("def build(x):", "def build_p137(x):"),
    ("name = f'casmi26-p133{x}-c'", "name = 'casmi26-p137-c'"),
    ("src = PR / 'p133/lb/c0' / arm", "src = PR / 'p137/lb/c0' / arm"),
    ("kernel = f'casmi26-p133{x}-src'", "kernel = 'casmi26-p137-src'"),
    ("man = dict(prop='PROP-133',", "man = dict(prop='PROP-137',"),
    ("description=f'PROP-133: engine-1", "description=f'PROP-137: engine-1"),
    ("if x == 'd':", "if x == 'n':"),
    ("f.write('\\n# fault injection (PROP-133 S5)\\n')", "f.write('\\n# fault injection (PROP-137 S5)\\n')"),
]
PROV_REPL = [
    ("# {name} (PROP-133)", "# {name} (PROP-137)"),
    ("`scripts/p133/fit_arms.py --stage arm --arm {arm}` (rules in `experiments/evidence/p133-rule/rules.json`), copied by `scripts/p133/lb_c0.py`",
     "`scripts/p137/fit_x.py --stage arm --arm {arm}` (the training code of `scripts/p133/fit_arms.py`; rules in `experiments/evidence/p137-rule/rules.json`), "
     "copied by `scripts/p137/lb_c0.py`"),
    ("`experiments/evidence/p133-s2/guard.json`", "`experiments/evidence/p137-s2/s2.json`"),
]


def sha(p):
    return LD.sha(p)


def main():
    LD.C0 = WT / 'experiments/evidence/p137-smoke/c0.json'
    LD.KIND = {'n': 'NP_full'}
    LD.DESC = dict(LD.DESC, NP_full='NP_full = the delta re-ranker retrained on the PROP-128 panel H plus the questions of all 241 enveda-np-examples '
                                    'structures of our dev panel (competition train data), through the same training code as A_prime (PROP-137)')
    p = LD.PROV
    for a, b in PROV_REPL:
        assert p.count(a) == 1, a
        p = p.replace(a, b)
    LD.PROV = p
    src = inspect.getsource(LD.build)
    new = src
    for a, b in REPL:
        assert new.count(a) == 1, ('置換の元が 1 か所でない', a)
        new = new.replace(a, b)
    EV.mkdir(parents=True, exist_ok=True)
    (EV / 'lb_dataset_diff.txt').write_text(f'# lb_dataset.build ({inspect.getsourcefile(LD.build)}) との差\n' +
                                            ''.join(difflib.unified_diff(src.splitlines(True), new.splitlines(True), 'build', 'build_p137')))
    exec(compile(new, 'lb_dataset_build_p137', 'exec'), LD.__dict__)
    r = LD.build_p137('n')
    kinds = {f: R.assert_exportable(Path(r['tree']) / 'models' / f, 'p137 lb_dataset の木') for f in r['models']}
    assert len(kinds) == 8 and set(kinds.values()) == {'final_train'}, kinds
    r['weight_kind'] = kinds
    # I5 (v): casmi26-p133a-c の木と比べる
    t137 = Path(r['tree']); t133 = LD.KA / 'casmi26-p133a-c/casmi26-p133a-c'
    f137 = {str(q.relative_to(t137)): sha(q) for q in t137.rglob('*') if q.is_file()}
    f133 = {str(q.relative_to(t133)): sha(q) for q in t133.rglob('*') if q.is_file()}
    same = sorted(k for k in f137 if f133.get(k) == f137[k])
    diff = sorted(k for k in set(f137) | set(f133) if f133.get(k) != f137.get(k))
    allowed = {'MANIFEST.json', 'features.json', 'PROVENANCE.md', 'dataset-metadata.json'} | {f'models/{a}_s{s}.txt' for a in ('NP_full', 'A_prime') for s in LD.SEEDS}
    assert set(diff) <= allowed, ('I5 (v): 重み・MANIFEST・記述以外が違う', sorted(set(diff) - allowed))
    assert all(k in same for k in ('c128/__init__.py', 'c128/inject.py', 'c128/nb.py', 'c127/__init__.py', 'c127/guard.py'))
    r['I5v'] = dict(same_as_p133a_c=same, differ=diff, ok=True)
    json.dump([r], open(EV / 'dataset.json', 'w'), indent=1)
    print('[p137 dataset]', json.dumps({k: r[k] for k in ('name', 'manifest_sha', 'n_trees', 'theta', 'size_mb')}), 'I5v same', same)


if __name__ == '__main__':
    main()
