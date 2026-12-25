"""PROP-104 段 2 (c1027-C、規約の整え): δ′4 の提出 NB (casmi26-p103s-src v2、sha 3974382a、LB 0.403) を写し、
assets の新しい版 (scripts/p104_c_assets.py: 読まない第三者の重み 9 本を外した) で落ちない形に直した提出 NB を作る (push はしない)。

NB の差 (各置換の一致数を assert、置き換えたセルは compile。cell 番号は全セルの 0 始まり = make_nb 系と同じ):
  cell 3  (code1): V3MOD の目印 find('casmi26-v3-models/**/ranker_0.pkl') → os.path.dirname(V3CODE) (同じ dir = casmi26-v3-models)。
          v4b MANIFEST の照合 (コードは不変、MANIFEST.json の files が 59 本になる) の後に、外した 9 本が /kaggle/input に名前で 0 本を assert
  cell 8  (code4): 枠の runner の `assert len(models) == 2` (glob(V3MOD/fpnet_*.pt)) → `== 0` (bank = None は PROP-102p のまま、z は Q だけ)
  cell 11 (code6): MANIFEST_p026 の残りの照合の本数 187 → 178、v4b の MANIFEST.json の sha256 を新しい版に
  markdown 38: PCL の attribution を自前の作り直しの記述に (「files identical by sha256」は δ′4 では誤り)、PROVENANCE.md への案内を足す
  --alpha A (既定 0.6 = 今の値で何も替えない): cell 30 の `ALPHA, KRR = 0.6, 3.0` の ALPHA だけ替える (PROP-105 で束ねるとき用)
  kernel-metadata: 同じ id (kanekotakafumi/casmi26-p103s-src)・同じ dataset_sources (assets は新しい版を Web/API で付ける)
出力: data/processed/kaggle_push/casmi26-p104c-src/{casmi26-p103s.ipynb,kernel-metadata.json,nb_build.json}、evidence experiments/evidence/p104-s2/make_nb.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p104_c_make_nb.py [--alpha 0.6] [--out-name casmi26-p104c-src]
"""
import argparse, difflib, hashlib, json
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
MAIN = (WT / 'data').resolve()
KP = MAIN / 'processed/kaggle_push'
BASE = KP / 'casmi26-p103s-src/casmi26-p103s.ipynb'
BASE_SHA = '3974382a05dc34bdcd9849a4c1c780635dbf9e67d95a31ba4635024b07aab950'
NBNAME = 'casmi26-p103s.ipynb'
EV = WT / 'experiments/evidence/p104-s2'
ASSETS_C = json.load(open(EV / 'assets_c.json'))
OLD_V4B_MAN_SHA = 'c7be3ea3e4692daf1b4ea70ed8143ff06c0e7c55245b9f24e97ae4fd40c63358'
TAG = '[PROP-104 c1027-C]'
REMOVED_GLOBS = ['casmi26-fpnet-full1/fpnet_full1.pt', 'casmi26-v3-models/fpnet_*.pt', 'casmi26-v3-models/ranker_0.pkl',
                 'casmi26-v4b-models/fpnet_0.pt', 'casmi26-v4b-models/fe_[ABD].pt', 'casmi26-v4b-models/ranker_v4b.pkl',
                 'fpnet_full1.pt', 'fe_A.pt', 'fe_B.pt', 'fe_D.pt', 'ranker_v4b.pkl']


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def rep(s, old, new, what, n=1):
    assert s.count(old) == n, (what, s.count(old), old[:160])
    return s.replace(old, new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alpha', type=float, default=0.6)
    ap.add_argument('--out-name', default='casmi26-p104c-src')
    a = ap.parse_args()
    raw = BASE.read_bytes()
    assert sha_b(raw) == BASE_SHA, 'δ′4 の NB の sha が違う'
    nb = json.loads(raw)
    C = nb['cells']
    S = lambda i: ''.join(C[i]['source'])
    orig = [S(i) for i in range(len(C))]
    assert len(C) == 46 and S(3).startswith('# CASMI26 v4n') and S(8).startswith('V17_PATCH') and S(11).startswith('# [PROP-071 追加]')
    assert S(30).startswith('# [PROP-042 置換: cell 19') and S(38).startswith('# [PROP-084 追加] PubChemLite attribution')
    # cell 3
    s = S(3)
    s = rep(s, "V3MOD = os.path.dirname(find('casmi26-v3-models/**/ranker_0.pkl'))\n",
            f"V3MOD = os.path.dirname(V3CODE)   # {TAG} 目印の ranker_0.pkl (v3 の重み) は Dataset から外した。同じ dir (casmi26-v3-models) を指す\n",
            'cell3 V3MOD')
    s = rep(s, "assert not bad, f'dataset files differ from MANIFEST.json: {bad}'\n",
            "assert not bad, f'dataset files differ from MANIFEST.json: {bad}'\n"
            f"# {TAG} 読まない第三者の重み 9 本 (fpnet_full1・v3 の fpnet_0/1・ranker_0・v4b の fpnet_0・fe_A/B/D・ranker_v4b) は Dataset から外した → 名前で 0 本\n"
            f"_P104C_GLOBS = {REMOVED_GLOBS!r}\n"
            "_P104C_LEFT = sorted({p for g in _P104C_GLOBS for p in glob.glob(f'/kaggle/input/**/{g}', recursive=True)})\n"
            "_P104C_V3OK = os.path.isdir(os.path.join(V3MOD, 'code', 'casmi')) and os.path.basename(V3MOD) == 'casmi26-v3-models'\n"
            "print('[p104c] removed weights left', _P104C_LEFT, '| V3MOD', V3MOD, _P104C_V3OK, '| v4b MANIFEST files', len(MAN['files']), flush=True)\n"
            "assert not _P104C_LEFT and _P104C_V3OK and len(MAN['files']) == 59, ('[p104c] 外した重みが残っているか V3MOD・v4b MANIFEST が違う', _P104C_LEFT, V3MOD, len(MAN['files']))\n",
            'cell3 assert')
    C[3]['source'] = s
    # cell 8 (枠の runner)
    s = S(8)
    s = rep(s, "open('/kaggle/working/pc_runner.py', 'w').write(RUNNER)\n",
            f"# {TAG} v3 の fpnet_0/1 は Dataset から外した (bank = None は PROP-102p のまま) → runner の glob は 0 本を確かめる\n"
            "_o104c = \"    assert len(models) == 2, models\\n\"\n"
            "assert RUNNER.count(_o104c) == 1, _o104c\n"
            "RUNNER = RUNNER.replace(_o104c, \"    assert len(models) == 0, models   # [PROP-104 c1027-C] v3 の fpnet_0/1 は Dataset から外した\\n\")\n"
            "open('/kaggle/working/pc_runner.py', 'w').write(RUNNER)\n", 'cell8 runner')
    C[8]['source'] = s
    # cell 11
    s = S(11)
    s = rep(s, OLD_V4B_MAN_SHA, ASSETS_C['v4b_manifest_sha'], 'cell11 v4b MANIFEST sha')
    s = rep(s, "len(_keep71) != 187", "len(_keep71) != 178", 'cell11 187')
    s = rep(s, "    _diff71 = [k for k", f"    # {TAG} 照合の本数 187 → 178 (外した第三者の重み 9 本を MANIFEST_p026 の写しから消した)。v4b の MANIFEST.json の sha256 も新しい版\n    _diff71 = [k for k", 'cell11 comment')
    C[11]['source'] = s
    # cell 30 ALPHA
    if a.alpha != 0.6:
        s = S(30)
        s = rep(s, 'ALPHA, KRR = 0.6, 3.0', f'ALPHA, KRR = {a.alpha!r}, 3.0   # [PROP-105] ALPHA 0.6 → {a.alpha!r}', 'cell30 ALPHA')
        C[30]['source'] = s
    # markdown 38
    s = S(38)
    old = s[s.index('Engine 2 also reads'):]
    new = ('Engine 2 also reads `kanekotakafumi/casmi26-p103-pcl`: fingerprints of PubChemLite structures absent from COCONUT, '
           '**rebuilt by our own code** from the PubChemLite release (scripts and versions in `PROVENANCE.md` of `casmi26-p103-assets`). '
           'Upstream: PubChemLite for Exposomics, Schymanski et al. (2021) J Cheminform 13:19, doi:10.1186/s13321-021-00489-0; '
           'data on Zenodo (concept DOI 10.5281/zenodo.5995885), CC BY 4.0.\n\n'
           f'{TAG} **Provenance.** `casmi26-p103-assets/PROVENANCE.md` lists, for every external database, the release or download date, '
           'and for every intermediate file in the four input datasets the code that builds it. Nine third-party weight files that this '
           'notebook never loads as models were removed from the dataset.')
    C[38]['source'] = s.replace(old, new)
    for i in (3, 8, 11, 30):
        compile(S(i), f'cell{i}', 'exec')
    changed = [i for i in range(len(C)) if S(i) != orig[i]]
    OUTD = KP / a.out_name
    OUTD.mkdir(parents=True, exist_ok=True)
    out = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'
    (OUTD / NBNAME).write_text(out)
    km = json.load(open(KP / 'casmi26-p103s-src/kernel-metadata.json'))
    assert km['enable_gpu'] is False and km['enable_internet'] is False and km['is_private'] is True
    json.dump(km, open(OUTD / 'kernel-metadata.json', 'w'), indent=1)
    diff = {i: [l for l in difflib.unified_diff(orig[i].split('\n'), S(i).split('\n'), lineterm='', n=0) if l[:1] in '+-' and l[:3] not in ('+++', '---')]
            for i in changed}
    res = dict(base=str(BASE), base_sha=BASE_SHA, out=str(OUTD / NBNAME), out_sha=sha_b(out.encode()), alpha=a.alpha,
               changed_cells=changed, v4b_manifest_sha=ASSETS_C['v4b_manifest_sha'], removed=ASSETS_C['removed'], diff=diff)
    json.dump(res, open(OUTD / 'nb_build.json', 'w'), indent=1, ensure_ascii=False)
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / ('make_nb.json' if a.out_name == 'casmi26-p104c-src' else f'make_nb_{a.out_name}.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p104 c make_nb]', json.dumps({k: v for k, v in res.items() if k != 'diff'}, ensure_ascii=False))
    for i, d in diff.items():
        print(f'--- cell {i}: +{sum(l[0] == "+" for l in d)} -{sum(l[0] == "-" for l in d)}')


if __name__ == '__main__':
    main()
