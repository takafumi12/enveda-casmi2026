"""PROP-112 段 2c: δ′ v5 の提出 NB を作る (push はしない)。土台 = δ′ v4 の NB (casmi26-p104c-src、sha 25c46af6、LB 0.403)。

NB の差 (各置換の一致数を assert、置き換えた code セルは compile):
  code cell 9 (全セルの序数 15): `P102P_OWN_SHA, P102P_MAN_SHA` を own v2 (scripts/p112_own.py の own.json) の ranker の sha と MANIFEST の sha に
  markdown 38: LICENSE の記述に MultiMS2 (CC0) を学習に使った ranker の 1 文
  kernel-metadata: 同じ id (kanekotakafumi/casmi26-p103s-src)・同じ dataset_sources (own・assets は新しい版を API の push で付く最新版で読む)
  --own-json / --out-name: 故障注入の NB (古い MANIFEST の定数のまま) 用に置換を外す --no-sha
出力: data/processed/kaggle_push/<out-name>/{casmi26-p103s.ipynb,kernel-metadata.json,nb_build.json}、
      evidence experiments/evidence/p112-smoke/make_nb.json・nb_diff.txt
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p112_make_nb.py [--out-name casmi26-p112-src] [--no-sha]
"""
import argparse, difflib, hashlib, json
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
MAIN = (WT / 'data').resolve()
KP = MAIN / 'processed/kaggle_push'
BASE = KP / 'casmi26-p104c-src/casmi26-p103s.ipynb'
BASE_SHA = '25c46af6'
NBNAME = 'casmi26-p103s.ipynb'
EV = WT / 'experiments/evidence/p112-smoke'
OLD = ("P102P_OWN_SHA, P102P_MAN_SHA = 'aa48ddfbbe3407db6ff680d788860337195e8544994efeb2152afbce1c4b71b7', "
       "'fc2e7975d75b70feafdb90f8d775ae2a51cef930cb519242388af73e64fea393'")
TAG = '[PROP-112]'
MD_ADD = (f'\n\n{TAG} **Engine-1 ranker.** `casmi26-p103-own/p103_p2nodv_s11.pkl` (version 2) was trained by us on competition-train rows '
          'plus MultiMS2 spectra (Povoa Correia, Rutz, Zamboni; Zenodo 10.5281/zenodo.17250693, CC0-1.0), obtained via the Kaggle Dataset '
          '`sergiomalv/casmi-open-msms-spectra`. Details in `LICENSE-NOTICE.txt` of `casmi26-p103-own` and in `PROVENANCE.md` (§1 S9, §2d).')


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-name', default='casmi26-p112-src')
    ap.add_argument('--no-sha', action='store_true', help='cell 9 の定数を v4 のまま (故障注入: 新しい own で assert が発火するはず)')
    a = ap.parse_args()
    raw = BASE.read_bytes()
    assert sha_b(raw).startswith(BASE_SHA), 'δ′ v4 の NB の sha が違う'
    nb = json.loads(raw)
    C = nb['cells']
    S = lambda i: ''.join(C[i]['source'])
    orig = [S(i) for i in range(len(C))]
    own = json.load(open(EV / 'own.json'))
    assert own['ranker_sha'].startswith('87fcb3e3')
    hits = [i for i in range(len(C)) if OLD in S(i)]
    code_idx = [i for i in range(len(C)) if C[i]['cell_type'] == 'code']
    assert len(hits) == 1 and code_idx.index(hits[0]) == 9, (hits, code_idx.index(hits[0]) if hits else None)
    i9 = hits[0]
    if not a.no_sha:
        new = f"P102P_OWN_SHA, P102P_MAN_SHA = '{own['ranker_sha']}', '{own['manifest_sha']}'   # {TAG} own v2 (ranker 9c′)"
        C[i9]['source'] = S(i9).replace(OLD, new)
        compile(S(i9), f'cell{i9}', 'exec')
    assert C[38]['cell_type'] == 'markdown' and S(38).startswith('# [PROP-084 追加] PubChemLite attribution')
    C[38]['source'] = S(38) + MD_ADD
    changed = [i for i in range(len(C)) if S(i) != orig[i]]
    assert changed == ([i9, 38] if not a.no_sha else [38]), changed
    OUTD = KP / a.out_name
    OUTD.mkdir(parents=True, exist_ok=True)
    out = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'
    (OUTD / NBNAME).write_text(out)
    km = json.load(open(KP / 'casmi26-p104c-src/kernel-metadata.json'))
    assert km['id'] == 'kanekotakafumi/casmi26-p103s-src' and km['enable_gpu'] is False and km['enable_internet'] is False and km['is_private'] is True
    json.dump(km, open(OUTD / 'kernel-metadata.json', 'w'), indent=1)
    diff = {i: [l for l in difflib.unified_diff(orig[i].split('\n'), S(i).split('\n'), lineterm='', n=0) if l[:1] in '+-' and l[:3] not in ('+++', '---')]
            for i in changed}
    res = dict(base=str(BASE), base_sha=sha_b(raw), out=str(OUTD / NBNAME), out_sha=sha_b(out.encode()), no_sha=a.no_sha,
               changed_cells=changed, code_cell9_index=i9, ranker_sha=own['ranker_sha'], own_manifest_sha=own['manifest_sha'], diff=diff)
    json.dump(res, open(OUTD / 'nb_build.json', 'w'), indent=1, ensure_ascii=False)
    EV.mkdir(parents=True, exist_ok=True)
    tag = '' if a.out_name == 'casmi26-p112-src' else f'_{a.out_name}'
    json.dump(res, open(EV / f'make_nb{tag}.json', 'w'), indent=1, ensure_ascii=False)
    (EV / f'nb_diff{tag}.txt').write_text('\n'.join(f'--- cell {i}\n' + '\n'.join(d) for i, d in diff.items()) + '\n')
    print('[p112 make_nb]', json.dumps({k: v for k, v in res.items() if k != 'diff'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
