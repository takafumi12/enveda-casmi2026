"""PROP-119 段 1b の前処理 (.venv、rdkit 2026.3.3): p114 の keys の表 (data/processed/p114/keys/<lane>.pkl) に、alpha_d の PC の list に
新しく入る文字列 (probe の再実行の深い候補) を足す。規則は p114_prep と同じ (universe = 旧 universe ∪ 深い候補、正解と組成が同じか
分子の中で組成が重なる文字列だけ metric key)。旧の文字列の C・K は変えない (足すだけ。組成が重なって新たに key が要る旧の文字列にも足す)。
出力: data/processed/p119/keys/<lane>.pkl (git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p119_prep.py e180_400 ...
"""
import os, pickle, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402
import p114_spec as SP  # noqa: E402
import p119_lists as PL  # noqa: E402

OUT = os.path.join(SP.PR, os.environ.get('P119_OUT', 'p119'), 'keys')   # PROP-121: P119_OUT=p121 で出力先を替える


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in sys.argv[1:]:
        K0 = pickle.load(open(os.path.join(SP.OUT, 'keys', f'{name}.pkl'), 'rb'))
        D = PL.load_lane(name)
        new = {}
        for m in K0:
            pc, _, _, _ = PL.deep_pc_list(D, m)
            ns = [s for s in pc if s not in K0[m]['C']]
            if ns:
                new[m] = list(dict.fromkeys(ns))
        strs = sorted({s for v in new.values() for s in v})
        C = S85.pmap(S85.comp, strs, 256)
        need = set()
        for m, ns in new.items():
            kk = K0[m]
            Cm = dict(kk['C']); Cm.update({s: C[s] for s in ns})
            cnt = Counter(Cm.values())
            need.update(s for s in Cm if (Cm[s] == kk['tc'] or cnt[Cm[s]] > 1) and s not in kk['K'])
        Kn = S85.pmap(S85._mk, sorted(need), 16)
        out, n_add_k = {}, 0
        for m, kk in K0.items():
            o = dict(kk, C=dict(kk['C']), K=dict(kk['K']))
            for s in new.get(m, []):
                o['C'][s] = C[s]
            cnt = Counter(o['C'].values())
            for s in o['C']:
                if s not in o['K'] and (o['C'][s] == o['tc'] or cnt[o['C'][s]] > 1):
                    o['K'][s] = Kn[s]; n_add_k += 1
            out[m] = o
        pickle.dump(out, open(os.path.join(OUT, f'{name}.pkl'), 'wb'))
        print(f'[p119 prep] {name}: 新しい文字列 {len(strs)} (分子 {len(new)})、key を足した {n_add_k}', flush=True)


if __name__ == '__main__':
    main()
