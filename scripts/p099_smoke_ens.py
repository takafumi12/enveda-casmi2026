"""PROP-099 案 B の smoke の照合 (規則 p099-impl-rule の許容、p099-ens-rule): 平均の head (seed 1〜5) の提出 NB を cell 4 まで通した
E180 400・jnp_c1 と、手元の枠 (scripts/p099_frame.py --ens、data/processed/p099/frame/<panel>_ens.json の w 0.3) を比べる。
qz は head ごとに手元の qz/<panel>_s<k>.npz と cos >= 0.9999、枠の 25 本の key の集合の一致 >= 0.98。最終の identity は下流が同じ code なので
p099-impl (jnp_c1 で 0/250) を引き継ぐ。出力 experiments/evidence/p099-ens/smoke.json"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p099_smoke_cmp as C
C.SM = os.path.join(C.MAIN, 'processed/p099/smoke_ens')
out = {}
for p in ('e180_400', 'jnp_c1'):
    F = json.load(open(os.path.join(C.P99, 'frame', f'{p}_ens.json')))['mol']
    ref = {m: r['arms']['0.3']['pc_keys'] for m, r in F.items() if r.get('arms')}
    q = [C.qz_cmp(p, os.path.join(C.P99, 'qz', f'{p}_s{k + 1}.npz'), k) for k in range(5)]
    out[p] = dict(qz=q, qz_pass=all(x['pass_'] for x in q), frame=C.frame_cmp(p, ref))
for nm in ('visible', 'fault_w0'):
    R = json.load(open(os.path.join(C.SM, nm, 'run.json')))
    out[nm] = dict(ok=R.get('ok'), error=(R.get('error') or '')[:200])
out['pass_all'] = bool(all(out[p]['qz_pass'] and out[p]['frame']['pass_'] for p in ('e180_400', 'jnp_c1')) and out['visible']['ok']
                       and 'msa が付いた分子が足りない' in out['fault_w0']['error'])
os.makedirs(os.path.join(ROOT, 'experiments/evidence/p099-ens'), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p099-ens/smoke.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
