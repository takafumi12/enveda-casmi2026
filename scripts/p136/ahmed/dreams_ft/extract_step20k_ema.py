"""Re-create fe_D.pt (= work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt, sha256 8ae5bee2c978...) from the pilot_d1 run.

fe_D is NOT the trainer's "best" checkpoint (ckpt/pilot_d1.pt = best EMA, step 18000). It is the EMA weights held in the
trainer's last checkpoint ckpt/pilot_d1_last.pt (written at step 20000 by --save_every 4000, keys model / ema / opt / step /
best / best_val), re-wrapped in the dreams_model.save_dreams_fp format (arch, model, step, nbits, fcfg, bcfg, val, args)
with val = None. The original re-wrap (2026-09-23 16:40) was done interactively; this script writes the same operation
down after the fact and has not been re-run. arch / nbits / fcfg / bcfg / args are copied from the best checkpoint of the
same run, which save_dreams_fp wrote from the same EMA module.

A byte-identical sha256 is not guaranteed (pickle layout / metadata). Use --check to compare every tensor and the
step / nbits / fcfg / bcfg fields against the published file.

python dreams_ft/extract_step20k_ema.py --run_dir work/analysis/dreams_ft --name pilot_d1 \
       --out work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt --check <path to casmi26-v4b-models/fe_D.pt>
"""
import argparse, hashlib, os
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--run_dir', default='work/analysis/dreams_ft')
ap.add_argument('--name', default='pilot_d1')
ap.add_argument('--step', type=int, default=20000)
ap.add_argument('--out', default='work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt')
ap.add_argument('--check', default='', help='published fe_D.pt to compare against (optional)')
a = ap.parse_args()

best = torch.load(os.path.join(a.run_dir, 'ckpt', a.name + '.pt'), map_location='cpu', weights_only=False)
last = torch.load(os.path.join(a.run_dir, 'ckpt', a.name + '_last.pt'), map_location='cpu', weights_only=False)
assert best.get('arch') == 'dreams_fp', 'best checkpoint is not a save_dreams_fp file'
assert last['step'] == a.step, ('last checkpoint step', last['step'])
assert list(last['ema']) == list(best['model']), 'EMA state-dict keys differ from the DreamsFP layout'
# same key order as dreams_model.save_dreams_fp(path, ema, step, extra=dict(val=None, args=...))
out = dict(arch='dreams_fp', model=last['ema'], step=last['step'], nbits=best['nbits'], fcfg=best['fcfg'],
           bcfg=best['bcfg'], val=None, args=best.get('args'))
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
torch.save(out, a.out)
print('wrote', a.out, '| step', out['step'], '| tensors', len(out['model']),
      '| sha256', hashlib.sha256(open(a.out, 'rb').read()).hexdigest(), flush=True)

if a.check:
    ref = torch.load(a.check, map_location='cpu', weights_only=False)
    for k in ('arch', 'step', 'nbits', 'fcfg', 'bcfg'):
        assert ref.get(k) == out[k], ('metadata differs', k, ref.get(k), out[k])
    assert list(ref['model']) == list(out['model']), 'tensor names differ'
    bad = [k for k in out['model'] if not torch.equal(ref['model'][k], out['model'][k])]
    print('check vs', a.check, '| tensors', len(out['model']), '| different', len(bad), bad[:5], flush=True)
    assert not bad
    print('CHECK PASS: identical weights and metadata', flush=True)
