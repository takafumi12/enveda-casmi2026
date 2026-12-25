"""PROP-050: fine-tune 16 本の学習曲線 (F100 の val 2% group の hard-neg top-1、step 0 = F100 そのもの)。
出力: experiments/evidence/p050-judge/ft_curves.png
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p050_plot.py
"""
import json, os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FT = os.path.join(ROOT, 'data/processed/p050/ft')
OUT = os.path.join(ROOT, 'experiments/evidence/p050-judge/ft_curves.png')
ARMS = [('ft0', 'FT0', '#2a78d6'), ('ft0_d1', "FT0'", '#eb6834'), ('ftb', 'FTb', '#1baf7a'), ('fta', 'FTa', '#eda100')]

fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
for ax, (view, seed) in zip(axes.ravel(), [(v, s) for v in ('single', 'merged') for s in (7, 17)]):
    for tag, lab, col in ARMS:
        h = json.load(open(os.path.join(FT, f'fp_{view}_{tag}_s{seed}.json')))['hist']
        ax.plot([x['step'] for x in h], [x['val_hardneg_top1'] for x in h], color=col, lw=2, marker='o', ms=4, label=lab)
    ax.set_title(f'{view} s{seed}', fontsize=10)
    ax.grid(color='#dddddd', lw=0.5)
    ax.spines[['top', 'right']].set_visible(False)
for ax in axes[1]:
    ax.set_xlabel('fine-tune step')
for ax in axes[:, 0]:
    ax.set_ylabel('val hard-neg top-1 (F100 val 2%)')
axes[0, 0].legend(frameon=False, fontsize=9)
fig.suptitle('PROP-050 fine-tune: val top-1 (step 0 = F100)', fontsize=11)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=120)
print(OUT)
