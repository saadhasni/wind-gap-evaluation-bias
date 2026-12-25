"""Fig. 1: how 60 surveyed studies handle and report missing data.

Counts are computed from survey/coding.csv (the resolved coding, see
survey/summary.md); bars show the share of studies with a 95 % Wilson interval.
Output: Figure_survey.pdf and Figure_survey.png.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
HERE = os.path.dirname(os.path.abspath(__file__))
BAR, INK, INK2 = '#257de0', '#191919', '#666666'


def yes(col):
    return col.astype(str).str.lower().str.startswith('yes')


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main():
    d = pd.read_csv(os.path.join(HERE, 'survey', 'coding.csv'))
    n = len(d)
    rows = [
        ('Mention missing data', yes(d['C5_missing_mentioned']).sum()),
        ('Report how much is missing', yes(d['C7_amount_reported']).sum()),
        ('Report gap lengths or timing', yes(d['C8_gap_structure']).sum()),
        # gap-aware windows, or missing values excluded from scoring
        ('Keep gaps out of windows or scores', d['C6_handling'].astype(str).str.lower()
         .str.contains('gap-aware|excluded from scoring').sum()),
        ('Compare with persistence', yes(d['C9_persistence']).sum()),
        ('Release code', yes(d['C12_code']).sum()),
        ('Exposed to the shortcut', yes(d['exposed']).sum()),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, k) in zip(y, rows):
        lo, hi = wilson(k, n)
        ax.barh(yi, 100 * k / n, height=0.55, color=BAR, zorder=2)
        ax.plot([100 * lo, 100 * hi], [yi, yi], color=INK, lw=1.2, zorder=3)
        ax.text(100 * hi + 1.5, yi, f'{k} of {n}', va='center', fontsize=8.5, color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel('Share of studies (%), with 95 % Wilson interval', fontsize=9, color=INK2)
    ax.tick_params(axis='x', labelsize=8.5, colors=INK2)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color='#e6e6e6', lw=0.6, zorder=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#bbbbbb')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(HERE, f'Figure_survey.{ext}'), dpi=300)
    for lab, k in rows:
        print(f'{lab:<30} {k:>3}  {100 * k / n:5.1f} %')


if __name__ == '__main__':
    main()
