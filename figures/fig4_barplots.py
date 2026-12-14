import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import FONT, COL

EARLY_CUTOFF = 2019
csv_path = 'papers.csv'
rows = [r for r in csv.DictReader(open(csv_path, encoding='utf-8')) if r['section'] in ('element', 'array', 'meta', 'em')]

areas = [('element', 'Single-element antennas', '#1f3864'), ('array', 'Antenna arrays', '#4f81bd'),
         ('meta', 'Metasurfaces and RIS', '#8fb3dc'), ('em', 'PIML-accelerated EM solvers', '#c9c9c9')]
first = min(int(r['year']) for r in rows); last = max(int(r['year']) for r in rows)
bins = [f'{first}–{EARLY_CUTOFF}'] + [str(y) for y in range(EARLY_CUTOFF + 1, last + 1)]
def b(y): return bins[0] if y <= EARLY_CUTOFF else str(y)
cnt = {k: [sum(1 for r in rows if r['section'] == k and b(int(r['year'])) == x) for x in bins] for k, *_ in areas}

plt.rcParams.update({'font.family': FONT, 'font.size': 9})
fig, ax = plt.subplots(figsize=(6.3, 3.0))
bottom = [0] * len(bins)
for k, name, c in areas:
    ax.bar(bins, cnt[k], bottom=bottom, color=c, edgecolor=COL['edge'], linewidth=0.6, width=0.65, label=name)
    bottom = [a + v for a, v in zip(bottom, cnt[k])]
for x, t in zip(bins, bottom):
    ax.text(x, t + 0.3, str(t), ha='center', va='bottom', fontsize=8.5)
ax.set_ylabel('Number of studies')
ax.set_ylim(0, max(bottom) * 1.18)
ax.spines[['top', 'right']].set_visible(False)
ax.yaxis.grid(True, color='#e5e5e5', linewidth=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc='upper left')
fig.tight_layout()
fig.savefig('fig5_studies_per_year.pdf'); fig.savefig('fig5_studies_per_year.png', dpi=200)
print(dict(zip(bins, bottom)), sum(bottom))
