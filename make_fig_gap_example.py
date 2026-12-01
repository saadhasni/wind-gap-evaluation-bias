"""Fig. 1: forecast times one 20-minute outage removes from a gap-aware evaluation (D3)."""
import os
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import final_pipeline as FP

DATA = sys.argv[1] if len(sys.argv) > 1 else HERE        # folder holding onshore/
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'Figure_gap_example')
W, H, SEQ = 60, 1, 36
STEP = pd.Timedelta('10min')
T0, T1 = pd.Timestamp('2015-09-22 12:30'), pd.Timestamp('2015-09-23 12:30')
GREEN, GREY, INK, MUTED = '#1D9E75', '#B4B8BD', '#222222', '#6B7076'

s = FP.load_onshore(DATA)
valid = FP.valid_rows_for_horizon(s, FP.build_features_segmented(s, STEP), H, SEQ)

win = (s.index >= T0) & (s.index <= T1)
sw, vw = s[win], valid[win]
gaps = [(a, b) for a, b in zip(sw.index[:-1], sw.index[1:]) if b - a > STEP]
assert len(gaps) == 1 and vw[0]
g0, g1 = gaps[0]
lost = int((~vw).sum())

fig, (ax, st) = plt.subplots(2, 1, figsize=(7.0, 3.3), sharex=True,
                             gridspec_kw=dict(height_ratios=[4.2, 0.55], hspace=0.08))
ax.plot(sw.index, sw.values, color=INK, lw=1.3)
ax.axvspan(g0 + STEP / 2, g1 - STEP / 2, color=GREY, alpha=0.55, lw=0)
ymax = sw.max()
ax.set_ylim(sw.min() - 1.0, ymax + 2.6)
ax.set_yticks(range(4, int(ymax) + 2, 2))
ax.annotate(f'{int((g1 - g0) / STEP - 1) * 10}-min outage', xy=(g0 + (g1 - g0) / 2, sw.min() - 0.6),
            xytext=(g0 + pd.Timedelta('2.6h'), sw.min() - 0.55), fontsize=7.5, color=MUTED,
            ha='left', va='center', arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))

t_fc = g1 + pd.Timedelta('1h')
i_fc = s.index.get_loc(t_fc)
t_start = s.index[i_fc - W]
yb = ymax + 1.1
ax.annotate('', xy=(t_start, yb), xytext=(t_fc, yb),
            arrowprops=dict(arrowstyle='|-|', color=INK, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=4))
ax.plot([t_fc], [s[t_fc]], 'o', ms=4.5, color=INK, zorder=3)
ax.text(t_start, yb + 0.35,
        f'gap-ignoring input window ({W} values) for the forecast made at {t_fc:%H:%M}',
        fontsize=7.2, ha='left', va='bottom', color=INK)
ax.set_ylabel('Wind speed (m s$^{-1}$)', fontsize=8)
ax.tick_params(labelsize=7, length=2)
ax.grid(axis='y', color='#E6E6E6', lw=0.6)
ax.set_axisbelow(True)
ax.spines[['top', 'right']].set_visible(False)

for t, ok in zip(sw.index, vw):
    st.bar(t, 1, width=STEP * 0.92, color=GREEN if ok else GREY, align='center', lw=0)
first_grey = sw.index[(~vw) & (sw.index > g0)][0]
last_grey = sw.index[(~vw) & (sw.index > g0)][-1]
st.text(first_grey + (last_grey - first_grey) / 2, 0.5,
        f'{lost} forecast times ({lost * 10 // 60} h {lost * 10 % 60} min) discarded by the gap-aware protocol',
        fontsize=7, ha='center', va='center', color=INK)
st.set_ylim(0, 1)
st.set_yticks([])
st.spines[['top', 'right', 'left']].set_visible(False)
st.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
st.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
st.tick_params(labelsize=7, length=2)
st.set_xlim(T0, T1)
st.set_xlabel('22–23 September 2015 (D3, 10-minute data)', fontsize=8)
handles = [mpatches.Patch(color=GREEN, label='scored by both protocols'),
           mpatches.Patch(color=GREY, label='scored only by the gap-ignoring protocol')]
fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=7.5,
           bbox_to_anchor=(0.5, -0.02))
fig.subplots_adjust(left=0.08, right=0.99, top=0.98, bottom=0.2)
fig.savefig(OUT + '.pdf', bbox_inches='tight', facecolor='white')
fig.savefig(OUT + '.png', dpi=300, bbox_inches='tight', facecolor='white')
print(f'gap {g0} -> {g1}; lost {lost} forecast times; saved {OUT}.pdf/.png')
