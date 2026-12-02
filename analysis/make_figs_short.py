"""Figures for the short (workshop) paper. Reads paper/data/*.json only; writes paper/figs_short/*.pdf (+ .png previews).
Run:  uv run --with matplotlib --with numpy python paper/make_figs_short.py
When phase A2/A3 land, update data/q48_runs.json (+ q48_ens / q48_coin) and set N_SEEDS; every figure follows."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

H = os.path.dirname(os.path.abspath(__file__)); DD = os.path.join(H, 'data'); OUT = os.path.join(H, 'figs_short')
os.makedirs(OUT, exist_ok=True)
J = lambda f: json.load(open(os.path.join(DD, f)))
RUNS, ENS, COIN, KD, PUB = J('q48_runs.json')['runs'], J('q48_ens.json')['summary'], J('q48_coin.json'), J('q46_final.json'), J('published.json')
N_SEEDS = 24                     # seeds per arm (2026-11-28: A3 complete); per-seed values from q48_n24.json (official log_eval)
N24 = J('q48_n24.json'); COIN24 = J('q48_coin_n24.json'); ENS3 = J('q48_ens3.json')

# Reference palette (dataviz skill, light mode), validated: 4 slots PASS, contrast WARN -> lines direct-labelled + marker shapes.
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
INK, INK2, MUTE, GRID, LIGHT = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#cfcdc6'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.edgecolor': MUTE, 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK,
                     'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.5, 'axes.axisbelow': True, 'legend.frameon': False, 'legend.fontsize': 8,
                     'pdf.fonttype': 42, 'xtick.major.size': 0, 'ytick.major.size': 0})
TEXTW = 5.5                      # ICLR template \textwidth, inches
def save(fig, name):
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'{name}.{ext}'), bbox_inches='tight', pad_inches=0.02, dpi=300)
    plt.close(fig); print('wrote', name)

ARMS = ['scratch', 'also', 'occmae', 'adljepa']
LABEL = {'scratch': 'No pretraining', 'also': 'ALSO', 'occmae': 'Occupancy-MAE', 'adljepa': 'AD-L-JEPA'}
COLOR = {'scratch': BLUE, 'also': ORANGE, 'occmae': AQUA, 'adljepa': YELLOW}
MARK = {'scratch': 'o', 'also': 's', 'occmae': '^', 'adljepa': 'D'}
LS = {'scratch': '-', 'also': '--', 'occmae': '-.', 'adljepa': ':'}   # grayscale-distinguishable with marker shape

def seeds(arm):
    v = np.array(N24['values'][arm][:N_SEEDS]); assert len(v) == N_SEEDS, arm
    return v

# ---------------- Fig 1: per-seed mAP vs published numbers ----------------
def fig_seeds():
    fig, ax = plt.subplots(figsize=(TEXTW, 2.1))
    rng = np.random.default_rng(1)
    for i, a in enumerate(ARMS):
        v = seeds(a); x = i + rng.uniform(-0.13, 0.13, len(v))
        ax.scatter(x, v, s=16, color=BLUE, alpha=0.75, lw=0, zorder=3)
        m, sd = v.mean(), v.std(ddof=1)
        ax.plot([i - 0.22, i + 0.22], [m, m], color=INK, lw=1.4, zorder=4, solid_capstyle='round')
        ax.plot([i, i], [m - sd, m + sd], color=INK, lw=0.8, zorder=4)
        ax.scatter(i + 0.30, PUB['adl_table'][a], marker='D', s=22, facecolor='white', edgecolor=INK2, lw=1, zorder=5)
        ax.scatter(i + 0.42, PUB['original'][a], marker='*', s=55, color=ORANGE, lw=0, zorder=6)
    ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([LABEL[a] for a in ARMS]); ax.grid(axis='x', visible=False)
    ax.set_xlim(-0.5, len(ARMS) - 0.3); ax.set_ylabel('mAP (KITTI val, moderate, R40)')
    h = [Line2D([], [], marker='o', ls='', color=BLUE, alpha=0.75, ms=4.5, label=f'Our fine-tunes ({N_SEEDS} seeds per method)'),
         Line2D([], [], color=INK, lw=1.4, label='Mean $\\pm$ 1 sd'),
         Line2D([], [], marker='D', ls='', mfc='white', mec=INK2, ms=4.5, label='AD-L-JEPA paper (re-run, best of 3)'),
         Line2D([], [], marker='*', ls='', color=ORANGE, ms=8, label="Method's own paper")]
    ax.legend(handles=h, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0), handletextpad=0.4, columnspacing=1.2)
    save(fig, 'fig1_seeds')

# ---------------- Fig 2: contested objects + Rasch calibration ----------------
def fig_rasch():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTW, 2.0), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.35))
    C = COIN['C']; rows = ['Car', 'Pedestrian', 'Cyclist', 'all']; names = {'all': 'All'}
    for j, r in enumerate(rows[::-1]):
        left = 0
        for k, col in (('always', LIGHT), ('contested', BLUE), ('never', INK2)):
            w = 100 * C[r][k]
            a1.barh(j, w, left=left, height=0.62, color=col, edgecolor='white', lw=1.5)
            if k == 'contested': a1.text(left + w / 2, j, f'{w:.0f}%', ha='center', va='center', color='white', fontsize=7.5, fontweight='bold')
            left += w
    a1.set_yticks(range(len(rows))); a1.set_yticklabels([f"{names.get(r, r)} (n={C[r]['n']:,})" for r in rows[::-1]])
    a1.set_xlim(0, 100); a1.set_xlabel('Share of ground-truth objects (%)'); a1.grid(axis='y', visible=False)
    a1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (LIGHT, BLUE, INK2)],
              labels=['Found by >95% of detectors', 'Contested (5–95%)', 'Found by <5%'], ncol=3, loc='lower center',
              bbox_to_anchor=(0.45, 1.0), handlelength=1, columnspacing=0.8, fontsize=6.5)
    a1.set_title('(a) Contested objects by class', loc='left', y=1.17)
    # calibration: pool the 20 held-out splits per bin (n-weighted)
    for key, col, mk, lab in (('rasch_contested', BLUE, 'o', 'Rasch model'),):
        B = [np.array(s) for s in COIN['T1_bins'][key]]
        allb = np.concatenate(B); edges = np.linspace(0, 1, 11); idx = np.clip(np.digitize(allb[:, 0], edges) - 1, 0, 9)
        px = [np.average(allb[idx == q, 0], weights=allb[idx == q, 2]) for q in range(10) if (idx == q).any()]
        py = [np.average(allb[idx == q, 1], weights=allb[idx == q, 2]) for q in range(10) if (idx == q).any()]
        a2.plot(px, py, marker=mk, ms=4, lw=1.2, color=col, label=lab, zorder=3)
    a2.plot([0, 1], [0, 1], color=MUTE, lw=0.8, ls='--', zorder=2)
    a2.set_xlim(0, 1); a2.set_ylim(0, 1); a2.set_aspect('equal')
    a2.set_xlabel('Predicted detection probability'); a2.set_ylabel('Observed detection rate')
    m = COIN['T1']['rasch_contested']['mean']
    c = COIN['T1']['coin_contested']['mean']
    a2.text(0.04, 0.84, f'Error: max {100*m[0]:.1f} pp, mean {100*m[1]:.1f} pp\nObject rate alone:\nmax {100*c[0]:.1f} pp, mean {100*c[1]:.1f} pp',
            ha='left', va='top', fontsize=6, color=INK2, linespacing=1.3)
    a2.legend(loc='upper left', handlelength=1.5)
    a2.set_title('(b) Held-out calibration, contested', loc='left', y=1.17)
    save(fig, 'fig2_contested_rasch')

# ---------------- Fig 2 (2026-11-28): contested share only, 96 detectors (24 seeds x 4 inits); no Rasch panel ----------------
def fig_contested():
    fig, a1 = plt.subplots(figsize=(TEXTW * 0.75, 1.55))
    C = COIN24['C']; rows = ['Car', 'Pedestrian', 'Cyclist', 'all']; names = {'all': 'All'}
    for j, r in enumerate(rows[::-1]):
        left = 0
        for k, col, tc in (('always', LIGHT, INK), ('contested', BLUE, 'white'), ('never', INK2, 'white')):
            w = 100 * C[r][k]
            a1.barh(j, w, left=left, height=0.62, color=col, edgecolor='white', lw=1.5)
            if w >= 8: a1.text(left + w / 2, j, f'{w:.0f}%', ha='center', va='center', color=tc, fontsize=8, fontweight='bold' if k == 'contested' else 'normal')
            left += w
    a1.set_yticks(range(len(rows))); a1.set_yticklabels([f"{names.get(r, r)} (n={C[r]['n']:,})" for r in rows[::-1]])
    a1.set_xlim(0, 100); a1.set_xlabel('Share of ground-truth objects (%)'); a1.grid(axis='y', visible=False)
    nd = len(COIN24['detectors'])
    a1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (LIGHT, BLUE, INK2)],
              labels=[f'Found by >95% of {nd} detectors', 'Contested (5–95%)', 'Found by <5%'], ncol=3, loc='lower center',
              bbox_to_anchor=(0.42, 1.0), handlelength=1, columnspacing=0.8)
    save(fig, 'fig2_contested')

# ---------------- Fig 3: ensembling seeds (seed-averaging panel dropped 2026-11-22: shuffled-partition check was circular) ----------------
def fig_remedies():
    fig, a2 = plt.subplots(figsize=(TEXTW * 0.6, 2.0))
    # (b) ensemble K-curve per method
    Ks = [1, 2, 4, 8]
    for a in ARMS:
        m = [ENS[f'{a}|K{k}']['mean'] for k in Ks]; s = [ENS[f'{a}|K{k}']['sd'] or 0 for k in Ks]
        a2.errorbar(Ks, m, yerr=s, color=COLOR[a], marker=MARK[a], ms=4, lw=1.2, ls=LS[a], capsize=0, elinewidth=0.8, label=LABEL[a], zorder=3)
        e3 = [ENS3['blocks'][f'{a}|s{lo}-{lo + 7}']['ens_mAP'] for lo in (9, 17)]                       # two more independent 8-seed ensembles
        a2.scatter([8 * 1.18] * 2, e3, marker=MARK[a], s=16, facecolor='white', edgecolor=COLOR[a], lw=1, zorder=4)
    ends = sorted(((ENS[f'{a}|K8']['mean'], a) for a in ARMS)); ys = [e[0] for e in ends]
    for i in range(1, len(ys)): ys[i] = max(ys[i], ys[i - 1] + 0.42)       # de-collide direct labels
    for (y0, a), y in zip(ends, ys): a2.text(12.5, y, LABEL[a], va='center', fontsize=8, color=INK2)
    a2.set_xscale('log', base=2); a2.set_xticks(Ks); a2.set_xticklabels([str(k) for k in Ks]); a2.minorticks_off()
    a2.set_xlim(0.85, 60); a2.set_xlabel('Ensemble size $K$ (seeds of one method)'); a2.set_ylabel('mAP')
    a2.spines['bottom'].set_bounds(1, 8)
    lo, hi = a2.get_ylim(); a2.set_ylim(lo, max(hi, ys[-1] + 0.3))
    save(fig, 'fig3_remedies')

# ---------------- Fig 4: distillation ----------------
def fig_distill():
    fig, ax = plt.subplots(figsize=(2.6, 2.0))
    arms = [('released', 'Plain\nfine-tune'), ('kd0', 'KD-off\ncontrol'), ('kdorig', 'Distilled from\n8-seed ensemble')]
    rng = np.random.default_rng(2)
    for i, (k, lab) in enumerate(arms):
        v = np.array(KD['arms'][k]['values']); x = i + rng.uniform(-0.12, 0.12, len(v))
        ax.scatter(x, v, s=14, color=BLUE if k != 'kdorig' else ORANGE, alpha=0.8, lw=0, zorder=3)
        m, sd = v.mean(), v.std(ddof=1)
        ax.plot([i - 0.22, i + 0.22], [m, m], color=INK, lw=1.4, zorder=4); ax.plot([i, i], [m - sd, m + sd], color=INK, lw=0.8, zorder=4)
        ax.text(i + 0.25, m, f'{m:.2f}', ha='left', va='center', fontsize=8, color=INK2)
    t = KD['tests']['kdorig_vs_released']
    ax.text(1.0, 69.25, f"+{t['delta']:.2f} mAP vs plain, p = {t['perm_p_two_sided']:.4f}", ha='center', fontsize=8, color=INK2)
    ax.set_xticks(range(3)); ax.set_xticklabels([a[1] for a in arms], fontsize=8); ax.grid(axis='x', visible=False)
    ax.set_ylim(64.9, 69.6); ax.set_xlim(-0.5, 2.75); ax.set_ylabel('mAP (8 seeds each)')
    save(fig, 'fig4_distill')

if __name__ == '__main__':
    fig_seeds(); fig_contested(); fig_remedies(); fig_distill()   # fig_rasch retired 2026-11-28 (Rasch dropped)
