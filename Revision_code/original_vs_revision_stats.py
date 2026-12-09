"""
Original vs Revision: Plateau Area Statistical Comparison
==========================================================
Grouped bar plots: WT and I80T/+ side-by-side for each comparison.
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# ============================================================
# LOAD DATA
# ============================================================
orig_plateau = pd.read_csv('paper_data/Plateau_data/Plateau_data.csv')
rev_plateau = pd.read_csv('paper_data/Paper_Revision_data/Plateau_data/Plateau_data.csv')
orig_delta = pd.read_csv('paper_data/Plateau_data/Plateau_Delta_GIRK.csv')
rev_delta = pd.read_csv('paper_data/Paper_Revision_data/Plateau_data/Plateau_Delta_GIRK.csv')

# ============================================================
# HELPERS
# ============================================================
def get_cell_means(df, condition, genotype):
    sub = df[(df['Condition'] == condition) & (df['Genotype'] == genotype)]
    return sub.groupby('Cell_ID')['Plateau_Area'].mean()

def get_delta_means(df, drug, genotype):
    sub = df[(df['Drug'] == drug) & (df['Genotype'] == genotype)]
    return sub.groupby('Cell_ID')['Delta_Area'].mean()

# ============================================================
# EXTRACT ALL DATA
# ============================================================

# --- ETX ---
orig_wt_before   = get_cell_means(orig_plateau, 'Before_ETX', 'WT')
orig_gnb1_before = get_cell_means(orig_plateau, 'Before_ETX', 'GNB1')
rev_wt_before    = get_cell_means(rev_plateau, 'Before_ETX', 'WT')
rev_gnb1_before  = get_cell_means(rev_plateau, 'Before_ETX', 'GNB1')

orig_wt_delta   = get_delta_means(orig_delta, 'ETX', 'WT')
orig_gnb1_delta = get_delta_means(orig_delta, 'ETX', 'GNB1')
rev_wt_delta    = get_delta_means(rev_delta, 'ETX', 'WT')
rev_gnb1_delta  = get_delta_means(rev_delta, 'ETX', 'GNB1')

# --- Tertiapin ---
rev_wt_tert_before   = get_cell_means(rev_plateau, 'Before_Tertiapin', 'WT')
rev_gnb1_tert_before = get_cell_means(rev_plateau, 'Before_Tertiapin', 'GNB1')
rev_wt_tert_delta    = get_delta_means(rev_delta, 'Tertiapin-Q', 'WT')
rev_gnb1_tert_delta  = get_delta_means(rev_delta, 'Tertiapin-Q', 'GNB1')

# ============================================================
# STATS
# ============================================================
print("=" * 70)
print("ORIGINAL vs REVISION: Plateau Comparison (WT + I80T/+)")
print("=" * 70)

results = []

def run_mwu(label, g1, g2, g1_name, g2_name):
    if len(g1) < 2 or len(g2) < 2:
        print(f"  {label}: {g1_name} n={len(g1)}, {g2_name} n={len(g2)} — too few for test")
        return None, None
    u, p = stats.mannwhitneyu(g1.values, g2.values, alternative='two-sided')
    sig = '*' if p < 0.05 else 'ns'
    print(f"  {label}: {g1_name} (n={len(g1)}, {g1.mean():.2f}±{stats.sem(g1):.2f}) vs "
          f"{g2_name} (n={len(g2)}, {g2.mean():.2f}±{stats.sem(g2):.2f})  →  p={p:.4f} [{sig}]")
    results.append({'Comparison': label, 'Group1': g1_name, 'n1': len(g1), 'mean1': g1.mean(),
                    'Group2': g2_name, 'n2': len(g2), 'mean2': g2.mean(), 'U': u, 'p': p, 'sig': sig})
    return p, sig

print("\n--- ETX: Before Drug (Baseline) ---")
p_etx_bl_wt, _ = run_mwu('ETX Baseline WT', orig_wt_before, rev_gnb1_before, 'Orig WT', 'Rev GNB1')
p_etx_bl_gnb1, sig_etx_bl = run_mwu('ETX Baseline GNB1', orig_gnb1_before, rev_gnb1_before, 'Orig GNB1', 'Rev GNB1')
p_etx_bl_orig, _ = run_mwu('ETX Baseline Orig WT vs GNB1', orig_wt_before, orig_gnb1_before, 'Orig WT', 'Orig GNB1')
p_etx_bl_wtrev, sig_etx_bl_wtrev = run_mwu('ETX Baseline WT Orig vs Rev', orig_wt_before, rev_wt_before, 'Orig WT', 'Rev WT')
p_etx_bl_rev, _ = run_mwu('ETX Baseline Rev WT vs GNB1', rev_wt_before, rev_gnb1_before, 'Rev WT', 'Rev GNB1')

print("\n--- ETX: Drug Delta ---")
p_etx_d_gnb1, sig_etx_d = run_mwu('ETX Delta GNB1', orig_gnb1_delta, rev_gnb1_delta, 'Orig GNB1', 'Rev GNB1')
p_etx_d_wt, _ = run_mwu('ETX Delta WT', orig_wt_delta, rev_gnb1_delta, 'Orig WT', 'Rev GNB1')
p_etx_d_orig, _ = run_mwu('ETX Delta Orig WT vs GNB1', orig_wt_delta, orig_gnb1_delta, 'Orig WT', 'Orig GNB1')
p_etx_d_wtrev, sig_etx_d_wtrev = run_mwu('ETX Delta WT Orig vs Rev', orig_wt_delta, rev_wt_delta, 'Orig WT', 'Rev WT')
p_etx_d_rev, _ = run_mwu('ETX Delta Rev WT vs GNB1', rev_wt_delta, rev_gnb1_delta, 'Rev WT', 'Rev GNB1')

print("\n--- Tertiapin-Q (Revision): Before Drug ---")
p_tert_bl, sig_tert_bl = run_mwu('Tert Baseline WT vs GNB1', rev_wt_tert_before, rev_gnb1_tert_before, 'Rev WT', 'Rev GNB1')

print("\n--- Tertiapin-Q (Revision): Drug Delta ---")
p_tert_d, sig_tert_d = run_mwu('Tert Delta WT vs GNB1', rev_wt_tert_delta, rev_gnb1_tert_delta, 'Rev WT', 'Rev GNB1')

# ============================================================
# FIGURE: 2x2 grid
# ============================================================
wt_color = '#4A90D9'    # Blue for WT
gnb1_color = '#D94A4A'  # Red for I80T/+

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

def grouped_bar(ax, groups, ylabel, title, bracket_pairs=None):
    """
    groups: list of dicts with keys: label, data, color
    bracket_pairs: list of (idx1, idx2, p, sig) for significance brackets
    """
    x_pos = np.arange(len(groups))
    means = [np.mean(g['data']) for g in groups]
    sems = [stats.sem(g['data']) for g in groups]
    colors = [g['color'] for g in groups]
    
    bars = ax.bar(x_pos, means, yerr=sems, width=0.6, color=colors,
                  edgecolor='black', linewidth=1, capsize=5, error_kw={'linewidth': 1.5}, zorder=2)
    
    for i, g in enumerate(groups):
        ax.scatter(np.full(len(g['data']), x_pos[i]), g['data'], 
                   c='k', s=25, alpha=0.6, zorder=3, edgecolors='white', linewidth=0.5)
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels([g['label'] for g in groups], fontsize=9)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim(bottom=0)
    
    # Draw significance brackets
    if bracket_pairs:
        y_max = max(max(g['data']) for g in groups)
        for k, (i1, i2, p, sig) in enumerate(bracket_pairs):
            if p is None:
                continue
            bracket_y = y_max * (1.08 + k * 0.10)
            ax.plot([i1, i1, i2, i2], 
                    [bracket_y, bracket_y * 1.01, bracket_y * 1.01, bracket_y],
                    color='black', linewidth=1)
            ax.text((i1 + i2) / 2, bracket_y * 1.02, f'p={p:.3f} [{sig}]',
                    ha='center', va='bottom', fontsize=8)

# --- Panel A: ETX Before Drug ---
groups_a = [
    {'label': f'Orig WT\n(n={len(orig_wt_before)})', 'data': orig_wt_before.values, 'color': wt_color},
    {'label': f'Rev WT\n(n={len(rev_wt_before)})', 'data': rev_wt_before.values, 'color': wt_color},
    {'label': f'Orig I80T/+\n(n={len(orig_gnb1_before)})', 'data': orig_gnb1_before.values, 'color': gnb1_color},
    {'label': f'Rev I80T/+\n(n={len(rev_gnb1_before)})', 'data': rev_gnb1_before.values, 'color': gnb1_color},
]
brackets_a = [
    (0, 1, p_etx_bl_wtrev, sig_etx_bl_wtrev if sig_etx_bl_wtrev else 'ns'),
    (2, 3, p_etx_bl_gnb1, sig_etx_bl if sig_etx_bl else 'ns'),
]
grouped_bar(axes[0, 0], groups_a, 'Plateau Area (mV·s)', 'ETX: Before Drug (Baseline)', brackets_a)

# --- Panel B: ETX Delta ---
groups_b = [
    {'label': f'Orig WT\n(n={len(orig_wt_delta)})', 'data': orig_wt_delta.values, 'color': wt_color},
    {'label': f'Rev WT\n(n={len(rev_wt_delta)})', 'data': rev_wt_delta.values, 'color': wt_color},
    {'label': f'Orig I80T/+\n(n={len(orig_gnb1_delta)})', 'data': orig_gnb1_delta.values, 'color': gnb1_color},
    {'label': f'Rev I80T/+\n(n={len(rev_gnb1_delta)})', 'data': rev_gnb1_delta.values, 'color': gnb1_color},
]
brackets_b = [
    (0, 1, p_etx_d_wtrev, sig_etx_d_wtrev if sig_etx_d_wtrev else 'ns'),
    (2, 3, p_etx_d_gnb1, sig_etx_d if sig_etx_d else 'ns'),
]
grouped_bar(axes[0, 1], groups_b, 'Δ Plateau Area (mV·s)', 'ETX: Drug Effect (After − Before)', brackets_b)

# --- Panel C: Tertiapin Before Drug ---
groups_c = [
    {'label': f'Rev WT\n(n={len(rev_wt_tert_before)})', 'data': rev_wt_tert_before.values, 'color': wt_color},
    {'label': f'Rev I80T/+\n(n={len(rev_gnb1_tert_before)})', 'data': rev_gnb1_tert_before.values, 'color': gnb1_color},
]
brackets_c = [(0, 1, p_tert_bl, sig_tert_bl if sig_tert_bl else 'ns')] if p_tert_bl is not None else []
grouped_bar(axes[1, 0], groups_c, 'Plateau Area (mV·s)', 'Tertiapin-Q: Before Drug (Baseline)', brackets_c)

# --- Panel D: Tertiapin Delta ---
groups_d = [
    {'label': f'Rev WT\n(n={len(rev_wt_tert_delta)})', 'data': rev_wt_tert_delta.values, 'color': wt_color},
    {'label': f'Rev I80T/+\n(n={len(rev_gnb1_tert_delta)})', 'data': rev_gnb1_tert_delta.values, 'color': gnb1_color},
]
brackets_d = [(0, 1, p_tert_d, sig_tert_d if sig_tert_d else 'ns')] if p_tert_d is not None else []
grouped_bar(axes[1, 1], groups_d, 'Δ Plateau Area (mV·s)', 'Tertiapin-Q: Drug Effect (After − Before)', brackets_d)

# Add legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=wt_color, edgecolor='black', label='WT'),
                   Patch(facecolor=gnb1_color, edgecolor='black', label='I80T/+')]
fig.legend(handles=legend_elements, loc='upper right', fontsize=11, frameon=True,
           bbox_to_anchor=(0.98, 0.98))

fig.suptitle('Original vs Revision: Plateau Reproducibility', fontweight='bold', fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig('paper_figures/revision_figures/Original_vs_Revision_ETX_Stats.png', dpi=200, bbox_inches='tight')
plt.show()

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv('paper_data/Paper_Revision_data/Original_vs_Revision_ETX_Stats.csv', index=False)
print(f"\n✓ Saved stats to: paper_data/Paper_Revision_data/Original_vs_Revision_ETX_Stats.csv")
print(f"✓ Saved figure to: paper_figures/revision_figures/Original_vs_Revision_ETX_Stats.png")
