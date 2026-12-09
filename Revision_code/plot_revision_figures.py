"""
Paper Revision Figures — Tertiapin-Q & ETX Analysis
=====================================================
Generates publication-quality figures from the revision experiment data.

Figure R1: Plateau Delta Area — ETX vs Tertiapin-Q (Fig 8-style)
Figure R2: Unitary GABAB Area Deltas — ETX & Tertiapin-Q by pathway (Fig 4E-style)
Figure R3: Unitary E:I Breakdown — Control / Gabazine / Gabazine+Tertiapin (Fig 4-style)

Usage: python plot_revision_figures.py
"""

import os
import sys
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ---------------------------------------------------------------------------
# Add project root to path and import utilities
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plotting_utils import (
    setup_publication_style, rename_genotype, add_subplot_label,
    plot_bar_scatter, apply_clean_yticks, draw_significance, COLORS
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
REVISION_ROOT = 'paper_data/Paper_Revision_data'
OUTPUT_DIR = 'paper_figures/revision_figures'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Drug colors
DRUG_COLORS = {
    'ETX': '#00BCD4',           # Cyan/teal
    'Tertiapin-Q': '#FF9800',   # Orange
    'DMSO': '#9E9E9E',          # Gray
}

CONDITION_COLORS = {
    'Control':    '#333333',     # Dark gray
    'Gabazine':   '#2196F3',     # Blue
    'Gab + Tert': '#FF9800',    # Orange
    'Gab + ETX':  '#00BCD4',    # Cyan
}


def save_fig(fig, name):
    """Save figure in png, pdf, svg."""
    for ext in ['.png', '.pdf', '.svg']:
        path = os.path.join(OUTPUT_DIR, name + ext)
        fig.savefig(path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved {name} to {OUTPUT_DIR}/")
    plt.close(fig)


# ===========================================================================
# FIGURE R1: Plateau Delta Area — ETX & Tertiapin-Q (Figure 8 style)
# ===========================================================================
def plot_figure_R1_plateau_deltas():
    """
    Side-by-side bar+scatter plots of Δ Plateau Area for ETX and Tertiapin-Q.
    Like Figure 8 Row 3/4 delta panels, but arranged as a single row.
    Also includes paired before/after bar plots for each drug.
    """
    print("\n" + "=" * 70)
    print("FIGURE R1: Plateau Delta Area — ETX & Tertiapin-Q")
    print("=" * 70)

    delta_path = os.path.join(REVISION_ROOT, 'Plateau_data', 'Plateau_Delta_GIRK.csv')
    plat_path = os.path.join(REVISION_ROOT, 'Plateau_data', 'Plateau_data.csv')

    if not os.path.exists(delta_path):
        print(f"  ❌ {delta_path} not found"); return
    if not os.path.exists(plat_path):
        print(f"  ❌ {plat_path} not found"); return

    df_delta = pd.read_csv(delta_path)
    df_delta = rename_genotype(df_delta)
    df_plat = pd.read_csv(plat_path)
    df_plat = rename_genotype(df_plat)

    setup_publication_style()
    fig = plt.figure(figsize=(10, 4.5))
    gs = fig.add_gridspec(1, 4, wspace=0.55, left=0.08, right=0.96, top=0.88, bottom=0.12)

    # --- Panel A: ETX Before vs After (Paired) ---
    ax_a = fig.add_subplot(gs[0])
    add_subplot_label(ax_a, 'A')
    etx_data = df_plat[df_plat['Condition'].isin(['Before_ETX', 'After_ETX'])].copy()
    etx_data['Condition'] = etx_data['Condition'].replace({
        'Before_ETX': 'Gabazine',
        'After_ETX': 'Gab + ETX'
    })

    if not etx_data.empty:
        # Plot paired lines
        for cell_id in etx_data['Cell_ID'].unique():
            cell = etx_data[etx_data['Cell_ID'] == cell_id]
            pre_val = cell[cell['Condition'] == 'Gabazine']['Plateau_Area'].values
            post_val = cell[cell['Condition'] == 'Gab + ETX']['Plateau_Area'].values
            if len(pre_val) > 0 and len(post_val) > 0:
                ax_a.plot([0, 1], [pre_val[0], post_val[0]], '-', color='gray', alpha=0.4, lw=0.8)

        for i, (cond, color) in enumerate([('Gabazine', CONDITION_COLORS['Gabazine']),
                                            ('Gab + ETX', CONDITION_COLORS['Gab + ETX'])]):
            vals = etx_data[etx_data['Condition'] == cond]['Plateau_Area'].dropna()
            mean, sem = vals.mean(), vals.sem()
            ax_a.bar(i, mean, width=0.6, color=color, alpha=0.5, edgecolor='none')
            ax_a.errorbar(i, mean, yerr=sem, fmt='o', color=color, capsize=3, markersize=3)
            ax_a.scatter(np.full(len(vals), i), vals, color=color, s=12, zorder=3, alpha=0.7)

        ax_a.set_xticks([0, 1])
        n_etx = etx_data[etx_data['Condition'] == 'Gabazine']['Cell_ID'].nunique()
        ax_a.set_xticklabels([f'Gabazine\n(n={n_etx})', f'Gab+ETX\n(n={n_etx})'], fontsize=7)
    ax_a.set_ylabel('Plateau Area (mV·s)', fontsize=8)
    ax_a.set_title('ETX: Before vs After', fontsize=9, fontweight='bold')
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)
    ax_a.set_ylim(bottom=0)
    apply_clean_yticks(ax_a)

    # --- Panel B: ETX Delta ---
    ax_b = fig.add_subplot(gs[1])
    add_subplot_label(ax_b, 'B')
    etx_delta = df_delta[df_delta['Drug'] == 'ETX'].copy()
    etx_both = etx_delta[etx_delta['Pathway'] == 'Both'].copy()

    if not etx_both.empty:
        vals = etx_both['Delta_Area'].dropna()
        mean, sem = vals.mean(), vals.sem()
        ax_b.bar(0, mean, width=0.5, color=DRUG_COLORS['ETX'], alpha=0.5, edgecolor='none')
        ax_b.errorbar(0, mean, yerr=sem, fmt='o', color=DRUG_COLORS['ETX'], capsize=3, markersize=3)
        ax_b.scatter(np.full(len(vals), 0), vals, color=DRUG_COLORS['ETX'], s=12, zorder=3, alpha=0.7)
        ax_b.axhline(0, color='black', lw=0.5, ls='--', alpha=0.3)
        ax_b.set_xticks([0])
        ax_b.set_xticklabels([f'I80T/+\n(n={len(vals)})'], fontsize=7)

    ax_b.set_ylabel('Δ Plateau Area (mV·s)', fontsize=8)
    ax_b.set_title('ETX Δ', fontsize=9, fontweight='bold')
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    apply_clean_yticks(ax_b)

    # --- Panel C: Tertiapin-Q Before vs After (Paired) ---
    ax_c = fig.add_subplot(gs[2])
    add_subplot_label(ax_c, 'C')
    tert_data = df_plat[df_plat['Condition'].isin(['Before_Tertiapin', 'After_Tertiapin'])].copy()
    tert_data['Condition'] = tert_data['Condition'].replace({
        'Before_Tertiapin': 'Gabazine',
        'After_Tertiapin': 'Gab + Tert'
    })

    if not tert_data.empty:
        # Plot paired lines
        for cell_id in tert_data['Cell_ID'].unique():
            cell = tert_data[tert_data['Cell_ID'] == cell_id]
            pre_val = cell[cell['Condition'] == 'Gabazine']['Plateau_Area'].values
            post_val = cell[cell['Condition'] == 'Gab + Tert']['Plateau_Area'].values
            if len(pre_val) > 0 and len(post_val) > 0:
                ax_c.plot([0, 1], [pre_val[0], post_val[0]], '-', color='gray', alpha=0.4, lw=0.8)

        for i, (cond, color) in enumerate([('Gabazine', CONDITION_COLORS['Gabazine']),
                                            ('Gab + Tert', CONDITION_COLORS['Gab + Tert'])]):
            vals = tert_data[tert_data['Condition'] == cond]['Plateau_Area'].dropna()
            mean, sem = vals.mean(), vals.sem()
            ax_c.bar(i, mean, width=0.6, color=color, alpha=0.5, edgecolor='none')
            ax_c.errorbar(i, mean, yerr=sem, fmt='o', color=color, capsize=3, markersize=3)
            ax_c.scatter(np.full(len(vals), i), vals, color=color, s=12, zorder=3, alpha=0.7)

        ax_c.set_xticks([0, 1])
        n_tert = tert_data[tert_data['Condition'] == 'Gabazine']['Cell_ID'].nunique()
        ax_c.set_xticklabels([f'Gabazine\n(n={n_tert})', f'Gab+Tert\n(n={n_tert})'], fontsize=7)
    ax_c.set_ylabel('Plateau Area (mV·s)', fontsize=8)
    ax_c.set_title('Tertiapin-Q: Before vs After', fontsize=9, fontweight='bold')
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)
    ax_c.set_ylim(bottom=0)
    apply_clean_yticks(ax_c)

    # --- Panel D: Tertiapin-Q Delta ---
    ax_d = fig.add_subplot(gs[3])
    add_subplot_label(ax_d, 'D')
    tert_delta = df_delta[df_delta['Drug'] == 'Tertiapin-Q'].copy()
    tert_both = tert_delta[tert_delta['Pathway'] == 'Both'].copy()

    if not tert_both.empty:
        vals = tert_both['Delta_Area'].dropna()
        mean, sem = vals.mean(), vals.sem()
        ax_d.bar(0, mean, width=0.5, color=DRUG_COLORS['Tertiapin-Q'], alpha=0.5, edgecolor='none')
        ax_d.errorbar(0, mean, yerr=sem, fmt='o', color=DRUG_COLORS['Tertiapin-Q'], capsize=3, markersize=3)
        ax_d.scatter(np.full(len(vals), 0), vals, color=DRUG_COLORS['Tertiapin-Q'], s=12, zorder=3, alpha=0.7)
        ax_d.axhline(0, color='black', lw=0.5, ls='--', alpha=0.3)
        ax_d.set_xticks([0])
        ax_d.set_xticklabels([f'I80T/+\n(n={len(vals)})'], fontsize=7)

    ax_d.set_ylabel('Δ Plateau Area (mV·s)', fontsize=8)
    ax_d.set_title('Tertiapin-Q Δ', fontsize=9, fontweight='bold')
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    apply_clean_yticks(ax_d)

    fig.suptitle('Revision Figure R1: GIRK Plateau Pharmacology (I80T/+ only)',
                 fontsize=11, fontweight='bold', y=0.98)
    save_fig(fig, 'Figure_R1_Plateau_Deltas_ETX_Tertiapin')


# ===========================================================================
# FIGURE R2: Unitary GABAB Area Deltas — ETX & Tertiapin-Q (Fig 4E style)
# ===========================================================================
def plot_figure_R2_unitary_gabab_deltas():
    """
    Bar+scatter of ΔGABAB Area (|Post| - |Pre|) for ETX and Tertiapin-Q
    by Perforant and Schaffer pathways. Like Figure 4 Panel E / Figure 8 Row 2.
    """
    print("\n" + "=" * 70)
    print("FIGURE R2: Unitary GABAB Area — ETX & Tertiapin-Q Deltas")
    print("=" * 70)

    delta_path = os.path.join(REVISION_ROOT, 'gabab_analysis', 'GIRK_Unitary_GABAB_Deltas.csv')
    if not os.path.exists(delta_path):
        print(f"  ❌ {delta_path} not found"); return

    df = pd.read_csv(delta_path)
    df = rename_genotype(df)

    # Compute inhibition delta: |Post| - |Pre| → negative means drug reduced GABAB
    df['Inhibition_Delta'] = df['Post_GABAB_Area'].abs() - df['Pre_GABAB_Area'].abs()

    setup_publication_style()
    fig = plt.figure(figsize=(10, 4))
    gs = fig.add_gridspec(1, 4, wspace=0.5, left=0.08, right=0.96, top=0.85, bottom=0.15)

    panels = [
        ('ETX', 'Perforant', 'A', 'ECIII (Perforant)'),
        ('ETX', 'Schaffer', 'B', 'CA3 (Schaffer)'),
        ('Tertiapin-Q', 'Perforant', 'C', 'ECIII (Perforant)'),
        ('Tertiapin-Q', 'Schaffer', 'D', 'CA3 (Schaffer)'),
    ]

    axes = []
    for idx, (drug, pathway, label, title) in enumerate(panels):
        ax = fig.add_subplot(gs[idx])
        add_subplot_label(ax, label)
        axes.append(ax)

        sub = df[(df['Drug'] == drug) & (df['Pathway'] == pathway)].copy()

        if sub.empty:
            ax.text(0.5, 0.5, f'No data', ha='center', va='center',
                    transform=ax.transAxes, fontsize=8, color='gray')
            ax.set_title(f'{drug}\n{title}', fontsize=8, fontweight='bold')
            continue

        # Since we only have I80T/+ in revisions, plot single group
        color = DRUG_COLORS.get(drug, 'gray')
        vals = sub['Inhibition_Delta'].dropna()
        mean, sem = vals.mean(), vals.sem() if len(vals) > 1 else 0

        ax.bar(0, mean, width=0.5, color=color, alpha=0.5, edgecolor='none')
        ax.errorbar(0, mean, yerr=sem, fmt='o', color=color, capsize=3, markersize=3)
        ax.scatter(np.full(len(vals), 0), vals, color=color, s=12, zorder=3, alpha=0.7)
        ax.axhline(0, color='black', lw=0.5, ls='--', alpha=0.3)

        ax.set_xticks([0])
        ax.set_xticklabels([f'I80T/+\n(n={len(vals)})'], fontsize=7)
        ax.set_title(f'{drug}\n{title}', fontsize=8, fontweight='bold')

        if idx == 0 or idx == 2:
            ax.set_ylabel('Δ |GABAB Area| (mV·s)', fontsize=8)
        else:
            ax.set_ylabel('')

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        apply_clean_yticks(ax)

    fig.suptitle('Revision Figure R2: Unitary GABAB Area Deltas (I80T/+ only)',
                 fontsize=11, fontweight='bold', y=0.98)
    save_fig(fig, 'Figure_R2_Unitary_GABAB_Deltas')


# ===========================================================================
# FIGURE R3: Unitary E:I Breakdown with Tertiapin
#   Control / Gabazine / Gabazine+Tertiapin amplitudes (Fig 4 style)
# ===========================================================================
def plot_figure_R3_unitary_tertiapin_breakdown():
    """
    Bar+scatter plots of amplitude metrics across 3 conditions:
    Control, Gabazine, Gabazine+Tertiapin-Q.
    Rows: EPSP Amplitude | GABAA Inhibition | GABAB Area
    Columns: Perforant | Schaffer
    """
    print("\n" + "=" * 70)
    print("FIGURE R3: Unitary E:I Breakdown — Control / Gabazine / Gab+Tertiapin")
    print("=" * 70)

    amp_path = os.path.join(REVISION_ROOT, 'E_I_data', 'E_I_amplitudes.csv')
    traces_path = os.path.join(REVISION_ROOT, 'E_I_data', 'E_I_traces_for_plotting.pkl')

    if not os.path.exists(amp_path):
        print(f"  ❌ {amp_path} not found"); return

    df_amp = pd.read_csv(amp_path)
    df_amp = rename_genotype(df_amp)

    # Filter to unitary (ISI=300) and only cells with Tertiapin data
    df_uni = df_amp[df_amp['ISI'] == 300].copy()

    # Load traces for overlay plots
    has_traces = os.path.exists(traces_path)
    if has_traces:
        df_traces = pd.read_pickle(traces_path)
        df_traces = rename_genotype(df_traces)
        df_traces_uni = df_traces[df_traces['ISI'] == 300].copy()

    setup_publication_style()

    # Layout: 4 rows x 2 columns
    # Row 1: Trace overlays (Control vs Gabazine vs Gab+Tert)
    # Row 2: EPSP Amplitude (Gabazine condition = excitation without inhibition)
    # Row 3: GABAA Estimated Inhibition
    # Row 4: GABAB Area
    fig = plt.figure(figsize=(7, 9))
    gs = fig.add_gridspec(4, 2, wspace=0.45, hspace=0.55,
                          left=0.12, right=0.96, top=0.93, bottom=0.06,
                          height_ratios=[1.3, 1, 1, 1])

    pathways = [('Perforant', 'ECIII (Perforant)'), ('Schaffer', 'CA3 (Schaffer)')]

    # -----------------------------------------------------------------------
    # ROW 1: Trace overlays
    # -----------------------------------------------------------------------
    for col, (pathway_key, pathway_label) in enumerate(pathways):
        ax = fig.add_subplot(gs[0, col])
        if col == 0:
            add_subplot_label(ax, 'A')

        if has_traces:
            sub_tr = df_traces_uni[df_traces_uni['Pathway'] == pathway_key]
            trace_conditions = [
                ('Control_Trace', '#333333', 'Control'),
                ('Gabazine_Trace', '#2196F3', 'Gabazine'),
                ('Gabazine + Tertiapin_Trace', '#FF9800', 'Gab + Tert'),
            ]

            for trace_col, color, label in trace_conditions:
                if trace_col not in sub_tr.columns:
                    continue
                traces_valid = sub_tr[sub_tr[trace_col].notna()]
                if traces_valid.empty:
                    continue

                # Plot individual traces (light)
                for _, row in traces_valid.iterrows():
                    trace = np.asarray(row[trace_col], dtype=float).flatten()
                    time_ms = np.arange(len(trace)) / 20  # 20 kHz sampling
                    ax.plot(time_ms, trace, color=color, alpha=0.15, lw=0.4)

                # Plot mean trace (bold)
                all_traces = []
                for _, row in traces_valid.iterrows():
                    trace = np.asarray(row[trace_col], dtype=float).flatten()
                    all_traces.append(trace)
                # Pad to same length
                max_len = max(len(t) for t in all_traces)
                padded = [np.pad(t, (0, max_len - len(t)), constant_values=np.nan) for t in all_traces]
                mean_trace = np.nanmean(padded, axis=0)
                time_ms = np.arange(len(mean_trace)) / 20
                ax.plot(time_ms, mean_trace, color=color, lw=1.5, label=label)

            ax.legend(fontsize=6, loc='upper right', frameon=False)

        ax.set_title(pathway_label, fontsize=9, fontweight='bold')
        ax.set_xlabel('Time (ms)', fontsize=7)
        if col == 0:
            ax.set_ylabel('Voltage (mV)', fontsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(labelsize=7)

    # -----------------------------------------------------------------------
    # ROW 2: Gabazine Amplitude (Excitation — no inhibition)
    # -----------------------------------------------------------------------
    axs_row2 = []
    for col, (pathway_key, pathway_label) in enumerate(pathways):
        ax = fig.add_subplot(gs[1, col])
        if col == 0:
            add_subplot_label(ax, 'B')
        axs_row2.append(ax)

        sub = df_uni[df_uni['Pathway'] == pathway_key].copy()

        # Build a long-form dataframe with 3 conditions
        rows = []
        for _, r in sub.iterrows():
            cell = r['Cell_ID']
            if pd.notna(r.get('Control_Amplitude')):
                rows.append({'Cell_ID': cell, 'Condition': 'Control', 'Amplitude': r['Control_Amplitude']})
            if pd.notna(r.get('Gabazine_Amplitude')):
                rows.append({'Cell_ID': cell, 'Condition': 'Gabazine', 'Amplitude': r['Gabazine_Amplitude']})
            if pd.notna(r.get('Gabazine + Tertiapin_Amplitude')):
                rows.append({'Cell_ID': cell, 'Condition': 'Gab + Tert', 'Amplitude': r['Gabazine + Tertiapin_Amplitude']})

        if rows:
            df_long = pd.DataFrame(rows)
            conditions = ['Control', 'Gabazine', 'Gab + Tert']
            for i, cond in enumerate(conditions):
                vals = df_long[df_long['Condition'] == cond]['Amplitude'].dropna()
                if len(vals) == 0: continue
                color = CONDITION_COLORS.get(cond, 'gray')
                mean, sem = vals.mean(), vals.sem() if len(vals) > 1 else 0
                ax.bar(i, mean, width=0.6, color=color, alpha=0.5, edgecolor='none')
                ax.errorbar(i, mean, yerr=sem, fmt='o', color=color, capsize=3, markersize=3)
                ax.scatter(np.full(len(vals), i), vals, color=color, s=10, zorder=3, alpha=0.7)

            ax.set_xticks(range(len(conditions)))
            ax.set_xticklabels([f'{c}\n(n={len(df_long[df_long["Condition"]==c])})' for c in conditions], fontsize=6)

        ax.set_title(pathway_label, fontsize=8)
        if col == 0:
            ax.set_ylabel('EPSP Amplitude (mV)', fontsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_ylim(bottom=0)
        apply_clean_yticks(ax)

    # Sync y-axes for Row 2
    ymax_r2 = max(ax.get_ylim()[1] for ax in axs_row2)
    for ax in axs_row2:
        ax.set_ylim(0, ymax_r2)
        apply_clean_yticks(ax)

    # -----------------------------------------------------------------------
    # ROW 3: Estimated GABAA Inhibition (absolute value)
    # -----------------------------------------------------------------------
    axs_row3 = []
    for col, (pathway_key, pathway_label) in enumerate(pathways):
        ax = fig.add_subplot(gs[2, col])
        if col == 0:
            add_subplot_label(ax, 'C')
        axs_row3.append(ax)

        sub = df_uni[df_uni['Pathway'] == pathway_key].copy()

        vals = sub['Estimated_Inhibition_Amplitude'].abs().dropna()
        if len(vals) > 0:
            mean, sem = vals.mean(), vals.sem() if len(vals) > 1 else 0
            color = COLORS.get('I80T/+', 'red')
            ax.bar(0, mean, width=0.5, color=color, alpha=0.5, edgecolor='none')
            ax.errorbar(0, mean, yerr=sem, fmt='o', color=color, capsize=3, markersize=3)
            ax.scatter(np.full(len(vals), 0), vals, color=color, s=10, zorder=3, alpha=0.7)
            ax.set_xticks([0])
            ax.set_xticklabels([f'I80T/+\n(n={len(vals)})'], fontsize=7)

        if col == 0:
            ax.set_ylabel('Est. Inhibition\nAmplitude (mV)', fontsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_ylim(bottom=0)
        apply_clean_yticks(ax)

    # Sync y-axes for Row 3
    ymax_r3 = max(ax.get_ylim()[1] for ax in axs_row3)
    for ax in axs_row3:
        ax.set_ylim(0, ymax_r3)
        apply_clean_yticks(ax)

    # -----------------------------------------------------------------------
    # ROW 4: GABAB Area (absolute value)
    # -----------------------------------------------------------------------
    axs_row4 = []
    for col, (pathway_key, pathway_label) in enumerate(pathways):
        ax = fig.add_subplot(gs[3, col])
        if col == 0:
            add_subplot_label(ax, 'D')
        axs_row4.append(ax)

        sub = df_uni[df_uni['Pathway'] == pathway_key].copy()

        vals = sub['GABAB_Area'].abs().dropna()
        if len(vals) > 0:
            mean, sem = vals.mean(), vals.sem() if len(vals) > 1 else 0
            color = COLORS.get('I80T/+', 'red')
            ax.bar(0, mean, width=0.5, color=color, alpha=0.5, edgecolor='none')
            ax.errorbar(0, mean, yerr=sem, fmt='o', color=color, capsize=3, markersize=3)
            ax.scatter(np.full(len(vals), 0), vals, color=color, s=10, zorder=3, alpha=0.7)
            ax.set_xticks([0])
            ax.set_xticklabels([f'I80T/+\n(n={len(vals)})'], fontsize=7)

        if col == 0:
            ax.set_ylabel('GABAB Area (mV·s)', fontsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_ylim(bottom=0)
        apply_clean_yticks(ax)

    # Sync y-axes for Row 4
    ymax_r4 = max(ax.get_ylim()[1] for ax in axs_row4)
    for ax in axs_row4:
        ax.set_ylim(0, ymax_r4)
        apply_clean_yticks(ax)

    fig.suptitle('Revision Figure R3: Unitary E:I Breakdown — I80T/+ with Tertiapin-Q',
                 fontsize=10, fontweight='bold', y=0.98)
    save_fig(fig, 'Figure_R3_Unitary_EI_Tertiapin_Breakdown')


# ===========================================================================
# FIGURE R4: Combined GABAB comparison — Gabazine vs Gab+Tertiapin vs Gab+ETX
# ===========================================================================
def plot_figure_R4_gabab_condition_comparison():
    """
    Bar+scatter plots comparing GABAB Area across conditions:
    Gabazine alone, Gabazine+ETX, Gabazine+Tertiapin-Q
    By pathway (Perforant, Schaffer).
    Uses the GABAB deltas data plus the raw pre/post values.
    """
    print("\n" + "=" * 70)
    print("FIGURE R4: GABAB Area — Gabazine vs Gab+ETX vs Gab+Tertiapin")
    print("=" * 70)

    delta_path = os.path.join(REVISION_ROOT, 'gabab_analysis', 'GIRK_Unitary_GABAB_Deltas.csv')
    if not os.path.exists(delta_path):
        print(f"  ❌ {delta_path} not found"); return

    df = pd.read_csv(delta_path)
    df = rename_genotype(df)

    setup_publication_style()
    fig = plt.figure(figsize=(9, 6))
    gs = fig.add_gridspec(2, 2, wspace=0.4, hspace=0.5,
                          left=0.1, right=0.96, top=0.88, bottom=0.1)

    pathway_panels = [
        ('Perforant', 'ECIII (Perforant)'),
        ('Schaffer', 'CA3 (Schaffer)')
    ]

    labels = ['A', 'B', 'C', 'D']
    panel_idx = 0

    for row_idx, (pathway_key, pathway_label) in enumerate(pathway_panels):
        # --- Top row: Pre (Gabazine) vs Post (Drug) absolute GABAB area ---
        ax_abs = fig.add_subplot(gs[row_idx, 0])
        add_subplot_label(ax_abs, labels[panel_idx])
        panel_idx += 1

        sub_pathway = df[df['Pathway'] == pathway_key].copy()

        # Build long-form: Gabazine baseline, then each drug's post
        rows_long = []
        for _, r in sub_pathway.iterrows():
            cell = r['Cell_ID']
            drug = r['Drug']
            # Pre (Gabazine baseline) — use absolute value
            rows_long.append({
                'Cell_ID': cell, 'Drug': drug,
                'Condition': 'Gabazine',
                'GABAB_Area_abs': abs(r['Pre_GABAB_Area'])
            })
            # Post (drug condition)
            cond_label = f'Gab+ETX' if drug == 'ETX' else f'Gab+Tert'
            rows_long.append({
                'Cell_ID': cell, 'Drug': drug,
                'Condition': cond_label,
                'GABAB_Area_abs': abs(r['Post_GABAB_Area'])
            })

        if rows_long:
            df_long = pd.DataFrame(rows_long)

            conditions = ['Gabazine', 'Gab+ETX', 'Gab+Tert']
            colors_cond = [CONDITION_COLORS['Gabazine'], CONDITION_COLORS['Gab + ETX'], CONDITION_COLORS['Gab + Tert']]

            for i, (cond, color) in enumerate(zip(conditions, colors_cond)):
                vals = df_long[df_long['Condition'] == cond]['GABAB_Area_abs'].dropna()
                if len(vals) == 0: continue
                mean, sem = vals.mean(), vals.sem() if len(vals) > 1 else 0
                ax_abs.bar(i, mean, width=0.55, color=color, alpha=0.5, edgecolor='none')
                ax_abs.errorbar(i, mean, yerr=sem, fmt='o', color=color, capsize=3, markersize=3)
                ax_abs.scatter(np.full(len(vals), i), vals, color=color, s=10, zorder=3, alpha=0.7)

            ax_abs.set_xticks(range(len(conditions)))
            ax_abs.set_xticklabels([
                f'{c}\n(n={len(df_long[df_long["Condition"]==c])})'
                for c in conditions
            ], fontsize=6)

        ax_abs.set_ylabel('|GABAB Area| (mV·s)', fontsize=8)
        ax_abs.set_title(f'{pathway_label}\nAbsolute GABAB Area', fontsize=8, fontweight='bold')
        ax_abs.spines['top'].set_visible(False)
        ax_abs.spines['right'].set_visible(False)
        ax_abs.set_ylim(bottom=0)
        apply_clean_yticks(ax_abs)

        # --- Right column: Delta GABAB (drug effect) ---
        ax_delta = fig.add_subplot(gs[row_idx, 1])
        add_subplot_label(ax_delta, labels[panel_idx])
        panel_idx += 1

        drugs = ['ETX', 'Tertiapin-Q']
        drug_colors = [DRUG_COLORS['ETX'], DRUG_COLORS['Tertiapin-Q']]

        for i, (drug, color) in enumerate(zip(drugs, drug_colors)):
            sub_drug = sub_pathway[sub_pathway['Drug'] == drug]
            # Compute delta: |Post| - |Pre| (negative = drug reduced GABAB)
            deltas = sub_drug['Post_GABAB_Area'].abs() - sub_drug['Pre_GABAB_Area'].abs()
            deltas = deltas.dropna()
            if len(deltas) == 0: continue

            mean, sem = deltas.mean(), deltas.sem() if len(deltas) > 1 else 0
            ax_delta.bar(i, mean, width=0.5, color=color, alpha=0.5, edgecolor='none')
            ax_delta.errorbar(i, mean, yerr=sem, fmt='o', color=color, capsize=3, markersize=3)
            ax_delta.scatter(np.full(len(deltas), i), deltas, color=color, s=10, zorder=3, alpha=0.7)

        ax_delta.axhline(0, color='black', lw=0.5, ls='--', alpha=0.3)
        ax_delta.set_xticks(range(len(drugs)))
        drug_ns = []
        for drug in drugs:
            n = len(sub_pathway[sub_pathway['Drug'] == drug])
            drug_ns.append(n)
        ax_delta.set_xticklabels([f'{d}\n(n={n})' for d, n in zip(drugs, drug_ns)], fontsize=7)

        ax_delta.set_ylabel('Δ |GABAB Area| (mV·s)', fontsize=8)
        ax_delta.set_title(f'{pathway_label}\nΔ GABAB Area (Drug Effect)', fontsize=8, fontweight='bold')
        ax_delta.spines['top'].set_visible(False)
        ax_delta.spines['right'].set_visible(False)
        apply_clean_yticks(ax_delta)

    fig.suptitle('Revision Figure R4: GABAB Area — Drug Condition Comparison (I80T/+)',
                 fontsize=10, fontweight='bold', y=0.98)
    save_fig(fig, 'Figure_R4_GABAB_Condition_Comparison')


# ===========================================================================
# Print summary statistics
# ===========================================================================
def print_summary_stats():
    """Print basic summary stats for all revision data."""
    print("\n" + "=" * 70)
    print("REVISION DATA SUMMARY STATISTICS")
    print("=" * 70)

    # Plateau deltas
    delta_path = os.path.join(REVISION_ROOT, 'Plateau_data', 'Plateau_Delta_GIRK.csv')
    if os.path.exists(delta_path):
        df = pd.read_csv(delta_path)
        for drug in df['Drug'].unique():
            sub = df[(df['Drug'] == drug) & (df['Pathway'] == 'Both')]
            print(f"\n  Plateau Δ ({drug}): n={len(sub)}")
            print(f"    Mean ± SEM: {sub['Delta_Area'].mean():.2f} ± {sub['Delta_Area'].sem():.2f} mV·s")

    # GABAB deltas
    gabab_path = os.path.join(REVISION_ROOT, 'gabab_analysis', 'GIRK_Unitary_GABAB_Deltas.csv')
    if os.path.exists(gabab_path):
        df = pd.read_csv(gabab_path)
        for drug in df['Drug'].unique():
            for pathway in df['Pathway'].unique():
                sub = df[(df['Drug'] == drug) & (df['Pathway'] == pathway)]
                inhibition_delta = sub['Post_GABAB_Area'].abs() - sub['Pre_GABAB_Area'].abs()
                print(f"\n  GABAB Δ ({drug}, {pathway}): n={len(sub)}")
                print(f"    Mean ± SEM: {inhibition_delta.mean():.4f} ± {inhibition_delta.sem():.4f} mV·s")


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("GENERATING PAPER REVISION FIGURES")
    print("=" * 70)

    plot_figure_R1_plateau_deltas()
    plot_figure_R2_unitary_gabab_deltas()
    plot_figure_R3_unitary_tertiapin_breakdown()
    plot_figure_R4_gabab_condition_comparison()
    print_summary_stats()

    print("\n" + "=" * 70)
    print("ALL REVISION FIGURES COMPLETE")
    print("=" * 70)
