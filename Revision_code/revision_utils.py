"""
revision_utils.py — Data-export and plotting helpers for the J Neurosci revision figures
(New Figure 3: quinidine voltage ramps; New Figure 8: Tertiapin-Q; Revision Supplemental Figures).

Sections:
  1. General helpers, data exports (ML297 Rin, stimulation amplitudes), plateau-pharmacology plotting.
  2. QUINIDINE VC/CC ANALYSIS (Figure 3) — auto-extracted from Revision_Figures_Notebook_new 2.ipynb
     (Figure R7/R8 cells). Use load_quinidine_results() to load the cached results (or run the full
     QC + ramp + current-clamp pipeline once), then call _draw_iv_panel, plot_paired_voltage_panel,
     plot_pct_inhib_two_voltages, plot_bar_scatter, _draw_example_traces.
"""
from plotting_utils import *  # noqa: F401,F403  (needed by the quinidine section below)
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from plotting_utils import (setup_publication_style, add_subplot_label, draw_significance,
                            plot_traces_GIRK_v2, rename_genotype)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_THIS_DIR) if os.path.basename(_THIS_DIR) == 'Revision_code' else _THIS_DIR
BOX_DATA = '/Users/samgritz/Library/CloudStorage/Box-Box/Milstein-Shared/Sam/GNB1_Paper_Data'
ORIG_DIR = os.path.join(BOX_DATA, 'Electrophysiology_Experiments', 'All_Combined_Data')
REV_DIR = os.path.join(BOX_DATA, 'paper_revisions_experiments', 'processed_data')
PD = os.path.join(ROOT, 'paper_data')
REV_PD = os.path.join(PD, 'Paper_Revision_data')
FIG_DIR = os.path.join(ROOT, 'paper_figures', 'revision_paper_figures')
os.makedirs(FIG_DIR, exist_ok=True)

GENOS = ['WT', 'I80T/+']
GENO_COLORS = {'WT': 'black', 'I80T/+': 'red'}           # main-paper colors (plotting_utils.COLORS)
DRUG_COLORS = {'ML297': 'gold', 'ETX': 'cyan', 'Tertiapin-Q': '#FF9800', 'Quinidine': '#7B1FA2'}


# ----------------------------------------------------------------------------------------------
# General helpers
# ----------------------------------------------------------------------------------------------
FONT_PT = 8   # single font size for every text element (paper standard); panel letters keep add_subplot_label size


def unify_fonts(fig, size=FONT_PT):
    """Set every text element (titles, axis labels, tick labels, legends, annotations, n-labels, stars) to `size` pt.
    Panel letters (single bold capital letter from add_subplot_label) are left unchanged."""
    import matplotlib.text as mtext
    for t in fig.findobj(mtext.Text):
        s_ = t.get_text().strip()
        if len(s_) == 1 and s_.isupper() and t.get_fontweight() in ('bold', 700):
            continue
        t.set_fontsize(size)


def save_fig(fig, name, out_dir=FIG_DIR, font_pt=FONT_PT, bbox_inches='tight', pad_inches=0.05):
    unify_fonts(fig, size=font_pt)
    with plt.rc_context({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42}):
        for ext in ('.png', '.pdf', '.svg'):
            kw = {'dpi': 300}
            if bbox_inches is not None:
                kw['bbox_inches'] = bbox_inches
                kw['pad_inches'] = pad_inches
            fig.savefig(os.path.join(out_dir, name + ext), **kw)
    print(f'Saved {name} (.png/.pdf/.svg) -> {out_dir}')


def ensure_local(path, timeout_s=180):
    """Return path, first downloading it if iCloud 'Optimize Storage' has evicted it to a .icloud stub."""
    import subprocess, time
    if os.path.exists(path):
        return path
    stub = os.path.join(os.path.dirname(path), '.' + os.path.basename(path) + '.icloud')
    if os.path.exists(stub):
        subprocess.run(['brctl', 'download', stub], check=False)
        t0 = time.time()
        while not os.path.exists(path) and time.time() - t0 < timeout_s:
            time.sleep(2)
    return path


def load_master_df():
    p = os.path.join(BOX_DATA, 'master_df.csv')
    p = p if os.path.exists(p) else os.path.join(ROOT, 'master_df.csv')
    m = pd.read_csv(p, low_memory=False)
    m['Cell_ID'] = m['Cell_ID'].astype(str).str.strip()
    m['Genotype'] = m['Genotype'].astype(str).str.strip().replace({'GNB1': 'I80T/+'})
    m['Sex'] = m['Sex'].astype(str).str.strip()
    return m


def n_cells_mice(cell_ids):
    ids = pd.Series(list(cell_ids)).astype(str)
    return len(ids), ids.str.split('_').str[0].nunique()


def mwu(a, b):
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    return float(stats.mannwhitneyu(a, b, alternative='two-sided', method='exact').pvalue)


def wilcoxon_p(x, y=None):
    x = pd.Series(x).dropna() if y is None else pd.Series(np.asarray(x) - np.asarray(y)).dropna()
    return float(stats.wilcoxon(x).pvalue) if len(x) >= 2 else np.nan


def sig_str(p):
    return '' if pd.isna(p) else ('***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns')


def bar_points(ax, groups, labels, colors=None, ylabel='', title='', width=0.6):
    """Paper style (plotting_utils.plot_bar_scatter): mean ± SEM bar (alpha 0.5), cells at bar centre (no jitter)."""
    colors = colors or [COLORS.get(l, 'gray') for l in labels]
    for i, (vals, c) in enumerate(zip(groups, colors)):
        v = pd.Series(vals).dropna().to_numpy()
        if len(v) == 0:
            continue
        ax.bar(i, v.mean(), width=width, color=c, alpha=0.5, edgecolor='none')
        ax.errorbar(i, v.mean(), yerr=(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0,
                    fmt='o', color=c, capsize=1, elinewidth=1, markersize=2)
        ax.scatter(np.full(len(v), i), v, color=c, s=2, zorder=3)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f'{l}\n(n={pd.Series(g).dropna().size})' for l, g in zip(labels, groups)])
    style_bar_axis(ax, ylabel, title)


def bracket(ax, x1, x2, p, frac=0.92):
    if pd.isna(p) or p >= 0.05:
        return
    lo, hi = ax.get_ylim()
    draw_significance(ax, x1, x2, p, lo + frac * (hi - lo), bracket=True)


def paired_pre_post(ax, df, pre_col, post_col, cond_labels, ylabel='', title='', geno_col='Genotype', colors=None,
                    interaction_p=None, posthoc_pvals=None):
    """Paper-style paired before/after per genotype: mean ± SEM bars (alpha 0.3 / 0.6), cells joined by thin grey
    lines. When `interaction_p` is provided (LME mode), within-genotype brackets are ONLY drawn if
    `interaction_p < 0.05` AND `posthoc_pvals[g] < 0.05` (no stars when G:Condition is n.s.).
    Returns {genotype: p} (LME post-hoc p when interaction_p is provided, else Wilcoxon)."""
    colors = colors or COLORS
    xpos, ticks, pvals = 0.0, [], {}
    lme_mode = interaction_p is not None
    for g in GENOS:
        sub = df[df[geno_col] == g][[pre_col, post_col]].dropna()
        if sub.empty:
            continue
        c = colors.get(g, 'gray')
        x0, x1 = xpos, xpos + 0.8
        for x, col, a in [(x0, pre_col, 0.3), (x1, post_col, 0.6)]:
            v = sub[col].to_numpy()
            ax.bar(x, v.mean(), width=0.7, color=c, alpha=a, edgecolor='none')
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt='o', color=c, capsize=1,
                        elinewidth=1, markersize=2, zorder=4)
        for _, r in sub.iterrows():
            ax.plot([x0, x1], [r[pre_col], r[post_col]], color='grey', lw=0.4, alpha=0.6, zorder=2)
        ax.scatter([x0] * len(sub), sub[pre_col], s=2, color=c, zorder=3)
        ax.scatter([x1] * len(sub), sub[post_col], s=2, color=c, zorder=3)
        if lme_mode:
            p_draw = (posthoc_pvals or {}).get(g, np.nan) if (pd.notna(interaction_p) and interaction_p < 0.05) else np.nan
        else:
            p_draw = wilcoxon_p(sub[post_col], sub[pre_col])
        pvals[g] = (x0, x1, p_draw, len(sub))
        ticks += [(x0, cond_labels[0]), (x1, cond_labels[1])]
        xpos += 2.0
    ax.set_xticks([t[0] for t in ticks])
    ax.set_xticklabels([t[1] for t in ticks], fontsize=FONT_PT)
    for g, (x0, x1, p, n) in pvals.items():
        ax.text((x0 + x1) / 2, -0.16, f'{g}\n(n={n})', transform=ax.get_xaxis_transform(), ha='center', va='top',
                color=colors.get(g, 'gray'), fontsize=FONT_PT)
    style_bar_axis(ax, ylabel, title)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.15 * (hi - lo))
    for g, (x0, x1, p, n) in pvals.items():
        bracket(ax, x0, x1, p, frac=0.88)
    return {g: v[2] for g, v in pvals.items()}


def delta_bars(ax, df, col, ylabel='', title='', lme_p=None):
    """Paper style WT vs I80T/+ bar (plotting_utils.plot_bar_scatter).
    When `lme_p` is provided (LME `(1 | Animal)`), draws bracket ONLY if `lme_p < 0.05`.
    Otherwise falls back to Mann-Whitney U. Returns p used."""
    d = df[df['Genotype'].isin(GENOS)].dropna(subset=[col])
    from plotting_utils import plot_bar_scatter as _pu_bar_scatter  # quinidine section defines its own plot_bar_scatter
    _pu_bar_scatter(ax, d, 'Genotype', col, 'Genotype', order=GENOS, unique_col='Cell_ID' if 'Cell_ID' in d else None)
    ax.axhline(0, color='grey', lw=0.5, ls='--')
    style_bar_axis(ax, ylabel, title)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.12 * (hi - lo))
    p = float(lme_p) if lme_p is not None else mwu(d[d['Genotype'] == 'WT'][col], d[d['Genotype'] == 'I80T/+'][col])
    bracket(ax, 0, 1, p, frac=0.88)
    return p


def lookup_revision_lme(section, metric_contains, pathway=None):
    """Lookup R LME ANOVA + interaction-gated emmeans post-hoc from Stats_Results_Revision_LME_*.csv.
    Returns dict: {int_p, cond_p, geno_p, posthoc: {'WT': p, 'I80T/+': p}, anova_df, posthoc_df}."""
    anv = pd.read_csv(os.path.join(REV_PD, 'Stats_Results_Revision_LME_ANOVA.csv'))
    ph_path = os.path.join(REV_PD, 'Stats_Results_Revision_LME_PostHoc.csv')
    ph = pd.read_csv(ph_path) if os.path.exists(ph_path) else pd.DataFrame()
    sub = anv[(anv['Section'] == section) & (anv['Metric'].astype(str).str.contains(metric_contains, regex=False, na=False))]
    if pathway is not None:
        sub = sub[sub['Pathway'].astype(str) == str(pathway)]
    def _get(eff):
        r = sub[sub['Effect'] == eff]
        return float(r['P_Value'].iloc[0]) if len(r) else np.nan
    int_p = _get('Genotype:Condition')
    ph_map = {}
    ph_sub = pd.DataFrame()
    if len(ph) and pd.notna(int_p) and int_p < 0.05:
        ph_sub = ph[(ph['Section'] == section) &
                    (ph['Metric'].astype(str).str.contains(metric_contains, regex=False, na=False)) &
                    (ph['Direction'] == 'Condition within Genotype')]
        if pathway is not None:
            ph_sub = ph_sub[ph_sub['Pathway'].astype(str) == str(pathway)]
        for _, r in ph_sub.iterrows():
            g = 'I80T/+' if str(r['Stratum']) in ('GNB1', 'I80T/+') else str(r['Stratum'])
            ph_map[g] = float(r['p_adjusted'])
    return {'int_p': int_p, 'cond_p': _get('Condition'), 'geno_p': _get('Genotype'),
            'posthoc': ph_map, 'anova_df': sub, 'posthoc_df': ph_sub}


def lookup_fig8_lme(drug, pathway='Both', analysis_contains='Plateau'):
    """Lookup R LME ANOVA + interaction-gated emmeans post-hoc from LME_Detailed_Figure_8_*.csv."""
    anv = pd.read_csv(os.path.join(PD, 'Plateau_data', 'LME_Detailed_Figure_8_ANOVA.csv'))
    ph_path = os.path.join(PD, 'Plateau_data', 'LME_Detailed_Figure_8_PostHoc.csv')
    ph = pd.read_csv(ph_path) if os.path.exists(ph_path) else pd.DataFrame()
    sub = anv[(anv['Drug'] == drug) & (anv['Pathway'] == pathway) &
              (anv['Analysis'].astype(str).str.contains(analysis_contains, regex=False, na=False))]
    def _get(eff, an_sub=None):
        s = sub if an_sub is None else sub[sub['Analysis'].astype(str).str.contains(an_sub, regex=False, na=False)]
        r = s[s['Effect'] == eff]
        return float(r['P_Value'].iloc[0]) if len(r) else np.nan
    int_p = _get('Genotype:Condition', 'Pre vs Post')
    delta_p = _get('Genotype', 'Delta')
    ph_map = {}
    if len(ph) and pd.notna(int_p) and int_p < 0.05:
        ph_sub = ph[(ph['Drug'] == drug) & (ph['Pathway'] == pathway) &
                    (ph['Analysis'].astype(str).str.contains(analysis_contains, regex=False, na=False)) &
                    (ph['Direction'] == 'Condition within Genotype')]
        for _, r in ph_sub.iterrows():
            g = 'I80T/+' if str(r['Stratum']) in ('GNB1', 'I80T/+') else str(r['Stratum'])
            ph_map[g] = float(r['p_adjusted'])
    return {'int_p': int_p, 'cond_p': _get('Condition', 'Pre vs Post'),
            'delta_p': delta_p, 'posthoc': ph_map, 'anova_df': sub}


def panel_label(ax, letter, x=-0.45, y=1.12):
    """add_subplot_label offset for square bar axes so the letter clears the y tick labels."""
    add_subplot_label(ax, letter, x=x, y=y)


def style_bar_axis(ax, ylabel='', title=''):
    """Exact generate_figures.py conventions: 7-pt ylabel, 8-pt (non-bold) title, square box, no top/right spines."""
    ax.set_ylabel(ylabel, fontsize=FONT_PT)
    ax.set_title(title, fontsize=FONT_PT)
    ax.set_box_aspect(1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


# ----------------------------------------------------------------------------------------------
# Data exports (run once; figures read the CSVs)
# ----------------------------------------------------------------------------------------------
def _pkl_map(dirs=(ORIG_DIR, REV_DIR)):
    from analysis_utils import convert_filename_to_standard_id
    out = {}
    for d in dirs:
        if not os.path.exists(d):
            continue
        for fn in os.listdir(d):
            if fn.endswith('.pkl'):
                sid = convert_filename_to_standard_id(fn)
                if sid and sid not in out:
                    out[sid] = os.path.join(d, fn)
    return out


def compute_ml297_rin(out_csv=os.path.join(REV_PD, 'Physiology_Analysis', 'ML297_Rin_Vm.csv')):
    """Somatic Vm, Rin (-50 pA / commanded test pulse, 50-150 ms) and I_hold in Gabazine vs Gabazine + ML297,
    from every current-clamp sweep of every ML297 cell (plateau and/or unitary ML297 datasets)."""
    from analysis_utils import calculate_input_resistance_from_test_pulse
    mdf = load_master_df().drop_duplicates('Cell_ID').set_index('Cell_ID')
    pdg = pd.read_csv(os.path.join(PD, 'Plateau_data', 'Plateau_Delta_GIRK.csv'))
    ud = pd.read_csv(os.path.join(PD, 'gabab_analysis', 'GIRK_Unitary_GABAB_Deltas.csv'))
    cells = sorted(set(pdg[pdg['Drug'] == 'ML297']['Cell_ID']) | set(ud[ud['Drug'] == 'ML297']['Cell_ID']))
    pkl = _pkl_map((ORIG_DIR,))
    preds = {'Pre': lambda c: 'gabazine' in c and not any(k in c for k in ('ml297', 'ml-297', 'etx', 'baclofen')),
             'Post': lambda c: 'ml297' in c or 'ml-297' in c}
    rows = []
    for cid in cells:
        if cid not in pkl:
            continue
        df = pd.read_pickle(pkl[cid]).reset_index(drop=True)
        conds = df['stimulus_metadata_dict'].apply(
            lambda d: str(d.get('condition', '')).strip().lower() if isinstance(d, dict) else '')
        rec = {'Cell_ID': cid, 'Genotype': mdf.loc[cid, 'Genotype'] if cid in mdf.index else 'UNK',
               'Sex': mdf.loc[cid, 'Sex'] if cid in mdf.index else ''}
        for tag, pred in preds.items():
            vms, rins, rins50, ih = [], [], [], []
            for i, r in df.iterrows():
                if str(r.get('clamp_mode', '')).strip().lower() in ('vc', 'voltage clamp', 'v-clamp') or not pred(conds.iloc[i]):
                    continue
                sw = r.get('sweep')
                if sw is None:
                    continue
                v = np.asarray(sw, float)
                sr = float(r.get('acquisition_frequency', np.nan))
                if not np.isfinite(sr) or sr <= 0:
                    dt = float(r.get('dt', 0.05))
                    sr = 1000.0 / dt if dt < 1.0 else 1.0 / dt
                b_end, pa, pb = int(45 * sr / 1000), int(55 * sr / 1000), int(145 * sr / 1000)
                if len(v) <= int(160 * sr / 1000):
                    continue
                vm = float(np.mean(v[:b_end]))
                if -110 < vm < -30:
                    vms.append(vm)
                cmd, amp = r.get('stim_command'), np.nan
                if cmd is not None and len(cmd) > pb:
                    cmd = np.asarray(cmd, float)
                    h = float(np.median(cmd[:b_end]))
                    ih.append(h)
                    a = float(np.median(cmd[pa:pb])) - h
                    amp = a if abs(a) >= 10 else np.nan
                if np.isfinite(amp):
                    rin = calculate_input_resistance_from_test_pulse(v, sampling_rate=sr, pulse_start_ms=50,
                                                                     pulse_duration_ms=100, pulse_amp_pA=amp)
                    if np.isfinite(rin) and 10 < rin < 500:
                        rins.append(float(rin))
                elif float(np.mean(v[pa:pb])) - vm < -1.0:
                    rin = calculate_input_resistance_from_test_pulse(v, sampling_rate=sr, pulse_start_ms=50,
                                                                     pulse_duration_ms=100, pulse_amp_pA=-50.0)
                    if np.isfinite(rin) and 10 < rin < 500:
                        rins50.append(float(rin))
            use = rins if rins else rins50
            rec.update({f'Vm_{tag}': np.mean(vms) if vms else np.nan, f'Rin_{tag}': np.mean(use) if use else np.nan,
                        f'Ihold_{tag}': np.mean(ih) if ih else np.nan, f'nRin_{tag}': len(use)})
        rows.append(rec)
    out = pd.DataFrame(rows)
    out['Delta_Rin'] = out['Rin_Post'] - out['Rin_Pre']
    out['Pct_dRin'] = 100 * out['Delta_Rin'] / out['Rin_Pre']
    out['Delta_Vm'] = out['Vm_Post'] - out['Vm_Pre']
    out['Delta_Ihold'] = out['Ihold_Post'] - out['Ihold_Pre']
    out = out.dropna(subset=['Rin_Pre', 'Rin_Post'])
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(f'Saved {len(out)} ML297 cells -> {out_csv}')
    return out


def extract_stim_amps(out_csv=os.path.join(REV_PD, 'Stimulation_Amplitudes_All.csv')):
    """Representative (unitary, ISI = 300 ms) stimulation amplitude per channel for EVERY processed cell in the
    original (All_Combined_Data) and revision (paper_revisions_experiments/processed_data) folders, mapped to
    pathway (Perforant/ECIII, Schaffer/CA3, Stratum oriens) exactly as update_master_df_stim_amps.py."""
    mdf = load_master_df().drop_duplicates('Cell_ID')
    recs = []
    for cid, path in _pkl_map().items():
        try:
            df = pd.read_pickle(path)
        except Exception:
            continue
        if 'stimulus_metadata_dict' not in df.columns:
            continue
        a = {1: [], 2: []}
        u = {1: [], 2: []}
        lab = {1: set(), 2: set()}
        for m in df['stimulus_metadata_dict']:
            if not isinstance(m, dict):
                continue
            for ch in (1, 2):
                try:
                    val = float(m.get(f'channel_{ch}_amp', np.nan))
                except (TypeError, ValueError):
                    val = np.nan
                if np.isfinite(val) and val > 0:
                    a[ch].append(val)
                    if str(m.get('ISI', '')) in ('300', '300.0'):
                        u[ch].append(val)
                if m.get(f'channel_{ch}_label'):
                    lab[ch].add(str(m.get(f'channel_{ch}_label')))
        rep = {ch: (pd.Series(u[ch]).mode()[0] if u[ch] else (pd.Series(a[ch]).mode()[0] if a[ch] else np.nan))
               for ch in (1, 2)}
        recs.append({'Cell_ID': cid, 'ch1_amp': rep[1], 'ch2_amp': rep[2],
                     'ch1_label': ', '.join(lab[1]), 'ch2_label': ', '.join(lab[2])})
    sa = pd.DataFrame(recs).merge(
        mdf[['Cell_ID', 'Genotype', 'Sex', 'Paper Version', 'Inclusion', 'Experiment Notes', 'Stimulation Pathways']],
        on='Cell_ID', how='inner')
    P, S, O = [], [], []
    for _, r in sa.iterrows():
        ps = str(r['Stimulation Pathways']).lower()
        l1, l2 = r['ch1_label'].lower(), r['ch2_label'].lower()
        p = s = o = np.nan
        if 'perforant' in ps or 'perforant' in l1:
            p = r['ch1_amp']
        elif 'oriens' in ps or 'oriens' in l1:
            o = r['ch1_amp']
        elif 'schaffer' in ps or 'schaffer' in l1:
            s = r['ch1_amp']
        if 'schaffer' in ps or 'schaffer' in l2:
            s = r['ch2_amp']
        elif 'perforant' in ps or 'perforant' in l2:
            p = r['ch2_amp']
        elif 'oriens' in ps or 'oriens' in l2:
            o = r['ch2_amp']
        P.append(p), S.append(s), O.append(o)
    sa['Perforant_Stim_Amp'], sa['Schaffer_Stim_Amp'], sa['Stratum_Oriens_Stim_Amp'] = P, S, O
    sa = sa[sa['Inclusion'].astype(str).str.startswith('Yes')]
    sa.to_csv(out_csv, index=False)
    print(f'Saved stimulation amplitudes for {len(sa)} included cells -> {out_csv}')
    return sa


# ----------------------------------------------------------------------------------------------
# Plateau pharmacology rows (Figure 8 / Supplemental ETX)
# ----------------------------------------------------------------------------------------------
def plateau_drug_row(fig, gs_row, before, after, delta_df, drug, labels, color, row_title=None,
                     lme_section=None, use_fig8_lme=False, include_paired=True):
    """One Fig-9 style row: WT traces | I80T/+ traces | [optional paired Before/After] | Δ plateau area (WT vs I80T/+).
    Strictly gates significance brackets on R LME: within-genotype stars ONLY if Genotype:Condition p < 0.05
    and emmeans p_FDR < 0.05; Delta bracket ONLY if (1 | Animal) LME p < 0.05."""
    d = rename_genotype(delta_df[(delta_df['Drug'] == drug) & (delta_df['Pathway'] == 'Both')].copy())
    ids = set(d['Cell_ID'].astype(str))
    b = {k: v for k, v in before.items() if str(k) in ids and 'Both' in v.get('traces', {})}
    a = {k: v for k, v in after.items() if str(k) in ids and 'Both' in v.get('traces', {})}
    if include_paired:
        sg = gs_row.subgridspec(1, 4, width_ratios=[1.2, 1.2, 1.0, 0.85], wspace=0.5)
        axes = [fig.add_subplot(sg[i]) for i in range(4)]
    else:
        sg = gs_row.subgridspec(1, 3, width_ratios=[1.2, 1.2, 0.85], wspace=0.45)
        axes = [fig.add_subplot(sg[i]) for i in range(3)]
    for ax, g, lab, leg in [(axes[0], 'WT', labels[0], True), (axes[1], 'I80T/+', labels[1], False)]:
        add_subplot_label(ax, lab)
        plot_traces_GIRK_v2(ax, b, a, g, drug, after_color=color, add_legend=leg, add_scale=(g == 'WT'))
        n, nm = n_cells_mice(d[d['Genotype'] == g]['Cell_ID'])
        ax.set_title(f'{g} (n = {n} cells / {nm} mice)', fontsize=FONT_PT)
    int_p, ph_map, delta_p = None, None, None
    if use_fig8_lme:
        info = lookup_fig8_lme(drug, 'Both', 'Plateau')
        int_p, ph_map, delta_p = info['int_p'], info['posthoc'], info['delta_p']
    elif lme_section is not None:
        info_p = lookup_revision_lme(lme_section, 'Plateau Area (Pre vs Post)', 'Both')
        info_d = lookup_revision_lme(lme_section, 'Delta Plateau Area', 'Both')
        int_p, ph_map, delta_p = info_p['int_p'], info_p['posthoc'], info_d['geno_p']
    pw = None
    if include_paired:
        panel_label(axes[2], labels[2])
        pw = paired_pre_post(axes[2], d, 'Pre_Area', 'Post_Area', ['Pre', 'Post'],
                             ylabel='Plateau area (mV·s)', title=f'{drug}: pre vs post',
                             interaction_p=int_p, posthoc_pvals=ph_map)
        ax_d, lab_d = axes[3], labels[3]
    else:
        ax_d, lab_d = axes[2], labels[2]
    panel_label(ax_d, lab_d)
    pd_ = delta_bars(ax_d, d, 'Delta_Area', ylabel='Δ Plateau area (mV·s)', title=f'{drug} Δ', lme_p=delta_p)
    if row_title:
        axes[0].text(-0.25, 1.30, row_title, transform=axes[0].transAxes, fontsize=FONT_PT, fontweight='bold')
    return axes, {'paired_LME': pw, 'G_x_C_p': int_p, 'delta_LME_p': pd_, 'n': d.groupby('Genotype')['Cell_ID'].nunique().to_dict()}


def load_plateau_sets():
    """Returns dict of {'Original': (traces, delta_df), 'Revision': (...)} for plateau pharmacology."""
    orig_tr = None
    for p in (os.path.join(PD, 'Plateau_data', 'All_Plateau_Traces.pkl'),
              os.path.join(BOX_DATA, 'paper_data', 'Plateau_data', 'All_Plateau_Traces.pkl')):
        if os.path.exists(ensure_local(p)):
            orig_tr = pd.read_pickle(p)
            break
    rev_tr = pd.read_pickle(ensure_local(os.path.join(REV_PD, 'Plateau_data', 'All_Plateau_Traces.pkl')))
    return {'Original': (orig_tr, pd.read_csv(os.path.join(PD, 'Plateau_data', 'Plateau_Delta_GIRK.csv'))),
            'Revision': (rev_tr, pd.read_csv(os.path.join(REV_PD, 'Plateau_data', 'Plateau_Delta_GIRK.csv')))}


def combine_plateau_sets(sets, drug='ETX'):
    tr_b, tr_a, deltas = {}, {}, []
    for name, (tr, dd) in sets.items():
        tr_b.update(tr.get(f'Before_{drug}', {}))
        tr_a.update(tr.get(f'After_{drug}', {}))
        x = dd[(dd['Drug'] == drug) & (dd['Pathway'] == 'Both')].copy()
        x['Dataset'] = name
        deltas.append(x)
    return tr_b, tr_a, pd.concat(deltas, ignore_index=True).drop_duplicates('Cell_ID', keep='last')


def girk_stats_table(delta_df, drug, value_cols=('Pre_Area', 'Post_Area', 'Delta_Area'), label=''):
    """Long stats table: within-genotype Wilcoxon (pre vs post) + WT vs I80T/+ MWU on Δ."""
    d = rename_genotype(delta_df[(delta_df['Drug'] == drug) & (delta_df['Pathway'] == 'Both')])
    pre, post, dlt = value_cols
    rows = []
    for g in GENOS:
        s = d[d['Genotype'] == g]
        n, nm = n_cells_mice(s['Cell_ID'])
        rows.append(dict(Dataset=label, Drug=drug, Comparison=f'{g}: before vs after', n=f'{n} cells / {nm} mice',
                         Mean_1=s[pre].mean(), SEM_1=s[pre].sem(), Mean_2=s[post].mean(), SEM_2=s[post].sem(),
                         Test='Wilcoxon signed-rank', p=wilcoxon_p(s[post], s[pre])))
    w, m = d[d['Genotype'] == 'WT'][dlt], d[d['Genotype'] == 'I80T/+'][dlt]
    rows.append(dict(Dataset=label, Drug=drug, Comparison='Δ: WT vs I80T/+', n=f'{len(w)} vs {len(m)}',
                     Mean_1=w.mean(), SEM_1=w.sem(), Mean_2=m.mean(), SEM_2=m.sem(), Test='Mann-Whitney U', p=mwu(w, m)))
    out = pd.DataFrame(rows)
    out['Sig'] = out['p'].apply(sig_str)
    return out


# ==============================================================================================
# SECTION 2 — QUINIDINE VOLTAGE-CLAMP / CURRENT-CLAMP ANALYSIS (New Figure 3)
# Auto-extracted from Revision_Figures_Notebook_new 2.ipynb (Figure R7/R8 + paper-figure cells)
# ==============================================================================================

import os, sys, io, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

REVISION_ROOT = os.path.join(ROOT, 'paper_data', 'Paper_Revision_data')
R7_OUTPUT_DIR = os.path.join(ROOT, 'paper_figures', 'revision_figures')
QUIN_CACHE_PATH = os.path.join(REVISION_ROOT, 'Quinidine_VC', 'quinidine_figure_cache.pkl')
os.makedirs(R7_OUTPUT_DIR, exist_ok=True)


def save_fig_r7(fig, name):
    for ext in ('.png', '.pdf', '.svg'):
        fig.savefig(os.path.join(R7_OUTPUT_DIR, name + ext), dpi=300, bbox_inches='tight')


def display(x):
    print(x.to_string() if hasattr(x, 'to_string') else x)

import os
import subprocess
import numpy as np
import pandas as pd
from analysis_utils import calculate_input_resistance_from_test_pulse


VC_PROCESSED_DIR = '/Users/samgritz/Library/CloudStorage/Box-Box/Milstein-Shared/Sam/GNB1_Paper_Data/paper_revisions_experiments/processed_data'


MASTER_DF_PATH = '/Users/samgritz/Library/CloudStorage/Box-Box/Milstein-Shared/Sam/GNB1_Paper_Data/master_df.csv'


if not os.path.exists(MASTER_DF_PATH):
    MASTER_DF_PATH = 'master_df.csv'


OUT_DIR_R7 = 'paper_data/Paper_Revision_data/Quinidine_VC'


R_SCRIPT_R7 = 'R_scripts/Figure_R7_Quinidine_VC_Stats.R'


os.makedirs(OUT_DIR_R7, exist_ok=True)


VC_CELL_FILES = [
    ('20261008_c2', '10082026_c2_processed_data.pkl'),
    ('20261008_c3', '10082026_c3_processed_data.pkl'),
    ('20261013_c4', '10132026_c4_processed_data.pkl'),
    ('20261013_c5', '10132026_c5_processed_data.pkl'),
    ('20261013_c6', '10132026_c6_processed_data.pkl'),
    ('20261013_c7', '10132026_c7_processed_data.pkl'),
    ('20261015_c1', '10152026_c1_processed_data.pkl'),
    ('20261015_c2', '10152026_c2_processed_data.pkl'),
    ('20261015_c3', '10152026_c3_processed_data.pkl'),
    ('20261015_c4', '10152026_c4_processed_data.pkl'),
    ('20261020_c1', '10212026_c1_processed_data.pkl'),   # recorded Oct 20; pickle named 10212026
    ('20261102_c1', '11022026_c1_processed_data.pkl'),
    ('20261102_c2', '11022026_c2_processed_data.pkl'),
    ('20261105_c1', '11052026_c1_processed_data.pkl'),
    ('20261105_c2', '11052026_c2_processed_data.pkl'),
    ('20261105_c3', '11052026_c3_processed_data.pkl'),
    ('20261106_c1', '11062026_c1_processed_data.pkl'),
    ('20261106_c2', '11062026_c2_processed_data.pkl'),
    ('20261106_c3', '11062026_c3_processed_data.pkl'),
    ('20261110_c1', '11102026_c1_processed_data.pkl'),
    ('20261110_c2', '11102026_c2_processed_data.pkl'),
    ('20261110_c3', '11102026_c3_processed_data.pkl'),
    ('20261110_c4', '11102026_c4_processed_data.pkl'),
    ('20261112_c1', '11122026_c1_processed_data.pkl'),
    ('20261112_c2', '11122026_c2_processed_data.pkl'),
    ('20261112_c3', '11122026_c3_processed_data.pkl'),
    ('20261118_c1', '11182026_c1_processed_data.pkl'),
    ('20261118_c2', '11182026_c2_processed_data.pkl'),
    ('20261118_c3', '11182026_c3_processed_data.pkl'),
    ('20261118_c4', '11182026_c4_processed_data.pkl'),

]


MIN_RIN_MOHM = 50.0


MAX_RIN_MOHM = 400.0


MAX_RIN_DROP_PCT = 20.0


MAX_PCT_RA_CHANGE = 35.0


MAX_ABS_DRA_MOHM = 12.0


VC_MAX_PCT_RA_CHANGE = 25.0  # stricter series-resistance stability cutoff for voltage-clamp ramps only


MAX_RA_MOHM = 40.0


MIN_IHOLD_PA = -200.0


VM_REST_MAX_MV = -40.0


GENOTYPES = ['WT', 'I80T/+']


GENO_COLORS_R7 = {'WT': '#4A90D9', 'I80T/+': '#D94A4A'}


TTX_LABEL, QUIN_LABEL = 'TTX', 'TTX + Quinidine'


CURRENT_UNIT = 'nA'


BASELINE_WINDOW_MS = (170, 340)


WINDOW_MV = 1.0


PROBE_VOLTAGES = list(range(-100, 101, 20))


V_GRID = np.arange(-100, 100.5, 0.5)


ZOOM_X, ZOOM_Y = (-100, 25), (-0.2, 1.0)


HYP_SLOPE_MV = (-100, -80)


LJP_MV = 13.0


K_OUT_MM, K_IN_MM, TEMP_C = 2.5, 140.0, 35.0


E_K_MV = 1000 * 8.314 * (273.15 + TEMP_C) / 96485 * np.log(K_OUT_MM / K_IN_MM)


APPLY_LJP_CORRECTION = False


APPLY_RA_CORRECTION = False


VM_CORR_MAX_CMD_MV = -40.0 if APPLY_RA_CORRECTION else 0.0


VM_GRID = np.arange(-115.0, 0.5, 0.5)


GHK_WINDOW_MV = (-100, -50)


GHK_V_SHIFT_MV = LJP_MV


SEC_I_WINDOW_MV = (-70, -50)


def ghk_k_per_permeability(vm_mv):
    """GHK K+ current (A) per unit permeability (m^3/s) at membrane potential vm_mv (mV), actual solutions, 35 C."""
    F_, R_, T_ = 96485.0, 8.314, 273.15 + TEMP_C
    vv = np.asarray(vm_mv, dtype=float) / 1000.0
    u = vv * F_ / (R_ * T_)
    u = np.where(np.abs(u) < 1e-9, 1e-9, u)
    return (F_ ** 2 / (R_ * T_)) * vv * (K_IN_MM - K_OUT_MM * np.exp(-u)) / (1.0 - np.exp(-u))


def fit_ghk(v_mv, i_na, v_shift_mv=GHK_V_SHIFT_MV):
    """Linear LSQ fit of i = P*GHK(v - v_shift_mv) + c. Returns P (1e-12 cm^3/s), c (nA), R^2, and R^2 of an ohmic
    (straight-line) fit over the same points for comparison of shape (open rectifier vs linear)."""
    # 1 unit of P = 1e-12 cm^3/s = 1e-18 m^3/s; 1 A = 1e9 nA -> factor = 1e-18 * 1e9 = 1e-9 nA per (1e-12 cm^3/s).
    # Keeping g on this O(1e-3) scale also keeps [g, 1] well-conditioned for lstsq.
    g = ghk_k_per_permeability(v_mv - v_shift_mv) * 1e-9                  # nA per (1e-12 cm^3/s)
    X = np.column_stack([g, np.ones_like(g)])
    (p_12, c), *_ = np.linalg.lstsq(X, i_na, rcond=None)
    ss_tot = np.sum((i_na - i_na.mean()) ** 2)
    r2 = 1 - np.sum((i_na - X @ np.array([p_12, c])) ** 2) / ss_tot
    lin = np.polyfit(v_mv, i_na, 1)
    r2_lin = 1 - np.sum((i_na - np.polyval(lin, v_mv)) ** 2) / ss_tot
    return float(p_12), float(c), float(r2), float(r2_lin)


V_AXIS_LABEL = ('Membrane potential (mV; ' + ' and '.join(
    [t for t, on in (('LJP', APPLY_LJP_CORRECTION), ('$R_a$', APPLY_RA_CORRECTION)) if on]) + '-corrected)'
    if (APPLY_LJP_CORRECTION or APPLY_RA_CORRECTION) else 'Command voltage (mV)')


VM_SMOOTH_MS = 5.0


_master = pd.read_csv(MASTER_DF_PATH, low_memory=False).set_index('Cell_ID')


_missing = [cid for cid, _ in VC_CELL_FILES if cid not in _master.index]


if _missing:
    raise KeyError(f'Not in master_df.csv (add them there first): {_missing}')


_geno = _master['Genotype'].replace({'GNB1': 'I80T/+'})


_ar = _master['Access Resistance Decline']


_vm = pd.to_numeric(_master['Vm rest/start (mV)'], errors='coerce')


VC_CELLS_ALL = [(cid, _geno[cid], fname) for cid, fname in VC_CELL_FILES]


def measure_vc_test_pulse(v_cmd_mv, i_rec_na, dt_ms):
    """Measure Ra (MOhm), Rin (MOhm), R_tot (MOhm), and I_hold (pA) from the -5 mV VC test pulse (50-150 ms)."""
    t = np.arange(len(i_rec_na)) * dt_ms
    m_base = (t >= 10.0) & (t <= 48.0)
    m_peak = (t >= 49.5) & (t <= 55.0)
    m_step = (t >= 100.0) & (t <= 148.0)
    v_base = float(np.mean(v_cmd_mv[m_base]))
    v_step = float(np.mean(v_cmd_mv[m_step]))
    dv_mv = v_step - v_base
    if abs(dv_mv) < 1.0:
        return None
    i_base = float(np.mean(i_rec_na[m_base]))
    i_ss = float(np.mean(i_rec_na[m_step]))
    di_pk_arr = i_rec_na[m_peak] - i_base
    idx_pk = int(np.argmin(di_pk_arr) if dv_mv < 0 else np.argmax(di_pk_arr))
    di_peak = float(di_pk_arr[idx_pk])
    di_ss = i_ss - i_base
    ra = dv_mv / di_peak if abs(di_peak) > 1e-6 else np.nan
    rtot = dv_mv / di_ss if abs(di_ss) > 1e-6 else np.nan
    rin = rtot - ra if (np.isfinite(rtot) and np.isfinite(ra)) else np.nan
    return {'Ra_MOhm': ra, 'Rin_MOhm': rin, 'R_tot_MOhm': rtot, 'I_hold_pA': i_base * 1000.0}


def evaluate_vc_qc(cell_list):
    """Measure Ra & Rin on every VC (and CC Coarse-FI) sweep and apply algorithmic inclusion cutoffs."""
    sweep_rows, cell_rows = [], []
    for cid, geno, fname in cell_list:
        df = pd.read_pickle(os.path.join(VC_PROCESSED_DIR, fname)).reset_index(drop=True)
        cond_series = df['stimulus_metadata_dict'].apply(
            lambda d: str(d.get('condition', '')).strip() if isinstance(d, dict) else ''
        )
        vc_idx = 0
        cell_sweeps = []
        cc_rins = []
        for idx, row in df.iterrows():
            if row['clamp_mode'] == 'VC' and row['stim_record'] is not None:
                v = np.asarray(row['sweep'], dtype=float)
                i = np.asarray(row['stim_record'], dtype=float)
                if np.all(np.isnan(i)):
                    continue
                tp = measure_vc_test_pulse(v, i, float(row['dt']))
                if tp is None:
                    continue
                c_raw = cond_series.iloc[idx]
                c_norm = c_raw if c_raw in (TTX_LABEL, QUIN_LABEL) else 'Other/Wash-in'
                is_ramp = bool(np.nanmax(v) > 50.0)
                rec = {
                    'Cell_ID': cid, 'Genotype': geno, 'File_Sweep_Idx': int(idx),
                    'VC_Sweep_Order': vc_idx, 'Condition': c_norm, 'Is_Ramp': is_ramp, **tp,
                }
                vc_idx += 1
                sweep_rows.append(rec)
                cell_sweeps.append(rec)
            elif row['clamp_mode'] == 'CC' and row['stim_command'] is not None:
                sr = 1000.0 / float(row['dt'])
                cmd = np.asarray(row['stim_command'], dtype=float)
                a, b = int(50 * sr / 1000), int(150 * sr / 1000)
                if len(cmd) > b:
                    amp = float(np.median(cmd[a + int(0.05 * (b - a)): b - int(0.05 * (b - a))]))
                    if abs(amp) >= 10.0:
                        cc_rins.append(float(calculate_input_resistance_from_test_pulse(
                            np.asarray(row['sweep'], dtype=float), sampling_rate=sr,
                            pulse_start_ms=50, pulse_duration_ms=100, pulse_amp_pA=amp
                        )))

        cdf = pd.DataFrame(cell_sweeps)
        ramps = cdf[cdf['Is_Ramp'] & cdf['Condition'].isin([TTX_LABEL, QUIN_LABEL])]
        ra_ttx = float(ramps.loc[ramps['Condition'] == TTX_LABEL, 'Ra_MOhm'].mean())
        ra_quin = float(ramps.loc[ramps['Condition'] == QUIN_LABEL, 'Ra_MOhm'].mean())
        abs_dra_mohm = abs(ra_quin - ra_ttx)
        pct_dra = 100.0 * (ra_quin - ra_ttx) / ra_ttx
        max_cond_ra = max(ra_ttx, ra_quin)
        ihold_ttx = float(ramps.loc[ramps['Condition'] == TTX_LABEL, 'I_hold_pA'].mean())
        ihold_quin = float(ramps.loc[ramps['Condition'] == QUIN_LABEL, 'I_hold_pA'].mean())
        min_cond_ihold = min(ihold_ttx, ihold_quin)
        min_sweep_ihold = float(cdf['I_hold_pA'].min())
        rin_ttx = float(ramps.loc[ramps['Condition'] == TTX_LABEL, 'Rin_MOhm'].mean())
        rin_quin = float(ramps.loc[ramps['Condition'] == QUIN_LABEL, 'Rin_MOhm'].mean())
        pct_drin = 100.0 * (rin_quin - rin_ttx) / rin_ttx
        max_cond_rin = max(rin_ttx, rin_quin)
        min_rin_vc = float(cdf['Rin_MOhm'].min())
        min_rin_ramp = float(ramps['Rin_MOhm'].min())
        min_rin_cc = float(np.nanmin(cc_rins)) if len(cc_rins) else np.nan
        min_rin_any = min(min_rin_vc, min_rin_cc) if np.isfinite(min_rin_cc) else min_rin_vc
        vm_rest = float(_vm.get(cid, np.nan))

        reasons = []
        if np.isfinite(vm_rest) and vm_rest >= VM_REST_MAX_MV:
            reasons.append(f'Vm={vm_rest:.1f}>={VM_REST_MAX_MV:.0f}')
        if min_rin_any < MIN_RIN_MOHM:
            reasons.append(f'Min_Rin={min_rin_any:.1f}<{MIN_RIN_MOHM:.0f}')
        if max_cond_rin > MAX_RIN_MOHM:
            reasons.append(f'Max_Rin={max_cond_rin:.1f}>{MAX_RIN_MOHM:.0f}')
        if pct_drin < -MAX_RIN_DROP_PCT:
            reasons.append(f'dRin={pct_drin:.1f}%<-{MAX_RIN_DROP_PCT:.0f}%')
        if abs(pct_dra) > MAX_PCT_RA_CHANGE and abs_dra_mohm > MAX_ABS_DRA_MOHM:
            reasons.append(f'|dRa|={abs(pct_dra):.1f}%>{MAX_PCT_RA_CHANGE:.0f}% ({abs_dra_mohm:.1f}>{MAX_ABS_DRA_MOHM:.0f}M)')
        if max_cond_ra > MAX_RA_MOHM:
            reasons.append(f'Ra={max_cond_ra:.1f}>{MAX_RA_MOHM:.0f}')
        if min_sweep_ihold < MIN_IHOLD_PA:
            reasons.append(f'Min_Ihold={min_sweep_ihold:.1f}<{MIN_IHOLD_PA:.0f}')

        cell_rows.append({
            'Cell_ID': cid,
            'Genotype': geno,
            'Master_AR_Decl': str(_ar.get(cid, '')),
            'Vm_rest_mV': vm_rest,
            'n_VC_All': len(cdf),
            'n_Ramps': len(ramps),
            'Ra_TTX_MOhm': ra_ttx,
            'Ra_Quin_MOhm': ra_quin,
            'Abs_dRa_MOhm': abs_dra_mohm,
            'Pct_dRa': pct_dra,
            'Abs_Pct_dRa': abs(pct_dra),
            'Max_Cond_Ra_MOhm': max_cond_ra,
            'Ihold_TTX_pA': ihold_ttx,
            'Ihold_Quin_pA': ihold_quin,
            'Min_Cond_Ihold_pA': min_cond_ihold,
            'Min_Sweep_Ihold_pA': float(cdf['I_hold_pA'].min()),
            'Rin_TTX_MOhm': rin_ttx,
            'Rin_Quin_MOhm': rin_quin,
            'Pct_dRin': pct_drin,
            'Max_Cond_Rin_MOhm': max_cond_rin,
            'Min_Rin_VC_MOhm': min_rin_vc,
            'Min_Rin_Ramp_MOhm': min_rin_ramp,
            'Min_Rin_CC_MOhm': min_rin_cc,
            'Min_Rin_Any_MOhm': min_rin_any,
            'Min_Ihold_pA': float(cdf['I_hold_pA'].min()),
            'QC_Pass': len(reasons) == 0,
            'QC_Pass_VC': (len(reasons) == 0) and (abs(pct_dra) <= VC_MAX_PCT_RA_CHANGE),
            'Drop_Reasons': '; '.join(reasons) if reasons else ('PASS' if abs(pct_dra) <= VC_MAX_PCT_RA_CHANGE else f'VC_ONLY: |dRa|={abs(pct_dra):.1f}%>{VC_MAX_PCT_RA_CHANGE:.0f}%'),
        })
    return pd.DataFrame(sweep_rows), pd.DataFrame(cell_rows)


def load_cc_coarse_fi_rin(path):
    """Rin (MOhm) of every current-clamp Coarse-FI sweep of one cell, labelled TTX / TTX + Quinidine."""
    df = pd.read_pickle(path).reset_index(drop=True)
    cond = df['stimulus_metadata_dict'].apply(lambda d: str(d.get('condition', '')).strip() if isinstance(d, dict) else '')
    quin_idx = np.where(cond == QUIN_LABEL)[0]
    first_quin = quin_idx.min() if len(quin_idx) else len(df)
    rows = []
    for i, r in df.iterrows():
        if r['clamp_mode'] != 'CC':
            continue
        label, inferred = cond[i], False
        if label == '':
            label, inferred = (TTX_LABEL if i < first_quin else QUIN_LABEL), True
        if label not in RIN_COND_LABELS:
            continue
        sr = 1000.0 / float(r['dt'])
        cmd = np.asarray(r['stim_command'], dtype=float)
        a, b = int(RIN_PULSE_START_MS * sr / 1000), int((RIN_PULSE_START_MS + RIN_PULSE_DUR_MS) * sr / 1000)
        amp = float(np.median(cmd[a + int(0.05 * (b - a)): b - int(0.05 * (b - a))]))
        rin = calculate_input_resistance_from_test_pulse(
            np.asarray(r['sweep'], dtype=float), sampling_rate=sr,
            pulse_start_ms=RIN_PULSE_START_MS, pulse_duration_ms=RIN_PULSE_DUR_MS, pulse_amp_pA=amp)
        rows.append({'Condition': label, 'Rin': rin, 'Amp (pA)': amp, 'Inferred': inferred})
    return pd.DataFrame(rows)


def compute_cc_rin_summary(cell_list):
    """Compute per-sweep and per-cell Coarse-FI Rin summary for a cell cohort."""
    sweep_rows, cell_rows = [], []
    for cell, geno, fname in cell_list:
        s = load_cc_coarse_fi_rin(os.path.join(VC_PROCESSED_DIR, fname))
        s.insert(0, 'Cell', cell)
        s.insert(1, 'Genotype', geno)
        sweep_rows.append(s)
    rin_sweeps = pd.concat(sweep_rows, ignore_index=True)
    for (cell, geno), g in rin_sweeps.groupby(['Cell', 'Genotype'], sort=False):
        row = {'Cell': cell, 'Genotype': geno}
        for c in RIN_COND_LABELS:
            gc = g[g['Condition'] == c]
            row[f'Rin {c} (MOhm)'] = gc['Rin'].mean() if len(gc) else np.nan
            row[f'n sweeps {c}'] = len(gc)
            row[f'n inferred {c}'] = int(gc['Inferred'].sum())
        row['Delta Rin (MOhm)'] = row['Rin TTX + Quinidine (MOhm)'] - row['Rin TTX (MOhm)']
        row['% change'] = 100 * row['Delta Rin (MOhm)'] / row['Rin TTX (MOhm)']
        cell_rows.append(row)
    return rin_sweeps, pd.DataFrame(cell_rows)


def _stagger_y(ys, min_gap):
    """Return y positions adjusted so sorted labels stay at least min_gap apart."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for k in range(1, len(order)):
        prev_i, cur_i = order[k - 1], order[k]
        if out[cur_i] - out[prev_i] < min_gap:
            out[cur_i] = out[prev_i] + min_gap
    return out


def plot_vc_qc(sweeps_df, cells_df):
    """Plot per-sweep Ra, TTX vs Quinidine paired Ra, % change in Ra, Min Rin, and I_hold cutoffs."""
    fig, axes = plt.subplots(2, 4, figsize=(24.5, 9.8))
    (ax_wt, ax_mut, ax_pair, ax_dra), (ax_minr, ax_rin_tr, ax_ih_pair, ax_ih_tr) = axes

    # Panels A & B: Per-sweep Ra across every VC ramp sweep (TTX 1..5 | Quin 6..10)
    ramps = sweeps_df[sweeps_df['Is_Ramp'] & sweeps_df['Condition'].isin([TTX_LABEL, QUIN_LABEL])].copy()

    for ax, g, panel_lbl, min_gap, ylim_top in (
        (ax_wt, 'WT', 'A. Per-sweep Ra — WT Ramps', 2.0, 45.5),
        (ax_mut, 'I80T/+', 'B. Per-sweep Ra — I80T/+ Ramps', 3.4, 73.0),
    ):
        g_cells = cells_df[cells_df['Genotype'] == g]
        n_pass = int(g_cells['QC_Pass'].sum())
        ax.axvspan(0.5, 5.5, color='#f3f6fa', zorder=0)
        ax.axvline(5.5, color='#666666', lw=1.0, ls=':')
        ax.axhline(MAX_RA_MOHM, color='#b22222', lw=1.3, ls='--', label=f'Max mean Ra cutoff ({MAX_RA_MOHM:.0f} MOhm)')
        drop_annots = []
        for _, cr in g_cells.iterrows():
            cid = cr['Cell_ID']
            sub = ramps[ramps['Cell_ID'] == cid].sort_values('VC_Sweep_Order')
            ttx_s = sub[sub['Condition'] == TTX_LABEL]
            quin_s = sub[sub['Condition'] == QUIN_LABEL]
            xs = np.concatenate([np.arange(1, len(ttx_s) + 1), np.arange(6, 6 + len(quin_s))])
            ys = np.concatenate([ttx_s['Ra_MOhm'].to_numpy(), quin_s['Ra_MOhm'].to_numpy()])
            ok = cr['QC_Pass']
            col = GENO_COLORS_R7[g] if ok else '#555555'
            ax.plot(xs, ys, marker='o' if ok else 'x', ms=4 if ok else 5.5,
                    color=col, ls='-' if ok else '--', lw=1.5 if ok else 1.7, alpha=0.78 if ok else 0.85)
            if not ok:
                drop_annots.append((xs[-1], ys[-1], f"{cid[4:]} ({cr['Drop_Reasons'].split(';')[0]})"))
        if drop_annots:
            y_targets = _stagger_y([a[1] for a in drop_annots], min_gap=min_gap)
            for (x_end, y_end, txt), y_txt in zip(drop_annots, y_targets):
                ax.annotate(txt, xy=(x_end, y_end), xytext=(x_end + 0.35, y_txt),
                            fontsize=7.2, color='#222222', va='center',
                            arrowprops=dict(arrowstyle='-', color='#888888', lw=0.6))
        ax.set_xlim(0.5, 14.3)
        ax.set_ylim(top=ylim_top)
        ax.set_xticks([3, 8]); ax.set_xticklabels(['TTX Ramps (1-5)', 'TTX + Quin Ramps (6-10)'])
        ax.set_ylabel('Access resistance Ra (M$\Omega$)')
        ax.set_title(f'{panel_lbl} ({n_pass}/{len(g_cells)} passed)', fontsize=11)
        ax.legend(frameon=False, fontsize=8, loc='upper left')

    # Panel C: Paired Mean Ra (TTX vs TTX + Quinidine)
    for gi, g in enumerate(GENOTYPES):
        sub = cells_df[cells_df['Genotype'] == g]
        x0, x1 = gi * 1.4, gi * 1.4 + 0.72
        drop_c = []
        for _, cr in sub.iterrows():
            ok = cr['QC_Pass']
            col = GENO_COLORS_R7[g] if ok else '#666666'
            ax_pair.plot([x0, x1], [cr['Ra_TTX_MOhm'], cr['Ra_Quin_MOhm']],
                         color=col, ls='-' if ok else '--', lw=1.4 if ok else 1.7,
                         marker='o' if ok else 'x', ms=5, alpha=0.8)
            if not ok:
                drop_c.append((x1, cr['Ra_Quin_MOhm'], cr['Cell_ID'][4:]))
        if drop_c:
            y_targets = _stagger_y([d[1] for d in drop_c], min_gap=2.2)
            for (xp, yp, lbl), y_txt in zip(drop_c, y_targets):
                ax_pair.annotate(lbl, xy=(xp, yp), xytext=(xp + 0.08, y_txt),
                                 fontsize=7.2, va='center', color='#222222',
                                 arrowprops=dict(arrowstyle='-', color='#888888', lw=0.6))
    ax_pair.axhline(MAX_RA_MOHM, color='#b22222', lw=1.3, ls='--', label=f'Cutoff ({MAX_RA_MOHM:.0f} MOhm)')
    ax_pair.set_xticks([0, 0.72, 1.4, 2.12])
    ax_pair.set_xticklabels(['WT\nTTX', 'WT\nQuin', 'I80T/+\nTTX', 'I80T/+\nQuin'], fontsize=9)
    ax_pair.set_xlim(-0.25, 2.75)
    ax_pair.set_ylabel('Mean ramp Ra (M$\Omega$)')
    ax_pair.set_title('C. Paired Mean Ra (TTX -> TTX + Quin)', fontsize=11)
    ax_pair.legend(frameon=False, fontsize=8, loc='upper left')

    # Panel D: Algorithmic Cutoff -- % Change in Ra (passes if |% dRa| <= 35% OR |dRa| <= 12 MOhm)
    ordered = cells_df.sort_values(['Genotype', 'Pct_dRa'], ascending=[False, True]).reset_index(drop=True)
    ax_dra.axhspan(-MAX_PCT_RA_CHANGE, MAX_PCT_RA_CHANGE, color='#e8f5e9', alpha=0.55, zorder=0,
                   label=f'Primary band (+/-{MAX_PCT_RA_CHANGE:.0f}%)')
    ax_dra.axhline(MAX_PCT_RA_CHANGE, color='#b22222', lw=1.2, ls='--')
    ax_dra.axhline(-MAX_PCT_RA_CHANGE, color='#b22222', lw=1.2, ls='--')
    ax_dra.axhline(0, color='#999999', lw=0.8, ls=':')
    for xi, cr in ordered.iterrows():
        ok = cr['QC_Pass']
        col = GENO_COLORS_R7[cr['Genotype']] if ok else '#444444'
        ax_dra.scatter(xi, cr['Pct_dRa'], color=col, marker='o' if ok else 'X', s=52 if ok else 64, zorder=3)
        if abs(cr['Pct_dRa']) > MAX_PCT_RA_CHANGE and cr['Abs_dRa_MOhm'] > MAX_ABS_DRA_MOHM:
            dy = -5.5 if cr['Pct_dRa'] < 0 else 4.0
            ax_dra.text(xi, cr['Pct_dRa'] + dy, f"{cr['Pct_dRa']:+.1f}%", fontsize=7.2,
                        ha='center', va='bottom' if dy > 0 else 'top', color='#b22222', fontweight='bold')
        elif abs(cr['Pct_dRa']) > MAX_PCT_RA_CHANGE and ok:
            dy = -7.0 if cr['Cell_ID'] == '20261118_c4' else 4.5
            ax_dra.text(xi, cr['Pct_dRa'] + dy, f"{cr['Pct_dRa']:+.1f}%\n({cr['Abs_dRa_MOhm']:.1f}M)",
                        fontsize=6.5, ha='center', va='bottom' if dy > 0 else 'top', color='#2e6f40')
    ax_dra.set_xticks(range(len(ordered)))
    ax_dra.set_xticklabels([c[4:] for c in ordered['Cell_ID']], rotation=65, ha='right', fontsize=6.6)
    ax_dra.set_ylim(-45, 108)
    ax_dra.set_ylabel('% change in Ra (Quin vs TTX)')
    ax_dra.set_title(f'D. Cutoff 1: |dRa| <= {MAX_PCT_RA_CHANGE:.0f}% or <= {MAX_ABS_DRA_MOHM:.0f} MOhm', fontsize=11)
    ax_dra.legend(frameon=False, fontsize=8, loc='upper left')

    # Panel E: Algorithmic Cutoff -- Minimum Input Resistance (all VC + CC sweeps)
    ordered_r = cells_df.sort_values('Min_Rin_Any_MOhm').reset_index(drop=True)
    ax_minr.axhspan(0, MIN_RIN_MOHM, color='#fdecea', alpha=0.75, zorder=0, label=f'Drop zone (<{MIN_RIN_MOHM:.0f} MOhm)')
    ax_minr.axhline(MIN_RIN_MOHM, color='#b22222', lw=1.4, ls='--')
    for xi, cr in ordered_r.iterrows():
        ok = cr['QC_Pass']
        col = GENO_COLORS_R7[cr['Genotype']] if ok else '#444444'
        ax_minr.scatter(xi, cr['Min_Rin_Any_MOhm'], color=col, marker='o' if ok else 'X', s=52 if ok else 64, zorder=3)
        if cr['Min_Rin_Any_MOhm'] < MIN_RIN_MOHM:
            ax_minr.text(xi, cr['Min_Rin_Any_MOhm'] - 2.5, f"{cr['Min_Rin_Any_MOhm']:.1f}",
                         fontsize=7.2, ha='center', va='top', color='#b22222', fontweight='bold')
    ax_minr.set_xticks(range(len(ordered_r)))
    ax_minr.set_xticklabels([c[4:] for c in ordered_r['Cell_ID']], rotation=65, ha='right', fontsize=7)
    ax_minr.set_ylim(28, max(145, ordered_r['Min_Rin_Any_MOhm'].max() + 12))
    ax_minr.set_ylabel('Minimum Rin across all sweeps (M$\Omega$)')
    ax_minr.set_title(f'E. Cutoff 2: Min Rin >= {MIN_RIN_MOHM:.0f} MOhm', fontsize=11)
    ax_minr.legend(frameon=False, fontsize=8, loc='upper left')

    # Panel F: Per-sweep Rin across ALL VC sweeps (showing mid-wash-in < 50 MOhm drops)
    ax_rin_tr.axhspan(0, MIN_RIN_MOHM, color='#fdecea', alpha=0.75, zorder=0)
    ax_rin_tr.axhline(MIN_RIN_MOHM, color='#b22222', lw=1.4, ls='--', label=f'Min Rin cutoff ({MIN_RIN_MOHM:.0f} MOhm)')
    low_offsets = {'20261112_c1': (0.00, -4.5), '20261112_c2': (-0.28, -5.5), '20261112_c3': (-0.12, -10.5)}
    for _, cr in cells_df.iterrows():
        cid, ok = cr['Cell_ID'], cr['QC_Pass']
        sub = sweeps_df[sweeps_df['Cell_ID'] == cid].sort_values('VC_Sweep_Order')
        xs = np.linspace(0, 1, len(sub)) if len(sub) > 1 else np.array([0.5])
        ys = sub['Rin_MOhm'].to_numpy()
        col = GENO_COLORS_R7[cr['Genotype']] if ok else '#555555'
        ax_rin_tr.plot(xs, ys, color=col, ls='-' if ok else '--', lw=1.2 if ok else 1.7,
                       alpha=0.55 if ok else 0.9, marker='.' if not ok else None, ms=5)
        if cr['Min_Rin_VC_MOhm'] < MIN_RIN_MOHM:
            idx_min = int(np.argmin(ys))
            dx, dy = low_offsets.get(cid, (0.0, -4.0))
            ax_rin_tr.annotate(f"{cid[4:]} ({ys[idx_min]:.1f})",
                               xy=(xs[idx_min], ys[idx_min]),
                               xytext=(np.clip(xs[idx_min] + dx, 0.05, 0.88), ys[idx_min] + dy),
                               fontsize=7.3, color='#b22222', fontweight='bold',
                               arrowprops=dict(arrowstyle='->', color='#b22222', lw=0.7))
    ax_rin_tr.set_xlabel('Normalized VC sweep progression (0 = start, 1 = end)')
    ax_rin_tr.set_ylabel('Per-sweep VC Rin (M$\Omega$)')
    ax_rin_tr.set_title('F. Per-sweep Rin across ALL VC traces', fontsize=11)
    ax_rin_tr.set_ylim(28, 165)
    ax_rin_tr.legend(frameon=False, fontsize=8, loc='upper right')

    # Panel G: Cutoff 3 -- Paired Condition-Mean Holding Current (I_hold at -70 mV)
    ymin_ih = min(-295.0, float(cells_df[['Ihold_TTX_pA', 'Ihold_Quin_pA']].min().min()) - 25.0)
    ymax_ih = max(85.0, float(cells_df[['Ihold_TTX_pA', 'Ihold_Quin_pA']].max().max()) + 60.0)
    ax_ih_pair.axhspan(ymin_ih, MIN_IHOLD_PA, color='#fdecea', alpha=0.75, zorder=0,
                       label=f'Drop zone (<{MIN_IHOLD_PA:.0f} pA)')
    ax_ih_pair.axhline(MIN_IHOLD_PA, color='#b22222', lw=1.4, ls='--',
                       label=f'Cutoff ({MIN_IHOLD_PA:.0f} pA)')
    ax_ih_pair.axhline(0, color='#999999', lw=0.8, ls=':')
    for gi, g in enumerate(GENOTYPES):
        sub = cells_df[cells_df['Genotype'] == g]
        x0, x1 = gi * 1.4, gi * 1.4 + 0.72
        drop_ih = []
        for _, cr in sub.iterrows():
            ok = cr['QC_Pass']
            col = GENO_COLORS_R7[g] if ok else '#555555'
            ax_ih_pair.plot([x0, x1], [cr['Ihold_TTX_pA'], cr['Ihold_Quin_pA']],
                            color=col, ls='-' if ok else '--', lw=1.4 if ok else 1.7,
                            marker='o' if ok else 'X', ms=5, alpha=0.8)
            if cr['Min_Sweep_Ihold_pA'] < MIN_IHOLD_PA:
                drop_ih.append((x1, cr['Ihold_Quin_pA'],
                                f"{cr['Cell_ID'][4:]} (min {cr['Min_Sweep_Ihold_pA']:.0f})"))
        if drop_ih:
            y_targets = _stagger_y([d[1] for d in drop_ih], min_gap=20.0)
            for (xp, yp, lbl), y_txt in zip(drop_ih, y_targets):
                ax_ih_pair.annotate(lbl, xy=(xp, yp), xytext=(xp + 0.08, y_txt),
                                    fontsize=7.2, va='center', color='#b22222', fontweight='bold',
                                    arrowprops=dict(arrowstyle='-', color='#b22222', lw=0.6))
    ax_ih_pair.set_xticks([0, 0.72, 1.4, 2.12])
    ax_ih_pair.set_xticklabels(['WT\nTTX', 'WT\nQuin', 'I80T/+\nTTX', 'I80T/+\nQuin'], fontsize=9)
    ax_ih_pair.set_xlim(-0.25, 2.85)
    ax_ih_pair.set_ylim(ymin_ih, ymax_ih)
    ax_ih_pair.set_ylabel('Mean ramp I_hold at -70 mV (pA)')
    ax_ih_pair.set_title(f'G. Cutoff 3: Per-sweep I_hold >= {MIN_IHOLD_PA:.0f} pA (means)', fontsize=11)
    ax_ih_pair.legend(frameon=False, fontsize=8, loc='upper left')

    # Panel H: Per-sweep Holding Current across VC ramp sweeps (TTX 1-5 | TTX + Quin 6-10)
    ymin_ht = min(-375.0, float(ramps['I_hold_pA'].min()) - 25.0)
    ymax_ht = max(85.0, float(ramps['I_hold_pA'].max()) + 55.0)
    ax_ih_tr.axhspan(ymin_ht, MIN_IHOLD_PA, color='#fdecea', alpha=0.75, zorder=0)
    ax_ih_tr.axvspan(0.5, 5.5, color='#f3f6fa', alpha=0.7, zorder=0)
    ax_ih_tr.axvline(5.5, color='#666666', lw=1.0, ls=':')
    ax_ih_tr.axhline(MIN_IHOLD_PA, color='#b22222', lw=1.4, ls='--',
                     label=f'Per-sweep I_hold cutoff ({MIN_IHOLD_PA:.0f} pA)')
    ax_ih_tr.axhline(0, color='#999999', lw=0.8, ls=':')
    drop_ih_tr = []
    for _, cr in cells_df.iterrows():
        cid, ok = cr['Cell_ID'], cr['QC_Pass']
        sub = ramps[ramps['Cell_ID'] == cid].sort_values('VC_Sweep_Order')
        ttx_s = sub[sub['Condition'] == TTX_LABEL]
        quin_s = sub[sub['Condition'] == QUIN_LABEL]
        xs = np.concatenate([np.arange(1, len(ttx_s) + 1), np.arange(6, 6 + len(quin_s))])
        ys = np.concatenate([ttx_s['I_hold_pA'].to_numpy(), quin_s['I_hold_pA'].to_numpy()])
        col = GENO_COLORS_R7[cr['Genotype']] if ok else '#555555'
        ax_ih_tr.plot(xs, ys, marker='o' if ok else 'x', ms=3.8 if ok else 5.0,
                      color=col, ls='-' if ok else '--', lw=1.3 if ok else 1.7,
                      alpha=0.72 if ok else 0.9)
        if cr['Min_Sweep_Ihold_pA'] < MIN_IHOLD_PA:
            drop_ih_tr.append((xs[-1], ys[-1], f"{cid[4:]} (min {cr['Min_Sweep_Ihold_pA']:.0f})"))
    if drop_ih_tr:
        y_targets = _stagger_y([d[1] for d in drop_ih_tr], min_gap=24.0)
        for (x_end, y_end, txt), y_txt in zip(drop_ih_tr, y_targets):
            ax_ih_tr.annotate(txt, xy=(x_end, y_end), xytext=(x_end + 0.35, y_txt),
                              fontsize=7.2, color='#b22222', fontweight='bold', va='center',
                              arrowprops=dict(arrowstyle='-', color='#b22222', lw=0.6))
    ax_ih_tr.set_xlim(0.5, 14.3)
    ax_ih_tr.set_ylim(ymin_ht, ymax_ht)
    ax_ih_tr.set_xticks([3, 8]); ax_ih_tr.set_xticklabels(['TTX Ramps (1-5)', 'TTX + Quin Ramps (6-10)'])
    ax_ih_tr.set_ylabel('Per-sweep ramp I_hold at -70 mV (pA)')
    ax_ih_tr.set_title('H. Per-sweep I_hold across VC ramps', fontsize=11)
    ax_ih_tr.legend(frameon=False, fontsize=8, loc='upper left')

    for ax in axes.ravel():
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.suptitle('Figure R7 Algorithmic Quality Control: Access Resistance (Ra), Input Resistance (Rin), & Holding Current (I_hold)', fontsize=13.5)
    fig.tight_layout()
    save_fig_r7(fig, 'R7_VC_Access_and_Input_Resistance_QC')
    plt.show()


def load_ramp_sweeps(path):
    # VC ramp sweeps of one cell, split by the 'condition' in stimulus_metadata_dict.
    # In voltage clamp 'sweep' is the command voltage and 'stim_record' the recorded current (nA).
    df = pd.read_pickle(path)
    cond = df['stimulus_metadata_dict'].apply(lambda d: d.get('condition', '') if isinstance(d, dict) else '')
    is_ramp = df['sweep'].apply(lambda v: np.nanmax(np.asarray(v, dtype=float)) > 50)   # drops sweeps held at -70 mV
    keep = cond.isin([TTX_LABEL, QUIN_LABEL]) & (df['clamp_mode'] == 'VC') & is_ramp
    stack = lambda s: np.vstack([np.asarray(x, dtype=float) for x in s])                  # noqa: E731
    return {'dt': float(df.loc[keep, 'dt'].iloc[0]),
            'V': stack(df.loc[keep, 'sweep']).mean(axis=0),
            'I': {c: stack(df.loc[keep & (cond == c), 'stim_record']) for c in (TTX_LABEL, QUIN_LABEL)}}


def sem_arr(a):
    return a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])


def analyze_ramps(baseline_subtract):
    # Returns (ramp dict, per-cell table, long I-V table). If baseline_subtract, each cell's pre-drug (TTX)
    # holding current at -70 mV is subtracted from BOTH TTX and TTX + Quinidine (same for every cell).
    ramp, cell_rows, iv_rows = {}, [], []
    for cell, (geno, d) in RAMP_DATA.items():
        bl = slice(int(round(BASELINE_WINDOW_MS[0] / d['dt'])), int(round(BASELINE_WINDOW_MS[1] / d['dt'])))
        ttx, quin = d['I'][TTX_LABEL].mean(axis=0), d['I'][QUIN_LABEL].mean(axis=0)
        hold_ttx, hold_quin = float(ttx[bl].mean()), float(quin[bl].mean())
        if baseline_subtract:
            ttx, quin = ttx - hold_ttx, quin - hold_ttx
        start = np.where(d['V'] >= d['V'].max() - 1.0)[0][-1]          # last sample of the +100 mV plateau
        win = slice(start, start + int(np.argmin(d['V'][start:])) + 1)  # ... down to the lowest voltage
        v, ttx, quin = d['V'][win], ttx[win], quin[win]
        diff = ttx - quin
        at = lambda y, pv: float(y[np.abs(v - pv) <= WINDOW_MV].mean())   # noqa: E731
        ttx_top = at(ttx, 100)
        ramp[cell] = {'genotype': geno, 'v': v, 'ttx': ttx, 'quin': quin, 'diff': diff, 'ttx_at_top': ttx_top}

        animal = cell.split('_c')[0]
        out = (v >= 0) & (v <= 100)
        row = {'Cell_ID': cell, 'Animal': animal, 'Genotype': geno,
               'Hold_TTX_nA': hold_ttx, 'Hold_Quin_nA': hold_quin, 'Hold_Shift_nA': hold_quin - hold_ttx,
               'Outward_Slope_Conductance_0_to_100_nS': 1000 * np.polyfit(v[out], diff[out], 1)[0]}
        # Slope conductance (nS) from a linear fit of I vs V between -100 and -80 mV. Insensitive to any constant
        # current offset (holding-current drift) and to small voltage-clamp errors, unlike a single-point value.
        hyp = (v >= HYP_SLOPE_MV[0]) & (v <= HYP_SLOPE_MV[1])
        row.update({'TTX_Slope_G_m100_to_m80_nS': 1000 * np.polyfit(v[hyp], ttx[hyp], 1)[0],
                    'Quin_Slope_G_m100_to_m80_nS': 1000 * np.polyfit(v[hyp], quin[hyp], 1)[0],
                    'Quin_Sens_Slope_G_m100_to_m80_nS': 1000 * np.polyfit(v[hyp], diff[hyp], 1)[0]})
        # Voltage axis for the slope conductance and the quinidine-sensitive I-V. With both corrections OFF (paper
        # default) this is simply the command voltage. If switched on: Vm = Vcmd - LJP - I * Ra (nA x MOhm = mV),
        # per condition with that condition's mean test-pulse Ra (steady-state series-resistance correction,
        # equivalent to Gm = 1 / (1/G_measured - Ra)); the LJP only shifts the axis and does not change slopes.
        _ra = qc_cells_df.set_index('Cell_ID').loc[cell]
        ra_t = float(_ra['Ra_TTX_MOhm']) if APPLY_RA_CORRECTION else 0.0
        ra_q = float(_ra['Ra_Quin_MOhm']) if APPLY_RA_CORRECTION else 0.0
        ljp = LJP_MV if APPLY_LJP_CORRECTION else 0.0
        _nk = max(1, int(round(VM_SMOOTH_MS / d['dt'])))
        _smooth = lambda y: np.convolve(np.pad(y, _nk, mode='edge'), np.ones(_nk) / _nk, mode='same')[_nk:-_nk]   # noqa: E731
        vm_t, vm_q = v - ljp - _smooth(ttx) * ra_t, v - ljp - _smooth(quin) * ra_q
        g_t_corr = 1000 * np.polyfit(vm_t[hyp], ttx[hyp], 1)[0]
        g_q_corr = 1000 * np.polyfit(vm_q[hyp], quin[hyp], 1)[0]
        # Slope conductance used in the paper figure (uncorrected unless a correction switch above is on)
        row.update({'TTX_G_hyp_nS': g_t_corr, 'Quin_G_hyp_nS': g_q_corr, 'Quin_Sens_G_hyp_nS': g_t_corr - g_q_corr,
                    'Vm_window_lo_mV': float(min(vm_t[hyp].min(), vm_q[hyp].min())),
                    'Vm_window_hi_mV': float(max(vm_t[hyp].max(), vm_q[hyp].max()))})
        # Quinidine-sensitive I-V: TTX and TTX + Quin are each placed on a common voltage grid before subtracting
        # (with the Ra correction on, this compares the two currents at the same actual Vm).
        sub = v <= VM_CORR_MAX_CMD_MV
        def _on_vm_grid(vm, y):
            x, yy = vm[sub], y[sub]
            if APPLY_RA_CORRECTION and np.any(np.diff(x) > 0.5):   # corrected Vm must stay monotonic on the descent
                print(f'WARNING {cell}: corrected Vm is not monotonic on the descending ramp')
            o = np.argsort(x)
            return np.interp(VM_GRID, x[o], yy[o], left=np.nan, right=np.nan)
        diff_vm = _on_vm_grid(vm_t, ttx) - _on_vm_grid(vm_q, quin)
        # Reversal of the quinidine-sensitive current on this voltage axis (last upward zero crossing, 5-mV smoothing)
        _k = 10
        _sm = np.convolve(np.nan_to_num(diff_vm), np.ones(_k) / _k, mode='same')
        _ok = ~np.isnan(diff_vm)
        _ok[:_k] = False; _ok[-_k:] = False
        _x = np.where((np.diff(np.sign(_sm)) > 0) & _ok[:-1] & _ok[1:])[0]
        row['Quin_Sens_Erev_Vm_mV'] = float(VM_GRID[_x[-1]]) if len(_x) else np.nan
        ramp[cell]['diff_vm'] = diff_vm
        # PRIMARY: GHK permeability of the quinidine-sensitive current (command V by default;
        # follows the corrected voltage grid if APPLY_LJP_CORRECTION or APPLY_RA_CORRECTION is toggled on)
        if APPLY_LJP_CORRECTION or APPLY_RA_CORRECTION:
            ghk_shift = 0.0 if APPLY_LJP_CORRECTION else GHK_V_SHIFT_MV
            gw_vm = (VM_GRID >= GHK_WINDOW_MV[0] - ljp) & (VM_GRID <= GHK_WINDOW_MV[1] - ljp) & ~np.isnan(diff_vm)
            p_k, c_k, r2_k, r2_lin = fit_ghk(VM_GRID[gw_vm], diff_vm[gw_vm], v_shift_mv=ghk_shift)
            _vfit = np.arange(GHK_WINDOW_MV[0] - ljp, GHK_WINDOW_MV[1] - ljp + 0.5, 0.5)
            ramp[cell]['ghk_fit'] = (_vfit, p_k * 1e-18 * ghk_k_per_permeability(_vfit - ghk_shift) * 1e9 + c_k)
            sw_vm = (VM_GRID >= SEC_I_WINDOW_MV[0] - ljp) & (VM_GRID <= SEC_I_WINDOW_MV[1] - ljp) & ~np.isnan(diff_vm)
            sec_i_pa = 1000 * float(np.nanmean(diff_vm[sw_vm]))
        else:
            gw = (v >= GHK_WINDOW_MV[0]) & (v <= GHK_WINDOW_MV[1])
            p_k, c_k, r2_k, r2_lin = fit_ghk(v[gw], diff[gw], v_shift_mv=GHK_V_SHIFT_MV)
            _vfit = np.arange(GHK_WINDOW_MV[0], GHK_WINDOW_MV[1] + 0.5, 0.5)
            ramp[cell]['ghk_fit'] = (_vfit, p_k * 1e-18 * ghk_k_per_permeability(_vfit - GHK_V_SHIFT_MV) * 1e9 + c_k)
            sw = (v >= SEC_I_WINDOW_MV[0]) & (v <= SEC_I_WINDOW_MV[1])
            sec_i_pa = 1000 * float(diff[sw].mean())
        row.update({'GHK_P_K_1e12_cm3_s': p_k, 'GHK_offset_nA': c_k, 'GHK_R2': r2_k, 'Ohmic_R2': r2_lin,
                    'Quin_Sens_I_m70_m50_pA': sec_i_pa})
        for pv, tag in ((-100, 'm100'), (-50, 'm50'), (100, 'p100')):
            t, q = at(ttx, pv), at(quin, pv)
            row.update({f'TTX_I_{tag}_nA': t, f'Quin_I_{tag}_nA': q,
                        f'Quin_Sens_I_{tag}_nA': t - q, f'Quin_Sens_I_{tag}_pA': 1000 * (t - q),
                        f'Pct_Block_{tag}': 100 * (t - q) / t})
        cell_rows.append(row)
        for pv in PROBE_VOLTAGES:
            t, q = at(ttx, pv), at(quin, pv)
            iv_rows.append({'Cell_ID': cell, 'Animal': animal, 'Genotype': geno, 'Voltage_mV': pv,
                            'TTX_I_nA': t, 'Quin_I_nA': q, 'Quin_Sensitive_I_nA': t - q,
                            'Norm_Quin_Sensitive_Pct_of_TTX100': 100 * (t - q) / ttx_top,
                            'Pct_Block': 100 * (t - q) / t})
    return ramp, pd.DataFrame(cell_rows), pd.DataFrame(iv_rows)


def run_r_stats(metrics, iv_long, tag=''):
    # Export the tables and run R_scripts/Figure_R7_Quinidine_VC_Stats.R (E/I-style lmer + FDR pipeline).
    metrics.to_csv(os.path.join(OUT_DIR_R7, f'Quinidine_VC_Cell_Summary{tag}.csv'), index=False)
    iv_long.to_csv(os.path.join(OUT_DIR_R7, f'Quinidine_VC_IV_Long{tag}.csv'), index=False)
    res = subprocess.run([RSCRIPT_BIN, R_SCRIPT_R7, tag], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f'{R_SCRIPT_R7} failed:\n{res.stdout}\n{res.stderr}')
    lme = pd.read_csv(os.path.join(OUT_DIR_R7, f'R7_Quinidine_VC_All_Stats_ANOVA{tag}.csv'))
    markers = pd.read_csv(os.path.join(OUT_DIR_R7, f'R7_Quinidine_VC_Significance_Markers{tag}.csv'))
    fdr = pd.read_csv(os.path.join(OUT_DIR_R7, f'R7_Quinidine_VC_All_Stats_FDR_Corrected{tag}.csv'))
    ep = pd.read_csv(os.path.join(OUT_DIR_R7, f'R7_Quinidine_VC_Endpoint_Stats{tag}.csv'))
    print(f'=== LME ANOVA ({R_SCRIPT_R7}: Y ~ Genotype + Genotype * Voltage_Factor + (1 | Animal/Subject)) ===')
    cols_lme = ['Analysis', 'Pathway', 'Comparison', 'Effect', 'NumDF', 'DenDF', 'F_value', 'P_Value', 'Significant']
    display(lme[cols_lme].round({'NumDF': 1, 'DenDF': 1, 'F_value': 3, 'P_Value': 4}))
    print(f'\n=== Significance Markers (# = main effect, ! = interaction without FDR survivor, * = FDR < 0.05) ===')
    display(markers.round({'Main_Effect_p': 4, 'Interaction_p': 4}))
    if len(fdr):
        print(f'\n=== Post-Hoc Pairwise Contrasts with Within-Group BH FDR ({R_SCRIPT_R7}) ===')
        display(fdr[['Analysis', 'Comparison', 'Level', 'estimate', 'SE', 'df', 't_ratio',
                     'p_value_uncorrected', 'Significant_Uncorrected', 'p_value_FDR', 'Significant_FDR']]
                .round({'estimate': 3, 'SE': 3, 'df': 1, 't_ratio': 3, 'p_value_uncorrected': 4, 'p_value_FDR': 4}))
    print(f'\n=== Endpoint Statistics ({R_SCRIPT_R7}) ===')
    display(ep[['Measure', 'Comparison', 'Test', 'n', 'Mean_SEM_Summary', 'p_value', 'Significance']]
            .round({'p_value': 4}))
    return lme, ep


def _grid(y, v):
    o = np.argsort(v)
    return np.interp(V_GRID, v[o], y[o])


def _mean_sem(ax, arr, color, **kw):
    m, s = arr.mean(axis=0), sem_arr(arr)   # NaN wherever any cell is NaN
    ax.plot(V_GRID, m, color=color, **kw)
    ax.fill_between(V_GRID, m - s, m + s, color=color, alpha=0.2, lw=0)


def plot_iv(ramp, metrics, title, fig_name):
    fig, axes = plt.subplots(1, 5, figsize=(22.5, 4.4))
    for g in GENOTYPES:
        cells = [r for r in ramp.values() if r['genotype'] == g]
        color, n = GENO_COLORS_R7[g], len(cells)
        ttx = np.vstack([_grid(r['ttx'], r['v']) for r in cells])
        quin = np.vstack([_grid(r['quin'], r['v']) for r in cells])
        diff = ttx - quin
        pct_of_top = 100 * diff / np.array([r['ttx_at_top'] for r in cells])[:, None]
        # Exact bar-plot formula at every V: 100 * (TTX(V) - Quin(V)) / TTX(V), masking the E_rev zero-crossing
        ttx_safe = np.where((np.abs(ttx) >= 0.08) & ((V_GRID <= -80) | (V_GRID >= -45)), ttx, np.nan)
        pct_block_v = 100 * diff / ttx_safe

        _mean_sem(axes[0], ttx, color, lw=2, label=f'{g} TTX (n={n})')
        _mean_sem(axes[0], quin, color, lw=2, ls='--', label=f'{g} TTX + Quin (n={n})')
        _mean_sem(axes[1], diff, color, lw=2.5, label=f'{g} (n={n})')
        _mean_sem(axes[2], diff, color, lw=2.5, label=f'{g} (n={n})')
        _mean_sem(axes[3], pct_of_top, color, lw=2.5, label=f'{g} (n={n})')
        _mean_sem(axes[4], pct_block_v, color, lw=2.5, label=f'{g} (n={n})')

    axes[0].set_title('A. TTX vs TTX + Quinidine'); axes[0].set_ylabel(f'Current ({CURRENT_UNIT})')
    axes[1].set_title('B. Quinidine-sensitive current'); axes[1].set_ylabel(f'TTX - (TTX + Quin) ({CURRENT_UNIT})')
    axes[2].set_title('C. Quinidine-sensitive current (zoomed)'); axes[2].set_ylabel(f'TTX - (TTX + Quin) ({CURRENT_UNIT})')
    axes[2].set_xlim(*ZOOM_X); axes[2].set_ylim(*ZOOM_Y)
    axes[3].set_title("D. Normalised to TTX I at +100 mV"); axes[3].set_ylabel('100 * (TTX - Quin) / TTX(+100 mV) (%)')
    axes[4].set_title('E. % Block at each V: (TTX - Quin) / TTX(V)'); axes[4].set_ylabel('% block by quinidine\n100 * (TTX(V) - Quin(V)) / TTX(V)')
    axes[4].axvspan(-80, -45, color='#eeeeee', zorder=0, label='E_rev zero-crossing masked')
    axes[4].set_ylim(-15, 40)
    for ax in axes:
        ax.axhline(0, color='#999999', lw=0.8, ls='--')
        ax.set_xlabel('Voltage (mV)')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc='upper left')
    axes[1].legend(frameon=False, fontsize=9, loc='upper left')
    axes[2].legend(frameon=False, fontsize=9, loc='upper left')
    axes[4].legend(frameon=False, fontsize=8, loc='upper left')
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    save_fig_r7(fig, fig_name)
    plt.show()


def plot_paired_voltage_panel(ax, metrics, tag, title):
    """Paired before (TTX) vs after (TTX + Quinidine) current (pA) at one command voltage for WT & I80T/+."""
    t_col, q_col = f'TTX_I_{tag}_nA', f'Quin_I_{tag}_nA'
    rng = np.random.default_rng(1)
    bar_w = 0.36
    xt, xl = [], []
    all_vals = []
    for gi, g in enumerate(GENOTYPES):
        sub = metrics[metrics['Genotype'] == g]
        vt = 1000.0 * sub[t_col].dropna().to_numpy()
        vq = 1000.0 * sub[q_col].dropna().to_numpy()
        all_vals.extend(vt); all_vals.extend(vq)
        color = GENO_COLORS_R7[g]
        x0, x1 = gi * 1.45 - bar_w / 2 - 0.03, gi * 1.45 + bar_w / 2 + 0.03
        for x, v, alpha in ((x0, vt, 0.30), (x1, vq, 0.72)):
            m, s = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            ax.bar(x, m, width=bar_w, color=color, alpha=alpha, edgecolor=color, lw=1.2)
            ax.errorbar(x, m, yerr=s, color=color, capsize=3.5, lw=1.4)
            ax.scatter(x + rng.uniform(-0.04, 0.04, len(v)), v, s=26, color=color,
                       edgecolor='white', lw=0.5, zorder=3)
        for a_, b_ in zip(vt, vq):
            ax.plot([x0, x1], [a_, b_], color='#888888', lw=0.75, alpha=0.65, zorder=2)
        xt += [x0, x1]; xl += ['TTX', '+Quin']
        ax.text(gi * 1.45, -0.15, f'{g} (n={len(vt)})', transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=8.5, fontweight='bold', color=color)
    ax.axhline(0, color='#999999', lw=0.8, ls='--')
    lo, hi = min(0.0, min(all_vals)), max(0.0, max(all_vals))
    span = hi - lo
    if hi > abs(lo):  # positive outward currents (e.g. -50 mV)
        ax.set_ylim(lo - 0.06 * span, hi + 0.28 * span)
        y_sig = hi + 0.09 * span
    else:             # negative inward currents (e.g. -100 mV)
        ax.set_ylim(lo - 0.25 * span, hi + 0.20 * span)
        y_sig = hi + 0.06 * span
    for gi, g in enumerate(GENOTYPES):
        sub = metrics[metrics['Genotype'] == g]
        vt, vq = 1000.0 * sub[t_col].dropna().to_numpy(), 1000.0 * sub[q_col].dropna().to_numpy()
        _, p_pair = stats.wilcoxon(vt, vq)
        x0, x1 = gi * 1.45 - bar_w / 2 - 0.03, gi * 1.45 + bar_w / 2 + 0.03
        draw_significance(ax, x0, x1, p_pair, y_sig, bracket=True)
    ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=8)
    ax.set_ylabel('Current (pA)')
    ax.set_title(title, fontsize=11)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)


def plot_pct_inhib_two_voltages(ax, metrics, title='% inhibition (-100 & -50 mV)'):
    """Grouped WT vs I80T/+ % inhibition at -100 mV and -50 mV in one clean panel."""
    rng = np.random.default_rng(0)
    bar_w = 0.34
    v_specs = [('Pct_Block_m100', '-100 mV', 0.0), ('Pct_Block_m50', '-50 mV', 1.25)]
    tops_by_v = {}
    all_vals = []
    for col, vlbl, xc in v_specs:
        tops = {}
        for gi, g in enumerate(GENOTYPES):
            vals = metrics.loc[metrics['Genotype'] == g, col].dropna().to_numpy()
            all_vals.extend(vals)
            x = xc + (-bar_w / 2 - 0.03 if gi == 0 else bar_w / 2 + 0.03)
            color, m, s = GENO_COLORS_R7[g], vals.mean(), vals.std(ddof=1) / np.sqrt(len(vals))
            lbl = f'{g} (n={len(vals)})' if vlbl == '-100 mV' else None
            ax.bar(x, m, width=bar_w, color=color, alpha=0.35, edgecolor=color, lw=1.2, label=lbl)
            ax.errorbar(x, m, yerr=s, color=color, capsize=3.5, lw=1.4)
            ax.scatter(x + rng.uniform(-0.07, 0.07, len(vals)), vals, s=30, color=color,
                       edgecolor='white', lw=0.5, zorder=3)
            tops[g] = max(vals.max(), m + s)
        tops_by_v[col] = (xc, tops)
    ax.axhline(0, color='#999999', lw=0.8, ls='--')
    lo, hi = min(all_vals), max(all_vals)
    span = hi - lo
    ax.set_ylim(lo - 0.08 * span, hi + 0.30 * span)
    for col, vlbl, xc in v_specs:
        tops = tops_by_v[col][1]
        for gi, g in enumerate(GENOTYPES):
            vals = metrics.loc[metrics['Genotype'] == g, col].dropna().to_numpy()
            x = xc + (-bar_w / 2 - 0.03 if gi == 0 else bar_w / 2 + 0.03)
            _, p0 = stats.wilcoxon(vals)
            draw_significance(ax, x, x, p0, tops[g] + 0.03 * span, bracket=False)
        wt_v = metrics.loc[metrics['Genotype'] == 'WT', col].dropna().to_numpy()
        mu_v = metrics.loc[metrics['Genotype'] == 'I80T/+', col].dropna().to_numpy()
        _, p_mw = stats.mannwhitneyu(wt_v, mu_v, method='exact')
        x0, x1 = xc - bar_w / 2 - 0.03, xc + bar_w / 2 + 0.03
        y_br = max(tops.values()) + 0.14 * span
        if p_mw < 0.05:
            draw_significance(ax, x0, x1, p_mw, y_br, bracket=True)
        elif p_mw < 0.10:
            ax.plot([x0, x0, x1, x1], [y_br - 0.015 * span, y_br, y_br, y_br - 0.015 * span], color='#555555', lw=0.9)
            ax.text((x0 + x1) / 2, y_br + 0.015 * span, f'p={p_mw:.3f}', ha='center', va='bottom', fontsize=7.5, color='#444444')
    ax.set_xticks([0.0, 1.25])
    ax.set_xticklabels(['-100 mV', '-50 mV'], fontsize=9.5)
    ax.set_ylabel('% inhibition by quinidine\n100 $\\times$ (TTX $-$ Quin) / TTX')
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc='lower left')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)


def plot_before_after_voltages(metrics, title, fig_name):
    """1x3 companion figure: paired current before/after quinidine at -100 mV & -50 mV, plus % inhibition."""
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.4))
    plot_paired_voltage_panel(axes[0], metrics, 'm100', 'A. Current at -100 mV')
    plot_paired_voltage_panel(axes[1], metrics, 'm50', 'B. Current at -50 mV')
    plot_pct_inhib_two_voltages(axes[2], metrics, 'C. % inhibition (-100 & -50 mV)')
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    save_fig_r7(fig, fig_name)
    plt.show()


def plot_endpoints(metrics, ep_stats, title, fig_name):
    p_of = lambda measure, comp: float(ep_stats.loc[(ep_stats['Measure'] == measure)      # noqa: E731
                                                    & (ep_stats['Comparison'] == comp), 'p_value'].iloc[0])
    fig, axes = plt.subplots(1, len(ENDPOINTS), figsize=(3.4 * len(ENDPOINTS), 4.4))
    rng = np.random.default_rng(0)
    for ax, (col, measure, ptitle, ylabel) in zip(axes, ENDPOINTS):
        tops = {}
        for xi, g in enumerate(GENOTYPES):
            vals = metrics.loc[metrics['Genotype'] == g, col].dropna().to_numpy()
            color, m, s = GENO_COLORS_R7[g], vals.mean(), vals.std(ddof=1) / np.sqrt(len(vals))
            ax.bar(xi, m, width=0.6, color=color, alpha=0.35, edgecolor=color, lw=1.2)
            ax.errorbar(xi, m, yerr=s, color=color, capsize=4, lw=1.5)
            ax.scatter(xi + rng.uniform(-0.12, 0.12, len(vals)), vals, s=36, color=color,
                       edgecolor='white', lw=0.6, zorder=3)
            tops[g] = max(vals.max(), m + s)
        ax.axhline(0, color='#999999', lw=0.8, ls='--')
        lo, hi = ax.get_ylim(); span = hi - lo
        ax.set_ylim(lo, max(hi, max(tops.values()) + 0.25 * span))
        for xi, g in enumerate(GENOTYPES):
            draw_significance(ax, xi, xi, p_of(measure, f'{g} vs 0'), tops[g] + 0.03 * span, bracket=False)
        draw_significance(ax, 0, 1, p_of(measure, 'WT vs I80T/+'), max(tops.values()) + 0.13 * span, bracket=True)
        ax.set_xticks(range(len(GENOTYPES)))
        ax.set_xticklabels([f'{g}\n(n={(metrics["Genotype"] == g).sum()})' for g in GENOTYPES])
        ax.set_ylabel(ylabel); ax.set_title(ptitle, fontsize=11)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    save_fig_r7(fig, fig_name)
    plt.show()


def load_cc_hyperpol_trace(cell_id, pulse_start_ms=50, pulse_dur_ms=100, win_ms=(20, 230)):
    """Mean baseline-subtracted voltage trace (dV, mV) and command (pA) for the -50 pA CC test pulse."""
    fname = dict(VC_CELL_FILES)[cell_id]
    df = pd.read_pickle(os.path.join(VC_PROCESSED_DIR, fname)).reset_index(drop=True)
    cond = df['stimulus_metadata_dict'].apply(lambda d: str(d.get('condition', '')).strip() if isinstance(d, dict) else '')
    quin_idx = np.where(cond == QUIN_LABEL)[0]
    first_quin = quin_idx.min() if len(quin_idx) else len(df)
    dt = float(df.loc[df['clamp_mode'] == 'CC', 'dt'].iloc[0])
    t = np.arange(len(df.loc[df['clamp_mode'] == 'CC', 'sweep'].iloc[0])) * dt
    b_mask = (t >= 5) & (t < pulse_start_ms - 5)
    w_mask = (t >= win_ms[0]) & (t <= win_ms[1])
    out = {'t_ms': t[w_mask] - pulse_start_ms}
    for target in (TTX_LABEL, QUIN_LABEL):
        sweeps, cmds = [], []
        for i, r in df.iterrows():
            if r['clamp_mode'] != 'CC':
                continue
            lbl = cond[i] or (TTX_LABEL if i < first_quin else QUIN_LABEL)
            if lbl == target:
                v = np.asarray(r['sweep'], dtype=float)
                c = np.asarray(r['stim_command'], dtype=float)
                sweeps.append(v - v[b_mask].mean())
                cmds.append(c - c[b_mask].mean())
        out[target] = np.vstack(sweeps).mean(axis=0)[w_mask]
        out['cmd_pA'] = np.vstack(cmds).mean(axis=0)[w_mask]
    return out


def plot_bar_scatter(ax, wt_vals, mut_vals, ylabel, title):
    rng = np.random.default_rng(0)
    vals_by_g = {'WT': np.asarray(wt_vals, dtype=float), 'I80T/+': np.asarray(mut_vals, dtype=float)}
    tops, p0_by_g = {}, {}
    for xi, g in enumerate(GENOTYPES):
        v = vals_by_g[g][~np.isnan(vals_by_g[g])]
        color, m, s = GENO_COLORS_R7[g], v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        ax.bar(xi, m, width=0.58, color=color, alpha=0.35, edgecolor=color, lw=1.2)
        ax.errorbar(xi, m, yerr=s, color=color, capsize=4, lw=1.5)
        ax.scatter(xi + rng.uniform(-0.11, 0.11, len(v)), v, s=36, color=color,
                   edgecolor='white', lw=0.6, zorder=3)
        tops[g] = max(v.max(), m + s)
        _, p0 = stats.wilcoxon(v)
        p0_by_g[g] = (xi, p0, tops[g])
    ax.axhline(0, color='#999999', lw=0.8, ls='--')
    lo, hi = ax.get_ylim(); span = hi - lo
    ax.set_ylim(lo, max(hi, max(tops.values()) + 0.26 * span))
    for g, (xi, p0, top_g) in p0_by_g.items():
        draw_significance(ax, xi, xi, p0, top_g + 0.03 * span, bracket=False)
    _, p_mwu = stats.mannwhitneyu(vals_by_g['WT'][~np.isnan(vals_by_g['WT'])],
                                  vals_by_g['I80T/+'][~np.isnan(vals_by_g['I80T/+'])],
                                  method='exact')
    draw_significance(ax, 0, 1, p_mwu, max(tops.values()) + 0.13 * span, bracket=True)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{g}\n(n={(~np.isnan(vals_by_g[g])).sum()})" for g in GENOTYPES])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)


def _draw_iv_panel(ax_iv, panel_title='A. Quinidine-sensitive K$^+$ current'):
    ax_ins = ax_iv.inset_axes([0.16, 0.56, 0.34, 0.34])
    erev_mean = {}
    for g in GENOTYPES:
        cells = [r for r in ramp_raw.values() if r['genotype'] == g]
        color, n = GENO_COLORS_R7[g], len(cells)
        dvm = np.vstack([r['diff_vm'] for r in cells])
        full = (~np.isnan(dvm)).sum(axis=0) >= np.ceil(0.75 * n)
        m = np.where(full, np.nanmean(dvm, axis=0), np.nan)
        s_ = np.where(full, np.nanstd(dvm, axis=0, ddof=1) / np.sqrt(n), np.nan)
        ax_iv.plot(VM_GRID, m, color=color, lw=2.4, label=f'{g} (n={n})')
        _ok = ~np.isnan(m)
        _up = np.where((np.diff(np.sign(np.where(_ok, m, 0))) > 0) & _ok[:-1] & _ok[1:])[0]
        erev_mean[g] = float(VM_GRID[_up[-1]]) if len(_up) else np.nan
        ax_iv.fill_between(VM_GRID, m - s_, m + s_, color=color, alpha=0.20, lw=0)
        diff = np.vstack([_grid(r['ttx'] - r['quin'], r['v']) for r in cells])
        _mean_sem(ax_ins, diff, color, lw=1.8)
    for xv in (-100, -50):
        ax_iv.axvline(xv, color='#777777', lw=1.0, ls=':', zorder=1)
    ax_iv.text(-98.5, -0.092, '-100 mV', fontsize=7.5, color='#555555', va='bottom', ha='left')
    ax_iv.text(-48.5, -0.092, '-50 mV', fontsize=7.5, color='#555555', va='bottom', ha='left')
    ax_iv.axhline(0, color='#999999', lw=0.8, ls='--')
    if APPLY_RA_CORRECTION:
        ax_iv.set_xlim(-110, -55)
    else:
        ax_iv.set_xlim((-110 if APPLY_LJP_CORRECTION else -102), 0); ax_iv.set_ylim(-0.10, 0.30)
    ax_iv.set_xlabel(V_AXIS_LABEL)
    ax_iv.set_ylabel(f'TTX - (TTX + Quin) ({CURRENT_UNIT})')
    ax_iv.set_title(panel_title, fontsize=11)
    ax_iv.legend(frameon=False, fontsize=8.5, loc='lower right')
    ax_iv.spines['top'].set_visible(False); ax_iv.spines['right'].set_visible(False)

    ax_ins.axhline(0, color='#999999', lw=0.6, ls='--')
    ax_ins.set_xlim(-100, 100)
    ax_ins.set_title('Full ramp (command V)', fontsize=7)
    ax_ins.tick_params(labelsize=7)
    ax_ins.set_xlabel('mV', fontsize=7, labelpad=1); ax_ins.set_ylabel(CURRENT_UNIT, fontsize=7, labelpad=1)
    ax_ins.spines['top'].set_visible(False); ax_ins.spines['right'].set_visible(False)
    return erev_mean


def _draw_example_traces(ax_tr, panel_title='D. Example hyperpolarizing steps (-50 pA)'):
    EX_WT_CELL, EX_MUT_CELL = '20261015_c4', '20261105_c2'
    tr_wt = load_cc_hyperpol_trace(EX_WT_CELL)
    tr_mut = load_cc_hyperpol_trace(EX_MUT_CELL)
    t_seg = tr_wt['t_ms']
    span_t = t_seg[-1] - t_seg[0] + 35
    for offset, g, cell_id, tr in [(0.0, 'WT', EX_WT_CELL, tr_wt), (span_t, 'I80T/+', EX_MUT_CELL, tr_mut)]:
        color = GENO_COLORS_R7[g]
        ax_tr.plot(t_seg + offset, tr[TTX_LABEL], color=color, lw=2.0, ls='-', label=f'{g} TTX')
        ax_tr.plot(t_seg + offset, tr[QUIN_LABEL], color=color, lw=2.0, ls='--', label=f'{g} TTX + Quin')
        ax_tr.plot([0 + offset, 100 + offset], [0.85, 0.85], color='#333333', lw=2.5)
        ax_tr.text(50 + offset, 1.05, '-50 pA (100 ms)', ha='center', va='bottom', fontsize=7.5, color='#333333')
        drin = float(rin_df.loc[rin_df['Cell'] == cell_id, 'Delta Rin (MOhm)'].iloc[0])
        ax_tr.text(50 + offset, -8.1, f'{g} ({cell_id})\n$\Delta R_{{in}} = {drin:+.1f}$ M$\Omega$',
                   ha='center', va='top', fontsize=8, fontweight='bold', color=color)
    ax_tr.axhline(0, color='#999999', lw=0.7, ls=':')
    ax_tr.set_ylim(-11.2, 2.2)
    ax_tr.set_xlabel('Time relative to step onset (ms)')
    ax_tr.set_ylabel('$\Delta V_m$ (mV)')
    ax_tr.set_title(panel_title, fontsize=11)
    ax_tr.set_xticks([0, 50, 100, 150, span_t + 0, span_t + 50, span_t + 100, span_t + 150])
    ax_tr.set_xticklabels(['0', '50', '100', '150', '0', '50', '100', '150'], fontsize=8)
    ax_tr.legend(frameon=False, fontsize=7.5, loc='lower center', ncol=2)
    ax_tr.spines['top'].set_visible(False); ax_tr.spines['right'].set_visible(False)


def run_quinidine_pipeline():
    """Run algorithmic QC + ramp analysis (R7) + current-clamp Rin (R8). Populates module globals."""
    global ENDPOINTS, PASS_SET, RAMP_DATA, RIN_CELLS, RIN_COND_LABELS, RIN_EXCLUDE_AR_DECLINE, RIN_PULSE_DUR_MS, RIN_PULSE_START_MS, RSCRIPT_BIN, VC_CELLS, _, _dropped_df, _ids, _mice, _vc_rin_df, c, cell, cid, col, fname, g, geno, iv_raw, lme_raw, metrics_raw, qc_cells_df, qc_sweeps_df, r, ramp_raw, rin_df, rin_sweeps, stats_raw, sub, v
    qc_sweeps_df, qc_cells_df = evaluate_vc_qc(VC_CELLS_ALL)
    qc_sweeps_df.to_csv(os.path.join(OUT_DIR_R7, 'Quinidine_VC_Sweep_QC.csv'), index=False)
    qc_cells_df.to_csv(os.path.join(OUT_DIR_R7, 'Quinidine_VC_Cell_QC.csv'), index=False)
    CC_PASS_SET = set(qc_cells_df.loc[qc_cells_df['QC_Pass'], 'Cell_ID'])
    PASS_SET = set(qc_cells_df.loc[qc_cells_df['QC_Pass_VC'], 'Cell_ID'])
    VC_CELLS = [c for c in VC_CELLS_ALL if c[0] in PASS_SET]
    RIN_CELLS = [c for c in VC_CELLS_ALL if c[0] in CC_PASS_SET]
    print(f'Algorithmic QC cutoffs: Vm_rest < {VM_REST_MAX_MV:.0f} mV, {MIN_RIN_MOHM:.0f} <= Rin <= {MAX_RIN_MOHM:.0f} MOhm, '
          f'dRin >= -{MAX_RIN_DROP_PCT:.0f}%, Ra <= {MAX_RA_MOHM:.0f} MOhm, Per-sweep I_hold >= {MIN_IHOLD_PA:.0f} pA; '
          f'VC ramps additionally require |dRa| <= {VC_MAX_PCT_RA_CHANGE:.0f}%')
    _dropped_df = qc_cells_df[~qc_cells_df['QC_Pass_VC']]
    print(f'Dropped from VC (n={len(_dropped_df)}):',
          {r['Cell_ID']: f"{r['Genotype']} ({r['Drop_Reasons']})" for _, r in _dropped_df.iterrows()})
    for g in GENOTYPES:
        _ids = [c[0] for c in VC_CELLS if c[1] == g]
        _mice = sorted({cid.split('_c')[0] for cid in _ids})
        print(f'Included VC {g} (n={len(_ids)} cells, {len(_mice)} mice): {_ids}')
    RIN_PULSE_START_MS = 50
    RIN_PULSE_DUR_MS = 100
    RIN_COND_LABELS = [TTX_LABEL, QUIN_LABEL]
    rin_sweeps, rin_df = compute_cc_rin_summary(RIN_CELLS)
    rin_df.to_csv(os.path.join(OUT_DIR_R7, 'Quinidine_CC_Rin_Summary.csv'), index=False)
    plot_vc_qc(qc_sweeps_df, qc_cells_df)
    RAMP_DATA = {cell: (geno, load_ramp_sweeps(os.path.join(VC_PROCESSED_DIR, fname))) for cell, geno, fname in VC_CELLS}
    RSCRIPT_BIN = '/Users/samgritz/opt/anaconda3/envs/rdev/bin/Rscript'
    if not os.path.exists(RSCRIPT_BIN):
        RSCRIPT_BIN = 'Rscript'
    ENDPOINTS = [  # (column in metrics, measure name in the R stats table, panel title, y label)
        # Main voltage-clamp readouts (-100 mV and -50 mV, uncorrected command voltage)
        ('Pct_Block_m100', '% block -100 mV', '% inhibition\n(-100 mV)', '% inhibition by quinidine\n100 * (TTX - Quin) / TTX'),
        ('Pct_Block_m50', '% block -50 mV', '% inhibition\n(-50 mV)', '% inhibition by quinidine\n100 * (TTX - Quin) / TTX'),
        ('Quin_Sens_I_m50_pA', 'Quin-sens. I -50 mV (pA)', 'Quin-sens. current\n(-50 mV)', 'TTX - (TTX + Quin) (pA)'),
        # Optional / secondary subthreshold summaries
        ('Quin_Sens_G_hyp_nS', 'Quin-sens. slope conductance -100 to -80 mV (nS)', 'Optional: slope G\n(-100 to -80 mV)',
         'Quinidine-sensitive slope\nconductance (nS)'),
        ('GHK_P_K_1e12_cm3_s', 'GHK K+ permeability (1e-12 cm3/s)', 'Optional: GHK fit\n(-100 to -50 mV)',
         'Quinidine-sensitive K$^+$\npermeability ($10^{-12}$ cm$^3$/s)'),
    ]
    ramp_raw, metrics_raw, iv_raw = analyze_ramps(baseline_subtract=False)
    lme_raw, stats_raw = run_r_stats(metrics_raw, iv_raw, tag='')
    plot_iv(ramp_raw, metrics_raw, 'Non-baseline subtracted', 'R7_Quinidine_IV')
    plot_before_after_voltages(metrics_raw, 'Quinidine effect at -100 mV and -50 mV (uncorrected command V)',
                               'R7_Quinidine_Before_After_m100_m50')
    plot_endpoints(metrics_raw, stats_raw, 'Non-baseline subtracted (main & optional endpoints)',
                   'R7_Quinidine_percent_block_and_current')
    RIN_EXCLUDE_AR_DECLINE = True
    print('CC Rin Cohort:', f'Base stability QC (WT n={sum(rin_df["Genotype"]=="WT")}, I80T/+ n={sum(rin_df["Genotype"]=="I80T/+")})')
    print('Test-pulse amplitudes used (pA):', sorted(rin_sweeps['Amp (pA)'].round(1).unique()))
    print('\nMean +/- SEM across cells (cells with both conditions are used for the paired delta)')
    for g in GENOTYPES:
        sub = rin_df[rin_df['Genotype'] == g]
        for col in ['Rin TTX (MOhm)', 'Rin TTX + Quinidine (MOhm)', 'Delta Rin (MOhm)', '% change']:
            v = sub[col].dropna()
            print(f'  {g:7s} {col:28s} n={len(v)}  {v.mean():8.2f} +/- {v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan:6.2f}')
    return metrics_raw

QUIN_CACHE_KEYS = ['ramp_raw', 'metrics_raw', 'iv_raw', 'rin_df', 'qc_cells_df', 'qc_sweeps_df', 'VC_CELLS', 'VC_CELLS_ALL']
QUIN_EXAMPLE_CELLS = ('20261015_c4', '20261105_c2')


def save_quinidine_cache(path=QUIN_CACHE_PATH):
    g = globals()
    cache = {k: g[k] for k in QUIN_CACHE_KEYS if k in g}
    cache['example_traces'] = {c: load_cc_hyperpol_trace(c) for c in QUIN_EXAMPLE_CELLS}
    with open(path, 'wb') as f:
        pickle.dump(cache, f)
    print(f'Saved quinidine cache -> {path}')


def load_quinidine_results(path=QUIN_CACHE_PATH, force=False):
    """Load cached quinidine results (fast). Runs the full pipeline once if cache is missing or force=True."""
    global load_cc_hyperpol_trace
    if force or not os.path.exists(path):
        run_quinidine_pipeline()
        save_quinidine_cache(path)
        return
    with open(path, 'rb') as f:
        cache = pickle.load(f)
    ex = cache.pop('example_traces', {})
    globals().update(cache)
    _orig = load_cc_hyperpol_trace

    def _cached(cell_id):
        return ex[cell_id] if cell_id in ex else _orig(cell_id)
    load_cc_hyperpol_trace = _cached
    print(f'Loaded quinidine cache: WT n={sum(r["genotype"]=="WT" for r in ramp_raw.values())}, '
          f'I80T/+ n={sum(r["genotype"]=="I80T/+" for r in ramp_raw.values())}')

# ==============================================================================================
# NEW FIGURE 3 — paper-style layout (matches generate_figures.py: 6.89-in width, 8-pt fonts,
# WT black / I80T/+ red, square bar axes, plot_bar_scatter, add_subplot_label, scale bars)
# ==============================================================================================
def _iv_mean_sem(cells, key, grid_fn):
    arr = np.vstack([grid_fn(r) for r in cells])
    n_ok = (~np.isnan(arr)).sum(axis=0)
    ok = n_ok >= np.ceil(0.75 * len(cells))
    m = np.where(ok, np.nanmean(arr, axis=0), np.nan)
    s = np.where(ok, np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.maximum(n_ok, 1)), np.nan)
    return m, s


def plot_figure_3_quinidine(save_name='Figure_3_Quinidine_K_Current_Rin'):
    """New Figure 3: quinidine-sensitive K+ current (% inhibition) and somatic input resistance (TTX vs TTX + 50 uM quinidine).
    A  I–V of the quinidine-sensitive current (−100 to 0 mV; inset full ramp)
    B  % inhibition at −100 and −50 mV (single value per cell: Pct_Block ~ Genotype + (1 | Animal))
    C  Example −50 pA steps (WT, I80T/+)   D  Paired somatic Rin   E  ΔRin"""
    setup_publication_style()
    fig = plt.figure(figsize=(6.89, 5.0))
    outer = fig.add_gridspec(2, 1, hspace=0.55, left=0.08, right=0.98, top=0.95, bottom=0.10)
    r1 = outer[0].subgridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.45)
    r2 = outer[1].subgridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.55)
    m = metrics_raw.copy()
    stats_rows = []

    # A — I–V
    ax = fig.add_subplot(r1[0]); panel_label(ax, 'A', x=-0.20)
    ins = ax.inset_axes([0.15, 0.56, 0.36, 0.36])
    for g in GENOS:
        cells = [r for r in ramp_raw.values() if r['genotype'] == g]
        mu, se = _iv_mean_sem(cells, 'diff_vm', lambda r: 1000.0 * np.asarray(r['diff_vm'], float))
        ax.plot(VM_GRID, mu, color=COLORS[g], lw=1.2, label=f'{g} (n={len(cells)})')
        ax.fill_between(VM_GRID, mu - se, mu + se, color=COLORS[g], alpha=0.2, lw=0)
        mi, si = _iv_mean_sem(cells, 'full', lambda r: _grid(r['ttx'] - r['quin'], r['v']))
        ins.plot(V_GRID, mi, color=COLORS[g], lw=0.8)
        ins.fill_between(V_GRID, mi - si, mi + si, color=COLORS[g], alpha=0.2, lw=0)
    for xv in (-100, -60):
        ax.axvline(xv, color='grey', lw=0.6, ls=':')
    ax.axhline(0, color='grey', lw=0.5, ls='--')
    ax.set_xlim(-102, 0); ax.set_ylim(-100, 300)
    ax.set_xlabel('Command voltage (mV)', fontsize=FONT_PT)
    ax.set_ylabel('Quinidine-sensitive current (pA)', fontsize=FONT_PT)
    ax.set_title('TTX − (TTX + Quin)', fontsize=FONT_PT)
    ax.legend(frameon=False, fontsize=FONT_PT, loc='lower right')
    ins.axhline(0, color='grey', lw=0.4, ls='--'); ins.set_xlim(-100, 100)
    ins.set_title('Full ramp (nA)', fontsize=FONT_PT, pad=2); ins.tick_params(labelsize=FONT_PT, length=2)
    ins.set_xticks([-100, 100]); ins.set_yticks([0, 2]); ins.set_xlabel('mV', fontsize=FONT_PT, labelpad=-6)
    for a in (ax, ins):
        a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)

    # Load R LME results (standardized (1 | Animal) + (1 | Subject) for repeated measures, (1 | Animal) for single-value)
    Q_DIR = os.path.join(REV_PD, 'Quinidine_VC')
    anv_q = pd.read_csv(os.path.join(Q_DIR, 'R7_Quinidine_VC_All_Stats_ANOVA.csv'))
    fdr_q = pd.read_csv(os.path.join(Q_DIR, 'R7_Quinidine_VC_All_Stats_FDR_Corrected.csv'))
    ep_q  = pd.read_csv(os.path.join(Q_DIR, 'R7_Quinidine_VC_Endpoint_Stats.csv'))

    def _q_anv(an_substr, eff):
        s = anv_q[(anv_q['Analysis'].astype(str).str.contains(an_substr, regex=False)) & (anv_q['Effect'] == eff)]
        if s.empty:
            return np.nan, ''
        r = s.iloc[0]
        return float(r['P_Value']), f"F({int(r['NumDF'])},{r['DenDF']:.1f})={r['F value']:.3g}"

    def _q_ep_lme(measure):
        s = ep_q[(ep_q['Measure'] == measure) & (ep_q['Test'].astype(str).str.contains('LME|lmer', case=False))]
        if s.empty:
            return np.nan, ''
        r = s.iloc[0]
        st_s = f"t({r['df']:.1f})={r['Statistic']:.3g}" if pd.notna(r.get('df')) and pd.notna(r.get('Statistic')) else 'emmeans'
        return float(r['p_value']), st_s

    def _q_fdr_within(an_substr):
        s = fdr_q[(fdr_q['Analysis'].astype(str).str.contains(an_substr, regex=False)) &
                  (fdr_q['Comparison'].astype(str).str.contains('WithinGeno', regex=False))]
        return {str(r['Level']): (float(r['p_value_FDR']), f"t({r['df']:.1f})={r['t_ratio']:.3g}") for _, r in s.iterrows()}

    # B — % block at −100 and −60 mV [single value per cell: Pct_Block ~ Genotype + (1 | Animal)]
    ax = fig.add_subplot(r1[1]); panel_label(ax, 'B')
    iv_q = pd.read_csv(os.path.join(Q_DIR, 'Quinidine_VC_IV_Long.csv'))
    m60_map = iv_q[iv_q['Voltage_mV'] == -60].set_index('Cell_ID')['Pct_Block']
    m['Pct_Block_m60'] = m['Cell_ID'].map(m60_map)
    w = 0.35
    for j, (col, lab, meas) in enumerate([('Pct_Block_m100', '−100 mV', '% block -100 mV'),
                                          ('Pct_Block_m60',  '−60 mV',  '% block -60 mV')]):
        for k, g in enumerate(GENOS):
            v = m[m['Genotype'] == g][col].dropna().to_numpy()
            x = j + (k - 0.5) * w
            ax.bar(x, v.mean(), width=w, color=COLORS[g], alpha=0.5, edgecolor='none')
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt='o', color=COLORS[g], capsize=1,
                        elinewidth=1, markersize=2)
            ax.scatter(np.full(len(v), x), v, color=COLORS[g], s=2, zorder=3)
        p_ep, st_ep = _q_ep_lme(meas)
        stats_rows.append(dict(Panel='B', Comparison=f'% block {lab}: WT vs I80T/+ (emmeans Satterthwaite)', Model='(1|Animal)',
                               Stat=st_ep, p=p_ep, Sig=sig_str(p_ep)))
        if pd.notna(p_ep) and p_ep < 0.05:
            draw_significance(ax, j - w / 2, j + w / 2, p_ep, m[col].max() + 7, bracket=True)
    ax.axhline(0, color='grey', lw=0.5, ls='--')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['−100 mV', '−60 mV'])
    ax.set_ylim(-30, 68)
    style_bar_axis(ax, '% block by quinidine', 'Quinidine % block')
    ax.text(0.03, 0.97, f"WT n={int((m['Genotype'] == 'WT').sum())}\nI80T/+ n={int((m['Genotype'] == 'I80T/+').sum())}",
            transform=ax.transAxes, fontsize=FONT_PT, va='top')

    # C — example −50 pA steps
    dsub = r2[0].subgridspec(1, 2, wspace=0.1)
    ex = {'WT': QUIN_EXAMPLE_CELLS[0], 'I80T/+': QUIN_EXAMPLE_CELLS[1]}
    axes_d = [fig.add_subplot(dsub[i]) for i in range(2)]
    add_subplot_label(axes_d[0], 'C')
    for a, g in zip(axes_d, GENOS):
        tr = load_cc_hyperpol_trace(ex[g])
        a.plot(tr['t_ms'], tr[TTX_LABEL], color=COLORS[g], lw=1.0, label='TTX')
        a.plot(tr['t_ms'], tr[QUIN_LABEL], color=COLORS[g], lw=1.0, ls='--', label='+Quin')
        a.set_ylim(-8, 1.5); a.axis('off')
        drin = float(rin_df.loc[rin_df['Cell'] == ex[g], 'Delta Rin (MOhm)'].iloc[0])
        a.set_title(f'{g}\nΔR$_{{in}}$ = {drin:+.1f} MΩ', fontsize=FONT_PT, color=COLORS[g])
    axes_d[0].legend(frameon=False, fontsize=FONT_PT, loc='lower left', bbox_to_anchor=(0.0, -0.08))
    add_scale_bar(axes_d[1], 50, 2, x_pos=0.95, y_pos=0.45)

    # D — paired somatic Rin [LME: Rin ~ Genotype * Condition + (1 | Animal) + (1 | Subject)]
    ax = fig.add_subplot(r2[1]); panel_label(ax, 'D')
    rin = rin_df.rename(columns={'Cell': 'Cell_ID', 'Rin TTX (MOhm)': 'Rin_TTX', 'Rin TTX + Quinidine (MOhm)': 'Rin_Quin',
                                 'Delta Rin (MOhm)': 'Delta_Rin'})
    pE_int, stE_int = _q_anv('Input Resistance (-50 pA step)', 'Genotype:Condition')
    pE_cond, stE_cond = _q_anv('Input Resistance (-50 pA step)', 'Condition')
    phE_raw = _q_fdr_within('Input Resistance (-50 pA step)')
    paired_pre_post(ax, rin, 'Rin_TTX', 'Rin_Quin', ['TTX', '+Q'], ylabel='Input Resistance (MΩ)',
                    title='Somatic Input Resistance', interaction_p=pE_int, posthoc_pvals={k: v[0] for k, v in phE_raw.items()})
    stats_rows.append(dict(Panel='D', Comparison='Rin: Condition (LME)', Model='(1|Animal)+(1|Subject)',
                           Stat=stE_cond, p=pE_cond, Sig=sig_str(pE_cond)))
    stats_rows.append(dict(Panel='D', Comparison='Rin: Genotype:Condition (LME)', Model='(1|Animal)+(1|Subject)',
                           Stat=stE_int, p=pE_int, Sig=sig_str(pE_int)))
    if pd.notna(pE_int) and pE_int < 0.05:
        for g in GENOS:
            pg, stg = phE_raw.get(g, (np.nan, ''))
            stats_rows.append(dict(Panel='D', Comparison=f'{g}: Rin TTX vs +Quin (emmeans BH-FDR)',
                                   Model='LME emmeans (gated on G:C)', Stat=stg, p=pg, Sig=sig_str(pg)))

    # E — % ΔRin [LME: Pct_Delta_Rin ~ Genotype + (1 | Animal)]
    ax = fig.add_subplot(r2[2]); panel_label(ax, 'E')
    rin['Pct_Delta_Rin'] = 100.0 * rin['Delta_Rin'] / rin['Rin_TTX']
    pF, stF = _q_ep_lme('% Delta Rin (-50 pA step, %)')
    delta_bars(ax, rin, 'Pct_Delta_Rin', ylabel='ΔInput Resistance (%)', title='% ΔR$_{in}$ (Quin − TTX)', lme_p=pF)
    stats_rows.append(dict(Panel='E', Comparison='% ΔRin WT vs I80T/+ (emmeans Satterthwaite)', Model='(1|Animal)',
                           Stat=stF, p=pF, Sig=sig_str(pF)))

    save_fig(fig, save_name)
    st = pd.DataFrame(stats_rows)
    return fig, st
