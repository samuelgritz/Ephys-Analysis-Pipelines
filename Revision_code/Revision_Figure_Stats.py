"""
Statistics for every figure in Revision_Figures_Notebook.ipynb (Figures R1-R5).

Conventions match Analyze_Stats_Python.py / stats_utils.compare_two_groups:
  - Unpaired (WT vs I80T/+, drug vs drug):  Mann-Whitney U, two-sided
  - Paired (before vs after, condition vs condition in the same cells):
        Wilcoxon signed-rank, two-sided
  - Figure R5 (frequency dependence): linear mixed model
        metric ~ Genotype * ISI + (1 | Cell), likelihood-ratio tests,
        followed by per-ISI Mann-Whitney U with Holm correction across ISIs.

Usage:
    python Revision_Figure_Stats.py            # runs everything, saves CSV
    from Revision_Figure_Stats import run_all  # in the notebook
"""

import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from stats_utils import compare_two_groups

DATA_ROOT = 'paper_data/Paper_Revision_data'
OUT_CSV = os.path.join(DATA_ROOT, 'Stats_Results_Revision_Figures.csv')

GENOS = ['WT', 'GNB1']                 # labels used in the CSVs
GENO_LABEL = {'WT': 'WT', 'GNB1': 'I80T/+'}
PATHWAYS = ['Perforant', 'Schaffer']
PW_LABEL = {'Perforant': 'ECIII (Perforant)', 'Schaffer': 'CA3 (Schaffer)', 'Both': 'Both'}
MIN_N = 3                               # minimum n per group to run a test


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _sig(p):
    if pd.isna(p):
        return ''
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'


def _desc(x):
    x = pd.Series(x).dropna()
    return len(x), (x.mean() if len(x) else np.nan), (x.sem() if len(x) > 1 else np.nan)


def _row(figure, panel, measure, pathway, comparison, g1_name, g1, g2_name, g2,
         paired=False, note=''):
    """Run one comparison and return a result dict (or a 'skipped' row)."""
    if paired:
        pair = pd.DataFrame({'a': pd.Series(g1).values, 'b': pd.Series(g2).values}).dropna()
        g1, g2 = pair['a'], pair['b']
    n1, m1, s1 = _desc(g1)
    n2, m2, s2 = _desc(g2)
    base = dict(Figure=figure, Panel=panel, Measure=measure, Pathway=PW_LABEL.get(pathway, pathway),
                Comparison=comparison, Group1=g1_name, N1=n1, Mean1=m1, SEM1=s1,
                Group2=g2_name, N2=n2, Mean2=m2, SEM2=s2)
    if n1 < MIN_N or n2 < MIN_N:
        return {**base, 'Test': 'Not tested', 'Statistic': np.nan, 'p': np.nan, 'p_Holm': np.nan,
                'Significance': '', 'Note': (note + '; ' if note else '') + f'n < {MIN_N} in a group'}
    res = compare_two_groups(g1, g2, paired=paired)
    return {**base, 'Test': res['Test'], 'Statistic': res['Statistic'], 'p': res['p'],
            'p_Holm': np.nan, 'Significance': res['Significance'], 'Note': note}


def _holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    m = len(pv)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pv[idx]))
        adj[idx] = running
    out[ok] = adj
    return out


def load():
    d = {}
    d['plat_delta'] = pd.read_csv(os.path.join(DATA_ROOT, 'Plateau_data', 'Plateau_Delta_GIRK.csv'))
    d['amp'] = pd.read_csv(os.path.join(DATA_ROOT, 'E_I_data', 'E_I_amplitudes.csv'))
    g = pd.read_csv(os.path.join(DATA_ROOT, 'gabab_analysis', 'GIRK_Unitary_GABAB_Deltas.csv'))
    # Same definition the notebook plots: |Post| - |Pre|
    g['Pre_abs'] = g['Pre_GABAB_Area'].abs()
    g['Post_abs'] = g['Post_GABAB_Area'].abs()
    g['Delta_abs'] = g['Post_abs'] - g['Pre_abs']
    d['gabab'] = g
    return d


# ----------------------------------------------------------------------------
# Figure R1: Plateau pharmacology (ETX, Tertiapin-Q)
# ----------------------------------------------------------------------------
def stats_R1(d):
    rows = []
    df = d['plat_delta']
    df = df[df['Pathway'] == 'Both']
    for drug, p_bar, p_delta in [('ETX', 'C', 'D'), ('Tertiapin-Q', 'G', 'H')]:
        sub = df[df['Drug'] == drug]
        # Before vs After within genotype (paired). Equivalent to testing Δ against 0.
        for geno in GENOS:
            s = sub[sub['Genotype'] == geno]
            if len(s) == 0:
                continue
            rows.append(_row('R1', f'{p_bar}/{p_delta}', 'Plateau Area (mV·s)', 'Both',
                             f'{GENO_LABEL[geno]}: Before vs After {drug}',
                             'Before', s['Pre_Area'], f'After {drug}', s['Post_Area'], paired=True,
                             note='Paired test; same p as Δ vs 0'))
        wt, mut = sub[sub['Genotype'] == 'WT'], sub[sub['Genotype'] == 'GNB1']
        if len(wt) and len(mut):
            rows.append(_row('R1', p_bar, 'Plateau Area (mV·s)', 'Both', f'Baseline (before {drug}): WT vs I80T/+',
                             'WT', wt['Pre_Area'], 'I80T/+', mut['Pre_Area']))
            rows.append(_row('R1', p_bar, 'Plateau Area (mV·s)', 'Both', f'After {drug}: WT vs I80T/+',
                             'WT', wt['Post_Area'], 'I80T/+', mut['Post_Area']))
            rows.append(_row('R1', p_delta, 'Δ Plateau Area (mV·s)', 'Both', f'{drug} Δ: WT vs I80T/+',
                             'WT', wt['Delta_Area'], 'I80T/+', mut['Delta_Area']))
        elif len(mut):
            rows.append({**_row('R1', p_delta, 'Δ Plateau Area (mV·s)', 'Both', f'{drug} Δ: WT vs I80T/+',
                                'WT', [], 'I80T/+', mut['Delta_Area']),
                         'Note': f'No WT {drug} revision data'})
    return rows


# ----------------------------------------------------------------------------
# Figure R2: Unitary GABAB area deltas by drug x pathway
# ----------------------------------------------------------------------------
def stats_R2(d):
    rows = []
    g = d['gabab']
    panels = {('ETX', 'Perforant'): 'A', ('ETX', 'Schaffer'): 'B',
              ('Tertiapin-Q', 'Perforant'): 'C', ('Tertiapin-Q', 'Schaffer'): 'D'}
    for (drug, pw), panel in panels.items():
        sub = g[(g['Drug'] == drug) & (g['Pathway'] == pw)]
        for geno in GENOS:
            s = sub[sub['Genotype'] == geno]
            if len(s) == 0:
                continue
            rows.append(_row('R2', panel, '|GABAB Area| (mV·s)', pw,
                             f'{GENO_LABEL[geno]}: Gabazine vs Gabazine + {drug}',
                             'Gabazine', s['Pre_abs'], f'Gab + {drug}', s['Post_abs'], paired=True,
                             note='Paired test; same p as Δ vs 0'))
        wt, mut = sub[sub['Genotype'] == 'WT'], sub[sub['Genotype'] == 'GNB1']
        rows.append({**_row('R2', panel, 'Δ |GABAB Area| (mV·s)', pw, f'{drug} Δ: WT vs I80T/+',
                            'WT', wt['Delta_abs'], 'I80T/+', mut['Delta_abs']),
                     **({'Note': f'No WT {drug} revision data'} if len(wt) == 0 else {})})
    return rows


# ----------------------------------------------------------------------------
# Figure R3: Unitary E:I breakdown (ISI = 300 ms)
# ----------------------------------------------------------------------------
def stats_R3(d):
    rows = []
    a = d['amp'][d['amp']['ISI'] == 300]
    conds = [('Control_Amplitude', 'Control'), ('Gabazine_Amplitude', 'Gabazine'),
             ('Gabazine + Tertiapin_Amplitude', 'Gab+Tert')]
    for pw in PATHWAYS:
        sub = a[a['Pathway'] == pw]
        # Panel B: EPSP amplitude across conditions
        for geno in GENOS:
            s = sub[sub['Genotype'] == geno]
            rows.append(_row('R3', 'B', 'EPSP Amplitude (mV)', pw, f'{GENO_LABEL[geno]}: Control vs Gabazine',
                             'Control', s['Control_Amplitude'], 'Gabazine', s['Gabazine_Amplitude'], paired=True))
            rows.append(_row('R3', 'B', 'EPSP Amplitude (mV)', pw, f'{GENO_LABEL[geno]}: Gabazine vs Gab+Tert',
                             'Gabazine', s['Gabazine_Amplitude'], 'Gab+Tert',
                             s['Gabazine + Tertiapin_Amplitude'], paired=True))
        for col, lbl in conds:
            rows.append(_row('R3', 'B', 'EPSP Amplitude (mV)', pw, f'{lbl}: WT vs I80T/+',
                             'WT', sub[sub['Genotype'] == 'WT'][col], 'I80T/+', sub[sub['Genotype'] == 'GNB1'][col]))
        # Panel C: estimated GABAA inhibition
        rows.append(_row('R3', 'C', 'Est. GABAA Inhibition (mV)', pw, 'WT vs I80T/+',
                         'WT', sub[sub['Genotype'] == 'WT']['Estimated_Inhibition_Amplitude'].abs(),
                         'I80T/+', sub[sub['Genotype'] == 'GNB1']['Estimated_Inhibition_Amplitude'].abs()))
        # Panel D: GABAB area
        rows.append(_row('R3', 'D', 'GABAB Area (mV·s)', pw, 'WT vs I80T/+',
                         'WT', sub[sub['Genotype'] == 'WT']['GABAB_Area'].abs(),
                         'I80T/+', sub[sub['Genotype'] == 'GNB1']['GABAB_Area'].abs()))
    return rows


# ----------------------------------------------------------------------------
# Figure R4: GABAB area drug comparison
# ----------------------------------------------------------------------------
def stats_R4(d):
    rows = []
    g = d['gabab']
    for pw, (p_abs, p_delta) in zip(PATHWAYS, [('A', 'B'), ('C', 'D')]):
        sub = g[g['Pathway'] == pw]
        # Absolute: genotype comparisons per condition (as plotted)
        rows.append(_row('R4', p_abs, '|GABAB Area| (mV·s)', pw, 'Gabazine: WT vs I80T/+',
                         'WT', sub[sub['Genotype'] == 'WT']['Pre_abs'],
                         'I80T/+', sub[sub['Genotype'] == 'GNB1']['Pre_abs']))
        for drug, lbl in [('ETX', 'Gab+ETX'), ('Tertiapin-Q', 'Gab+Tert')]:
            sd = sub[sub['Drug'] == drug]
            wt, mut = sd[sd['Genotype'] == 'WT'], sd[sd['Genotype'] == 'GNB1']
            rows.append({**_row('R4', p_abs, '|GABAB Area| (mV·s)', pw, f'{lbl}: WT vs I80T/+',
                                'WT', wt['Post_abs'], 'I80T/+', mut['Post_abs']),
                         **({'Note': f'No WT {drug} revision data'} if len(wt) == 0 else {})})
            for geno, s in [('WT', wt), ('GNB1', mut)]:
                if len(s) == 0:
                    continue
                rows.append(_row('R4', p_abs, '|GABAB Area| (mV·s)', pw, f'{GENO_LABEL[geno]}: Gabazine vs {lbl}',
                                 'Gabazine', s['Pre_abs'], lbl, s['Post_abs'], paired=True))
        # Delta: ETX vs Tertiapin-Q within I80T/+ (different cells -> unpaired)
        mut = sub[sub['Genotype'] == 'GNB1']
        rows.append(_row('R4', p_delta, 'Δ |GABAB Area| (mV·s)', pw, 'I80T/+: ETX Δ vs Tertiapin-Q Δ',
                         'ETX', mut[mut['Drug'] == 'ETX']['Delta_abs'],
                         'Tertiapin-Q', mut[mut['Drug'] == 'Tertiapin-Q']['Delta_abs'],
                         note='Different cells per drug (unpaired)'))
        st = sub[sub['Drug'] == 'Tertiapin-Q']
        rows.append(_row('R4', p_delta, 'Δ |GABAB Area| (mV·s)', pw, 'Tertiapin-Q Δ: WT vs I80T/+',
                         'WT', st[st['Genotype'] == 'WT']['Delta_abs'],
                         'I80T/+', st[st['Genotype'] == 'GNB1']['Delta_abs']))
    return rows


# ----------------------------------------------------------------------------
# Figure R5: E:I frequency dependence
# ----------------------------------------------------------------------------
R5_METRICS = [('Gabazine_Amplitude', 'EPSP Amplitude, Gabazine (mV)', False, 'A'),
              ('Estimated_Inhibition_Amplitude', 'Est. GABAA Inhibition (mV)', True, 'B'),
              ('GABAB_Area', 'GABAB Area (mV·s)', True, 'C'),
              ('Control_Amplitude', 'Control PSP Amplitude (mV)', False, 'D')]
ISIS = [300, 100, 50, 25, 10]


def _lrt(full, reduced):
    lr = 2 * (full.llf - reduced.llf)
    dfd = len(full.fe_params) - len(reduced.fe_params)
    return lr, dfd, stats.chi2.sf(lr, dfd)


def stats_R5(d):
    import statsmodels.formula.api as smf
    rows = []
    a = d['amp'][d['amp']['ISI'].isin(ISIS)]
    for metric, label, use_abs, panel in R5_METRICS:
        for pw in PATHWAYS:
            sub = a[(a['Pathway'] == pw)][['Cell_ID', 'Genotype', 'ISI', metric]].dropna().copy()
            if use_abs:
                sub[metric] = sub[metric].abs()
            sub = sub.rename(columns={metric: 'y'})
            sub['ISI'] = sub['ISI'].astype(str)

            # Mixed model with likelihood-ratio tests (ML fits)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    kw = dict(groups=sub['Cell_ID'], data=sub)
                    m_full = smf.mixedlm('y ~ C(Genotype) * C(ISI)', **kw).fit(reml=False)
                    m_add = smf.mixedlm('y ~ C(Genotype) + C(ISI)', **kw).fit(reml=False)
                    m_isi = smf.mixedlm('y ~ C(ISI)', **kw).fit(reml=False)
                    m_geno = smf.mixedlm('y ~ C(Genotype)', **kw).fit(reml=False)
                    tests = [('Genotype x ISI interaction', _lrt(m_full, m_add)),
                             ('Genotype main effect', _lrt(m_add, m_isi)),
                             ('ISI main effect', _lrt(m_add, m_geno))]
                    lmm_note = 'Linear mixed model, random intercept per cell, ML fit'
                except Exception as e:  # noqa: BLE001
                    tests, lmm_note = [], f'Mixed model failed: {e}'
            n_wt = sub[sub['Genotype'] == 'WT']['Cell_ID'].nunique()
            n_mut = sub[sub['Genotype'] == 'GNB1']['Cell_ID'].nunique()
            for name, (lr, dfd, p) in tests:
                rows.append(dict(Figure='R5', Panel=panel, Measure=label, Pathway=PW_LABEL[pw],
                                 Comparison=name, Group1='WT', N1=n_wt, Mean1=np.nan, SEM1=np.nan,
                                 Group2='I80T/+', N2=n_mut, Mean2=np.nan, SEM2=np.nan,
                                 Test='LMM likelihood-ratio', Statistic=lr, p=p, p_Holm=np.nan,
                                 Significance=_sig(p), Note=f'{lmm_note}; chi2 df={dfd}'))

            # Per-ISI post hoc WT vs I80T/+ with Holm correction across ISIs
            post = []
            for isi in ISIS:
                s = sub[sub['ISI'] == str(isi)]
                post.append(_row('R5', panel, label, pw, f'ISI {isi} ms: WT vs I80T/+',
                                 'WT', s[s['Genotype'] == 'WT']['y'], 'I80T/+', s[s['Genotype'] == 'GNB1']['y']))
            adj = _holm([r['p'] for r in post])
            for r, pa in zip(post, adj):
                r['p_Holm'] = pa
                r['Significance'] = _sig(pa) if not np.isnan(pa) else r['Significance']
                note = 'Significance uses Holm-adjusted p (5 ISIs)'
                if r['N1'] <= 3 and r['N2'] <= 3 and r['Test'] != 'Not tested':
                    note += '; n=3 vs 3: min possible MWU p = 0.1'
                r['Note'] = (r['Note'] + '; ' if r['Note'] else '') + note
            rows.extend(post)
    return rows


# ----------------------------------------------------------------------------
STAT_FUNCS = {'R1': stats_R1, 'R2': stats_R2, 'R3': stats_R3, 'R4': stats_R4, 'R5': stats_R5}
COLS = ['Figure', 'Panel', 'Measure', 'Pathway', 'Comparison', 'Test',
        'Group1', 'N1', 'Mean1', 'SEM1', 'Group2', 'N2', 'Mean2', 'SEM2',
        'Statistic', 'p', 'p_Holm', 'Significance', 'Note']


def run_all(save=True, verbose=True):
    d = load()
    rows = []
    for fig, fn in STAT_FUNCS.items():
        rows.extend(fn(d))
    out = pd.DataFrame(rows)[COLS]
    if save:
        out.to_csv(OUT_CSV, index=False)
        if verbose:
            print(f'✓ Saved {len(out)} comparisons to {OUT_CSV}')
    return out


def display_table(df, figure):
    """Compact table for the notebook."""
    t = df[df['Figure'] == figure].copy()
    fmt = lambda m, s, n: '' if pd.isna(m) else f'{m:.3g} ± {s:.2g} (n={n})' if not pd.isna(s) else f'{m:.3g} (n={n})'
    t['Group1 mean ± SEM'] = [fmt(m, s, n) for m, s, n in zip(t.Mean1, t.SEM1, t.N1)]
    t['Group2 mean ± SEM'] = [fmt(m, s, n) for m, s, n in zip(t.Mean2, t.SEM2, t.N2)]
    t['p'] = t['p'].map(lambda p: '' if pd.isna(p) else ('<0.001' if p < 0.001 else f'{p:.4f}'))
    t['p_Holm'] = t['p_Holm'].map(lambda p: '' if pd.isna(p) else ('<0.001' if p < 0.001 else f'{p:.4f}'))
    cols = ['Panel', 'Measure', 'Pathway', 'Comparison', 'Group1', 'Group1 mean ± SEM',
            'Group2', 'Group2 mean ± SEM', 'Test', 'p', 'p_Holm', 'Significance', 'Note']
    if (t['p_Holm'] == '').all():
        cols.remove('p_Holm')
    return t[cols].reset_index(drop=True)


if __name__ == '__main__':
    res = run_all()
    with pd.option_context('display.max_rows', None, 'display.width', 250, 'display.max_colwidth', 60):
        for fig in STAT_FUNCS:
            print(f'\n{"=" * 30} FIGURE {fig} {"=" * 30}')
            print(display_table(res, fig).drop(columns=['Note']).to_string())
