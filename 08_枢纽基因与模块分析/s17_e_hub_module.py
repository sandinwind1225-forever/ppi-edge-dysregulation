# -*- coding: utf-8 -*-
"""
Step-17E : degree-corrected hub analysis and module-level consolidation.

The naive "hub" ranking used in the exploratory pipeline counts how many
significant edges touch a gene.  That statistic is confounded by PPI degree:
a gene wired into 400 interactions will collect more hits than a gene with 12
interactions even under the null.  Here every gene is tested against a
binomial null conditioned on its own degree, and the resulting ranking is
compared with the naive one.  Modules from Step-16 are then re-summarised
with the degree-corrected statistics.

Outputs
-------
s17e_gene_degree_corrected.csv
s17e_module_summary.csv
s17e_hub_module_summary.txt
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

from s17_core import (BASE, OUT, BONF_THR, load_expression, load_edges,
                      load_candidates, scan, two_sided_p)


def bh(p):
    p = np.asarray(p, float)
    n = p.size
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def main():
    genes, V, y, nang = load_expression()
    E, ia, ib = load_edges(genes)
    drop = nang[ia] | nang[ib]
    Z, ra, rn = scan(V, y, ia, ib, drop=drop)
    p = two_sided_p(Z)
    scan_sig = p < BONF_THR                      # 5336 primary-scan hits
    cand, _ = load_candidates(E, 'step09')                 # 1289 primary candidates
    m_eff = int((~drop).sum())
    n_cand = int(cand.sum())
    p0 = n_cand / m_eff
    print(f'candidates {n_cand} / testable {m_eff}   p0 = {p0:.3e}'
          f'   (primary-scan Bonferroni hits: {int(scan_sig.sum())})')

    src = E['source'].to_numpy()
    tgt = E['target'].to_numpy()

    # ------------------------------------------------- per-gene counters ---
    deg = pd.Series(np.concatenate([src[~drop], tgt[~drop]])).value_counts()
    hit = pd.Series(np.concatenate([src[cand], tgt[cand]])).value_counts()
    dn = pd.Series(np.concatenate([src[cand & (Z < 0)], tgt[cand & (Z < 0)]])).value_counts()
    up = pd.Series(np.concatenate([src[cand & (Z > 0)], tgt[cand & (Z > 0)]])).value_counts()

    absZ = pd.Series(np.abs(Z[~drop]), index=None)
    gsum = (pd.DataFrame({'g': np.concatenate([src[~drop], tgt[~drop]]),
                          'a': np.concatenate([absZ.values, absZ.values])})
            .groupby('g')['a'].mean())

    df = pd.DataFrame({'degree': deg}).reset_index(names='gene')
    df['n_sig'] = df['gene'].map(hit).fillna(0).astype(int)
    df['n_sig_down'] = df['gene'].map(dn).fillna(0).astype(int)
    df['n_sig_up'] = df['gene'].map(up).fillna(0).astype(int)
    df['mean_abs_Z'] = df['gene'].map(gsum)
    df['hit_rate'] = df['n_sig'] / df['degree']
    df['expected'] = df['degree'] * p0
    df['enrichment'] = df['n_sig'] / df['expected'].replace(0, np.nan)
    df['p_binom'] = stats.binom.sf(df['n_sig'] - 1, df['degree'], p0)
    df.loc[df['n_sig'] == 0, 'p_binom'] = 1.0
    df['q_bh'] = bh(df['p_binom'].values)

    df['rank_naive'] = df['n_sig'].rank(ascending=False, method='min')
    df['rank_corrected'] = df['p_binom'].rank(ascending=True, method='min')
    df['rank_shift'] = df['rank_naive'] - df['rank_corrected']
    df = df.sort_values(['p_binom', 'p_binom']).reset_index(drop=True)
    df.to_csv(os.path.join(OUT, 's17e_gene_degree_corrected.csv'), index=False)

    sig_genes = df.loc[df['q_bh'] < 0.05, 'gene']
    naive_top = set(df.nlargest(50, 'n_sig')['gene'])
    corr_top = set(df.nsmallest(50, 'p_binom')['gene'])

    # degree confounding of the naive statistic
    sub = df[df['degree'] > 0]
    rho_naive = stats.spearmanr(sub['degree'], sub['n_sig']).statistic
    rho_corr = stats.spearmanr(sub['degree'], -np.log10(sub['p_binom'] + 1e-300)).statistic

    # ------------------------------------------------------- modules -------
    gm = pd.read_csv(os.path.join(BASE, 'step16_候选基因功能系统聚类与可视化',
                                  'gene_modules.csv'), encoding='utf-8-sig')
    mod = gm[['gene', 'module_id', 'module_label']].copy()
    mm = df.merge(mod, on='gene', how='inner')

    g2m = dict(zip(mod['gene'], mod['module_id']))
    ms = pd.Series(src[cand]).map(g2m)
    mt = pd.Series(tgt[cand]).map(g2m)
    within = ((ms == mt) & ms.notna())
    within_cnt = ms[within].value_counts()

    agg = (mm.groupby(['module_id', 'module_label'])
             .agg(n_genes=('gene', 'size'),
                  total_degree=('degree', 'sum'),
                  n_sig_edges=('n_sig', 'sum'),
                  n_down=('n_sig_down', 'sum'),
                  n_up=('n_sig_up', 'sum'),
                  mean_abs_Z=('mean_abs_Z', 'mean'),
                  n_gene_fdr05=('q_bh', lambda s: int((s < 0.05).sum())))
             .reset_index())
    agg['expected_edges'] = agg['total_degree'] * p0
    agg['enrichment'] = agg['n_sig_edges'] / agg['expected_edges']
    agg['p_binom_module'] = stats.binom.sf(agg['n_sig_edges'] - 1,
                                           agg['total_degree'], p0)
    agg['q_bh_module'] = bh(agg['p_binom_module'].values)
    agg['n_within_module_edges'] = agg['module_id'].map(within_cnt).fillna(0).astype(int)
    agg['dominant_direction'] = np.where(agg['n_down'] >= agg['n_up'],
                                         'weakened in AD', 'strengthened in AD')
    agg['dir_consistency'] = np.maximum(agg['n_down'], agg['n_up']) / \
                             (agg['n_down'] + agg['n_up']).replace(0, np.nan)
    agg = agg.sort_values('p_binom_module').reset_index(drop=True)
    agg.to_csv(os.path.join(OUT, 's17e_module_summary.csv'), index=False)

    with open(os.path.join(OUT, 's17e_hub_module_summary.txt'), 'w',
              encoding='utf-8') as fh:
        fh.write('Step-17E  degree-corrected hub and module analysis\n')
        fh.write('=' * 70 + '\n\n')
        fh.write(f'testable edges                {m_eff}\n')
        fh.write(f'primary-scan Bonferroni hits  {int(scan_sig.sum())}\n')
        fh.write(f'primary candidate edges       {n_cand} '
                 f'(Bonferroni in APOE-low stratum AND 3-gate strong tier)\n')
        fh.write(f'background hit probability p0 {p0:.4e}\n')
        fh.write(f'genes in edge universe        {len(df)}\n')
        fh.write(f'genes with >=1 candidate edge {int((df["n_sig"] > 0).sum())}\n')
        fh.write(f'degree-corrected hubs (BH q<0.05) {len(sig_genes)}\n')
        fh.write(f'overlap naive-top50 / corrected-top50 '
                 f'{len(naive_top & corr_top)}/50\n\n')
        fh.write('degree confounding\n')
        fh.write(f'  Spearman(degree, naive n_sig)        {rho_naive: .3f}\n')
        fh.write(f'  Spearman(degree, -log10 p_binomial)  {rho_corr: .3f}\n\n')
        fh.write('Top 25 degree-corrected hubs\n')
        cols = ['gene', 'degree', 'n_sig', 'expected', 'enrichment',
                'n_sig_down', 'n_sig_up', 'p_binom', 'q_bh', 'rank_naive']
        fh.write(df.head(25)[cols].to_string(
            index=False, float_format=lambda v: f'{v: .4g}'))
        fh.write('\n\nGenes that the naive ranking over-rates '
                 '(top-50 naive but not top-50 corrected)\n')
        lost = df[df['gene'].isin(naive_top - corr_top)].sort_values(
            'n_sig', ascending=False)
        fh.write(lost.head(15)[cols].to_string(
            index=False, float_format=lambda v: f'{v: .4g}'))
        fh.write('\n\nTop 20 modules (degree-corrected)\n')
        mc = ['module_id', 'module_label', 'n_genes', 'total_degree',
              'n_sig_edges', 'expected_edges', 'enrichment',
              'n_within_module_edges', 'dominant_direction',
              'dir_consistency', 'q_bh_module']
        fh.write(agg.head(20)[mc].to_string(
            index=False, float_format=lambda v: f'{v: .4g}'))
        fh.write('\n')

    print(f'degree-corrected hubs q<0.05: {len(sig_genes)}; '
          f'naive/corrected top50 overlap {len(naive_top & corr_top)}')
    print('[done] step17E')


if __name__ == '__main__':
    main()
