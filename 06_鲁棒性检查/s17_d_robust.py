# -*- coding: utf-8 -*-
"""
Step-17D : distributional robustness of the discovery signal.

(1) Spearman replication - repeats the whole genome-wide scan on within-group
    rank-transformed expression, so that the result cannot be driven by
    outlying samples or by non-linear (monotone) dependence.
(2) Non-parametric bootstrap - resamples donors within group and reports a
    percentile confidence interval for the co-expression shift of every
    Bonferroni candidate edge.

Outputs
-------
s17d_spearman_all.csv        Spearman statistics for every candidate edge
s17d_bootstrap_ci.csv        bootstrap CI per candidate edge
s17d_robust_summary.txt      summary
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

from s17_core import (OUT, BONF_THR, load_expression, load_edges,
                      load_candidates, _zscore_rows, edge_r, two_sided_p, scan)

B_BOOT = int(os.environ.get('S17_BOOT', 2000))
SEED = 20260730


def spearman_scan(V, y, ia, ib, drop):
    """Spearman version of the Fisher-z differential test."""
    Ra = stats.rankdata(V[:, y], axis=1).astype(np.float64)
    Rn = stats.rankdata(V[:, ~y], axis=1).astype(np.float64)
    rho_a = edge_r(_zscore_rows(Ra), ia, ib)
    rho_n = edge_r(_zscore_rows(Rn), ia, ib)
    n1, n2 = int(y.sum()), int((~y).sum())
    eps = 1e-12
    z1 = np.arctanh(np.clip(rho_a, -1 + eps, 1 - eps))
    z2 = np.arctanh(np.clip(rho_n, -1 + eps, 1 - eps))
    # Fieller / Bonett-Wright standard error for Spearman
    se = np.sqrt(1.06 / (n1 - 3) + 1.06 / (n2 - 3))
    Z = (z1 - z2) / se
    Z[drop] = 0.0
    return Z, rho_a, rho_n


def main():
    rng = np.random.default_rng(SEED)
    genes, V, y, nang = load_expression()
    E, ia, ib = load_edges(genes)
    drop = nang[ia] | nang[ib]

    # ------------------------------------------------ Pearson reference ----
    Zp, ra, rn = scan(V, y, ia, ib, drop=drop)
    pp = two_sided_p(Zp)
    cand, _ = load_candidates(E, level='step09')
    nc = int(cand.sum())
    print(f'[ref] primary candidates = {nc}')

    # ----------------------------------------------------- (1) Spearman ----
    Zs, rho_a, rho_n = spearman_scan(V, y, ia, ib, drop)
    ps = two_sided_p(Zs)
    same_dir = np.sign(Zs[cand]) == np.sign(Zp[cand])
    sp = pd.DataFrame({
        'source': E.loc[cand, 'source'].values,
        'target': E.loc[cand, 'target'].values,
        'Z_pearson': Zp[cand], 'p_pearson': pp[cand],
        'r_AD': ra[cand], 'r_NO': rn[cand],
        'Z_spearman': Zs[cand], 'p_spearman': ps[cand],
        'rho_AD': rho_a[cand], 'rho_NO': rho_n[cand],
        'dir_consistent': same_dir,
        'keep_bonf_spearman': (ps[cand] < BONF_THR) & same_dir,
    })
    sp.sort_values('p_pearson').to_csv(
        os.path.join(OUT, 's17d_spearman_all.csv'), index=False)

    spear_stats = dict(
        n_bonf_spearman_genomewide=int((ps < BONF_THR).sum()),
        cand_dir_consistent=int(same_dir.sum()),
        cand_keep_bonf=int(sp['keep_bonf_spearman'].sum()),
        cand_keep_p05=int(((ps[cand] < 0.05) & same_dir).sum()),
        rank_corr_Z=float(stats.spearmanr(Zp[cand], Zs[cand]).statistic),
        rank_corr_Z_genomewide=float(
            stats.spearmanr(Zp[~drop], Zs[~drop]).statistic),
    )

    # ---------------------------------------------------- (2) bootstrap ----
    ca, cb = ia[cand], ib[cand]
    used = np.unique(np.concatenate([ca, cb]))
    remap = {g: i for i, g in enumerate(used)}
    sa = np.array([remap[g] for g in ca])
    sb = np.array([remap[g] for g in cb])
    Vs = V[used]                                   # small sub-matrix
    ai = np.where(y)[0]
    ni = np.where(~y)[0]

    boot = np.empty((B_BOOT, nc), dtype=np.float32)
    for b in range(B_BOOT):
        s1 = rng.choice(ai, ai.size, replace=True)
        s2 = rng.choice(ni, ni.size, replace=True)
        r1 = edge_r(_zscore_rows(Vs[:, s1]), sa, sb)
        r2 = edge_r(_zscore_rows(Vs[:, s2]), sa, sb)
        boot[b] = (r1 - r2).astype(np.float32)
        if (b + 1) % 200 == 0:
            print(f'  bootstrap {b + 1}/{B_BOOT}', flush=True)

    dr = ra[cand] - rn[cand]
    lo = np.percentile(boot, 2.5, axis=0)
    hi = np.percentile(boot, 97.5, axis=0)
    excl = (lo > 0) | (hi < 0)
    bs = pd.DataFrame({
        'source': E.loc[cand, 'source'].values,
        'target': E.loc[cand, 'target'].values,
        'delta_r': dr,
        'boot_mean': boot.mean(axis=0),
        'boot_se': boot.std(axis=0, ddof=1),
        'ci95_low': lo, 'ci95_high': hi,
        'ci_excludes_zero': excl,
        'boot_sign_stability': np.mean(
            np.sign(boot) == np.sign(dr)[None, :], axis=0),
    })
    bs.reindex(bs['delta_r'].abs().sort_values(ascending=False).index).to_csv(
        os.path.join(OUT, 's17d_bootstrap_ci.csv'), index=False)

    with open(os.path.join(OUT, 's17d_robust_summary.txt'), 'w',
              encoding='utf-8') as fh:
        fh.write('Step-17D  robustness of the discovery signal\n')
        fh.write('=' * 68 + '\n\n')
        fh.write(f'Bonferroni candidate edges (Pearson) : {nc}\n\n')
        fh.write('(1) Spearman re-scan\n')
        for k, v in spear_stats.items():
            fh.write(f'    {k:<32s} {v}\n')
        fh.write(f'\n(2) Non-parametric bootstrap  (B = {B_BOOT})\n')
        fh.write(f'    CI95 excludes zero               '
                 f'{int(excl.sum())} / {nc} '
                 f'({100 * excl.mean():.1f}%)\n')
        fh.write(f'    median |delta r|                 '
                 f'{np.median(np.abs(dr)):.4f}\n')
        fh.write(f'    median bootstrap SE              '
                 f'{np.median(bs["boot_se"]):.4f}\n')
        fh.write(f'    median sign stability            '
                 f'{np.median(bs["boot_sign_stability"]):.4f}\n')
    print(spear_stats)
    print(f'CI excludes zero: {excl.sum()}/{nc}')
    print('[done] step17D')


if __name__ == '__main__':
    main()
