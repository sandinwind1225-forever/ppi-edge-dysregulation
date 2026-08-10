# -*- coding: utf-8 -*-
"""
Step-17C : cell-type composition sensitivity analysis.

Bulk brain tissue from AD donors contains fewer neurons and more reactive glia
than control tissue.  Any pair of genes whose expression tracks cell-type
abundance will therefore show a spurious change in co-expression.  This script
quantifies how much of the discovery signal survives once marker-based
cell-type composition scores are regressed out of every gene.

Outputs
-------
s17c_celltype_scores.csv       per-sample composition scores + group test
s17c_celltype_summary.txt      human-readable summary
s17c_candidate_adjusted.csv    per-candidate-edge before/after statistics
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

from s17_core import (BASE, OUT, BONF_THR, load_expression, load_edges,
                      load_candidates, scan, two_sided_p)

# --------------------------------------------------------------- markers ---
# Canonical human brain cell-type markers (Zhang et al. 2016 / Lake et al. 2018
# / McKenzie et al. 2018 consensus panels), restricted to genes measurable on
# the HBTRC Agilent array.
MARKERS = {
    'neuron': ['SNAP25', 'SYT1', 'RBFOX3', 'NEFL', 'NEFM', 'SYN1', 'GAP43',
               'STMN2', 'MAP2', 'ENO2', 'GRIN1', 'CAMK2A', 'SLC17A7', 'GAD1',
               'GAD2', 'NRGN', 'VSNL1', 'CHGB', 'SYP', 'TUBB3'],
    'astrocyte': ['GFAP', 'AQP4', 'SLC1A2', 'SLC1A3', 'ALDH1L1', 'S100B',
                  'GJA1', 'MLC1', 'SOX9', 'FGFR3', 'ATP1B2', 'GLUL'],
    'microglia': ['AIF1', 'CX3CR1', 'P2RY12', 'CSF1R', 'ITGAM', 'TYROBP',
                  'C1QA', 'C1QB', 'C1QC', 'PTPRC', 'CD68', 'TMEM119', 'FCGR3A'],
    'oligodendrocyte': ['MBP', 'PLP1', 'MOG', 'MAG', 'CNP', 'MOBP', 'CLDN11',
                        'UGT8', 'OPALIN', 'ERMN', 'SOX10', 'OLIG1', 'OLIG2'],
    'endothelial': ['CLDN5', 'FLT1', 'PECAM1', 'VWF', 'A2M', 'ITM2A', 'RGS5',
                    'DCN', 'EPAS1'],
}


def build_scores(genes, V):
    """Composition score = mean z-score of the available markers."""
    pos = {g: i for i, g in enumerate(genes)}
    Zall = (V - V.mean(axis=1, keepdims=True))
    sd = V.std(axis=1, ddof=0, keepdims=True)
    sd[sd == 0] = 1.0
    Zall = Zall / sd
    used, scores = {}, {}
    for ct, gl in MARKERS.items():
        idx = [pos[g] for g in gl if g in pos]
        used[ct] = [g for g in gl if g in pos]
        if len(idx) < 3:
            continue
        scores[ct] = Zall[idx].mean(axis=0)
    return scores, used


def residualise(V, C):
    """Regress every gene on covariate matrix C (samples x k) and keep residual."""
    D = np.column_stack([np.ones(C.shape[0]), C])          # samples x (k+1)
    beta, *_ = np.linalg.lstsq(D, V.T, rcond=None)          # (k+1) x genes
    return V - (D @ beta).T


def main():
    genes, V, y, nang = load_expression()
    E, ia, ib = load_edges(genes)
    drop = nang[ia] | nang[ib]

    scores, used = build_scores(genes, V)
    cts = list(scores.keys())
    C = np.column_stack([scores[c] for c in cts])           # samples x k

    # ---- composition difference between groups -----------------------------
    rows = []
    for j, ct in enumerate(cts):
        a, n = C[y, j], C[~y, j]
        t, p = stats.ttest_ind(a, n, equal_var=False)
        d = (a.mean() - n.mean()) / np.sqrt((a.var(ddof=1) + n.var(ddof=1)) / 2)
        rows.append(dict(cell_type=ct, n_markers=len(used[ct]),
                         mean_AD=a.mean(), mean_NO=n.mean(),
                         t=t, p=p, cohen_d=d))
    comp = pd.DataFrame(rows)

    sc = pd.DataFrame(scores)
    sc.insert(0, 'group', np.where(y, 'AD', 'NORMAL'))
    sc.to_csv(os.path.join(OUT, 's17c_celltype_scores.csv'), index=False)

    # ---- unadjusted reference ---------------------------------------------
    Z0, ra0, rn0 = scan(V, y, ia, ib, drop=drop)
    p0 = two_sided_p(Z0)
    scan_sig = p0 < BONF_THR
    cand, _ = load_candidates(E, level='step09')
    print(f'[ref] primary candidates = {cand.sum()} '
          f'(scan-level Bonferroni hits {scan_sig.sum()})')

    # ---- adjustment 1 : residualise on all samples -------------------------
    Vr = residualise(V, C)
    Z1, ra1, rn1 = scan(Vr, y, ia, ib, drop=drop)
    p1 = two_sided_p(Z1)

    # ---- adjustment 2 : residualise within group (stricter) ----------------
    Vw = V.copy()
    Vw[:, y] = residualise(V[:, y], C[y])
    Vw[:, ~y] = residualise(V[:, ~y], C[~y])
    Z2, ra2, rn2 = scan(Vw, y, ia, ib, drop=drop)
    p2 = two_sided_p(Z2)

    def summarise(tag, Z, p):
        same = np.sign(Z[cand]) == np.sign(Z0[cand])
        return dict(
            model=tag,
            n_bonf_all=int((p < BONF_THR).sum()),
            cand_keep_bonf=int(((p[cand] < BONF_THR) & same).sum()),
            cand_keep_p05=int(((p[cand] < 0.05) & same).sum()),
            cand_dir_same=int(same.sum()),
            median_abs_Z=float(np.median(np.abs(Z[cand]))),
            spearman_Z=float(stats.spearmanr(Z0[cand], Z[cand]).statistic),
            attenuation=float(1 - np.median(np.abs(Z[cand])) /
                              np.median(np.abs(Z0[cand]))),
        )

    res = pd.DataFrame([summarise('unadjusted', Z0, p0),
                        summarise('global_residualisation', Z1, p1),
                        summarise('within_group_residualisation', Z2, p2)])

    out = E.loc[cand, ['source', 'target']].copy()
    out['Z_unadj'] = Z0[cand]
    out['p_unadj'] = p0[cand]
    out['Z_ct_global'] = Z1[cand]
    out['p_ct_global'] = p1[cand]
    out['Z_ct_within'] = Z2[cand]
    out['p_ct_within'] = p2[cand]
    out['keep_bonf_global'] = (p1[cand] < BONF_THR) & (np.sign(Z1[cand]) == np.sign(Z0[cand]))
    out['keep_bonf_within'] = (p2[cand] < BONF_THR) & (np.sign(Z2[cand]) == np.sign(Z0[cand]))
    out.sort_values('p_unadj').to_csv(
        os.path.join(OUT, 's17c_candidate_adjusted.csv'), index=False)

    with open(os.path.join(OUT, 's17c_celltype_summary.txt'), 'w',
              encoding='utf-8') as fh:
        fh.write('Step-17C  cell-type composition sensitivity analysis\n')
        fh.write('=' * 68 + '\n\n')
        fh.write('Marker panels used (genes present on the array)\n')
        for ct in cts:
            fh.write(f'  {ct:<16s} n={len(used[ct]):2d}  '
                     f'{", ".join(used[ct])}\n')
        fh.write('\nComposition score difference (AD vs NORMAL)\n')
        fh.write(comp.to_string(index=False, float_format=lambda v: f'{v: .4g}'))
        fh.write('\n\nEdge-level signal before / after adjustment '
                 f'(reference candidate set n={int(cand.sum())})\n')
        fh.write(res.to_string(index=False, float_format=lambda v: f'{v: .4g}'))
        fh.write('\n')
    print(res.to_string(index=False))
    print('\n[done] step17C')


if __name__ == '__main__':
    main()
