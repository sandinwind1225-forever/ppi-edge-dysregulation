# -*- coding: utf-8 -*-
"""
Shared engine for Step-17 supplementary analyses.

Re-implements the Step-06 edge-level Fisher-z differential co-expression scan
in a fully vectorised form so that it can be re-run thousands of times
(label permutation, matched random background, robustness checks).

Validated against step06 output (hbtrc_pfc_all_edges_unctrl.csv).
"""
import os
import numpy as np
import pandas as pd

BASE = r'G:\My code\20260729 PPI 锚定边上的分子共表达状态扰动'
OUT = os.path.join(BASE, '08_枢纽基因与模块分析', '_out')
os.makedirs(OUT, exist_ok=True)

BONF_M = 175263
BONF_THR = 0.05 / BONF_M          # 2.8528e-07
CHUNK = 20000


# ----------------------------------------------------------------- data ----
def load_expression():
    """Gene-level expression matrix (genes x samples) + group labels."""
    X = pd.read_csv(
        os.path.join(BASE, '01_数据读取与表达矩阵构建',
                     'step04_探针到基因映射与基因级整合',
                     'hbtrc_pfc_expr_gene.csv'), index_col=0)
    lab = pd.read_csv(
        os.path.join(BASE, '01_数据读取与表达矩阵构建',
                     'step02_样本标签与分组确认',
                     'hbtrc_pfc_labels.csv'))
    lab = lab.set_index('sample_id').loc[X.columns]
    y = (lab['group'].values == 'AD')
    # 138 scattered missing values across 109 genes. Step-06 discarded every
    # edge touching such a gene (forced r = Z = 0, p = 1). We keep that
    # convention so that permutation nulls calibrate exactly the statistic
    # that was reported; the affected genes are recorded and mean-imputed only
    # so that the arithmetic stays finite.
    V = X.values.astype(np.float64)
    nan_gene = np.isnan(V).any(axis=1)
    if nan_gene.any():
        rm = np.nanmean(V, axis=1)
        idx = np.where(np.isnan(V))
        V[idx] = np.take(rm, idx[0])
    return X.index.to_numpy(), V, y, nan_gene


def load_edges(gene_index):
    """PPI edge list mapped onto row positions of the expression matrix."""
    E = pd.read_csv(os.path.join(BASE, '02_PPI边宇宙构建',
                                 'step03_PPI边宇宙构建',
                                 'discovery_edge_list.csv'))
    pos = {g: i for i, g in enumerate(gene_index)}
    ia = E['source'].map(pos).to_numpy()
    ib = E['target'].map(pos).to_numpy()
    ok = ~(pd.isna(ia) | pd.isna(ib))
    return E.loc[ok].reset_index(drop=True), ia[ok].astype(np.int64), ib[ok].astype(np.int64)


# ------------------------------------------------------------- core scan ---
def _zscore_rows(A):
    m = A.mean(axis=1, keepdims=True)
    s = A.std(axis=1, ddof=0, keepdims=True)
    s[s == 0] = 1.0
    return (A - m) / s


def edge_r(Z, ia, ib):
    """Pearson r for every (ia, ib) pair, Z already row-standardised (ddof=0)."""
    n = Z.shape[1]
    out = np.empty(ia.size, dtype=np.float64)
    for s in range(0, ia.size, CHUNK):
        e = min(s + CHUNK, ia.size)
        out[s:e] = np.einsum('ij,ij->i', Z[ia[s:e]], Z[ib[s:e]]) / n
    return out


def fisher_z_diff(r1, n1, r2, n2, eps=1e-12):
    """Two-sample Fisher-z test on correlation difference."""
    r1 = np.clip(r1, -1 + eps, 1 - eps)
    r2 = np.clip(r2, -1 + eps, 1 - eps)
    z1, z2 = np.arctanh(r1), np.arctanh(r2)
    se = np.sqrt(1.0 / (n1 - 3) + 1.0 / (n2 - 3))
    return (z1 - z2) / se


def scan(V, y, ia, ib, drop=None):
    """Return (Z, r_case, r_ctrl) for one grouping vector y (True = case).

    ``drop`` is a boolean edge mask (edges touching a gene with missing
    values); those edges are forced to Z = 0, replicating Step-06.
    """
    Za = _zscore_rows(V[:, y])
    Zn = _zscore_rows(V[:, ~y])
    ra = edge_r(Za, ia, ib)
    rn = edge_r(Zn, ia, ib)
    Z = fisher_z_diff(ra, int(y.sum()), rn, int((~y).sum()))
    if drop is not None:
        Z[drop] = 0.0
        ra[drop] = 0.0
        rn[drop] = 0.0
    return Z, ra, rn


def two_sided_p(Z):
    from scipy.stats import norm
    return 2.0 * norm.sf(np.abs(Z))


# ------------------------------------------------------- candidate sets ----
def load_combined(E):
    """Step-09 combined edge table reindexed onto the row order of ``E``."""
    D = pd.read_csv(os.path.join(BASE, '05_多重检验与候选裁决',
                                 'step09_综合排名与候选筛选',
                                 'hbtrc_pfc_all_edges_combined.csv'),
                    encoding='utf-8-sig')
    key_d = [f'{a}\t{b}' for a, b in zip(D['source'], D['target'])]
    key_e = [f'{a}\t{b}' for a, b in zip(E['source'], E['target'])]
    D.index = pd.Index(key_d, dtype=object)
    return D.reindex(pd.Index(key_e, dtype=object)).reset_index(drop=True)


def candidate_masks(E):
    """Nested candidate definitions, all aligned to the row order of ``E``.

    discovery : Bonferroni-significant in the primary full-sample scan  (5336)
    primary   : discovery AND all three APOE-robustness gates           (2426)
    core      : primary AND Bonferroni inside the APOE-low stratum      ( 809)
    step09    : the historical Step-09 list, i.e. APOE-low Bonferroni
                AND the three gates                                     (1289)
    """
    D = load_combined(E)
    strong = (D['candidate_tier'].to_numpy() == 'strong')
    disc = (D['p_unctrl'].to_numpy() < BONF_THR)
    low = D['pass_bonferroni'].fillna(False).to_numpy(bool)
    return {
        'discovery': disc,
        'primary': disc & strong,
        'core': disc & strong & low,
        'step09': low & strong,
    }, D


def load_candidates(E, level='primary'):
    m, D = candidate_masks(E)
    return m[level], D
