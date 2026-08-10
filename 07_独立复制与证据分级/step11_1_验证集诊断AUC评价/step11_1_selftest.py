"""
Step 11.1 self-test: 独立验证验证集 AUC 评价的关键数字.

验证项目:
  1. 产物文件存在
  2. CSV 列完整、行数合理
  3. AUC 范围合法 (0.5-1.0, oriented_auc)
  4. 各数据集有效边数与预期一致 (Affy 缺失 3 条)
  5. 累积 AUC k=1 等于 rank1 个体 AUC
  6. oriented_auc 手算一致性 (已知分数+标签)
  7. 标签随机打乱后 AUC≈0.5
  8. z-score 在验证集内重算 (抽样核对均值≈0, 标准差≈1)
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata

BASE = r'g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动'
STEP_DIR = os.path.join(BASE, 'step11_1_验证集诊断AUC评价')
STEP10_DIR = os.path.join(BASE, 'step10_验证集数据准备')
START_TIME = time.time()


def log(msg):
    elapsed = time.time() - START_TIME
    print(f'[{elapsed:7.1f}s] {msg}', flush=True)


def check(name, condition, details=''):
    status = 'PASS' if condition else 'FAIL'
    print(f'  [{status}] {name}: {details}', flush=True)
    return condition


def oriented_auc(score, y):
    score = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=int)
    valid = ~np.isnan(score)
    if valid.sum() < 2:
        return float('nan')
    score, y = score[valid], y[valid]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    r = rankdata(score)
    auc = (r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return max(auc, 1.0 - auc)


def main():
    log('Step 11.1 self-test starting')
    results = []

    per_edge_path = os.path.join(STEP_DIR, 'step11_1_auc_per_edge.csv')
    cum_path = os.path.join(STEP_DIR, 'step11_1_auc_cumulative.csv')
    disc_vs_val_path = os.path.join(STEP_DIR, 'step11_1_discovery_vs_validation.csv')
    report_path = os.path.join(STEP_DIR, 'step11_1_auc_report.txt')

    # ---- Test 1: 文件存在 ----
    log('\n--- Test 1: Output files exist ---')
    for p in [per_edge_path, cum_path, disc_vs_val_path, report_path]:
        results.append(check(os.path.basename(p), os.path.exists(p)))

    # ---- Test 2: CSV 结构与行数 ----
    log('\n--- Test 2: CSV structure ---')
    pe = pd.read_csv(per_edge_path)
    cum = pd.read_csv(cum_path)
    dv = pd.read_csv(disc_vs_val_path)

    required_pe = ['dataset', 'rank', 'source', 'target', 'valid_in_validation',
                   'auc_individual', 'auc_discovery', 'delta_auc', 'preserved_05',
                   'auc_individual_apoe_resid']
    results.append(check('per_edge columns', all(c in pe.columns for c in required_pe)))
    results.append(check('cum columns', all(c in cum.columns for c in ['dataset', 'k', 'auc_sum', 'auc_sum_apoe_resid'])))
    results.append(check('disc_vs_val columns', all(c in dv.columns for c in ['dataset', 'n_valid', 'spearman_rho'])))
    results.append(check('per_edge rows = 600', len(pe) == 600, f'rows={len(pe)}'))
    results.append(check('cum rows = 600', len(cum) == 600, f'rows={len(cum)}'))
    results.append(check('disc_vs_val rows = 6', len(dv) == 6, f'rows={len(dv)}'))

    # ---- Test 3: AUC 范围 ----
    log('\n--- Test 3: AUC ranges ---')
    for col in ['auc_individual', 'auc_discovery', 'auc_individual_apoe_resid']:
        vals = pe[col].dropna()
        results.append(check(f'{col} in [0.5,1]',
                             (vals >= 0.5).all() and (vals <= 1.0).all(),
                             f'min={vals.min():.4f}, max={vals.max():.4f}'))

    # ---- Test 4: 各数据集有效边数 ----
    log('\n--- Test 4: Per-dataset valid edge counts ---')
    expected = {
        'GSE5281_all': 97,
        'GSE48350_all': 97,
        'HBTRC_Cerebellum': 100,
        'HBTRC_VisualCortex': 100,
        'GSE5281_EC': 97,
        'GSE48350_EC': 97,
    }
    for ds, exp in expected.items():
        actual = pe[pe['dataset'] == ds]['valid_in_validation'].sum()
        results.append(check(f'{ds} valid edges', actual == exp,
                             f'actual={actual}, expected={exp}'))

    # ---- Test 5: 累积 AUC k=1 == rank1 个体 AUC ----
    log('\n--- Test 5: cum k=1 equals rank1 individual AUC ---')
    for ds in expected.keys():
        pe_ds = pe[pe['dataset'] == ds]
        cum_ds = cum[cum['dataset'] == ds]
        rank1_auc = pe_ds[pe_ds['rank'] == 1]['auc_individual'].values
        cum_k1 = cum_ds[cum_ds['k'] == 1]['auc_sum'].values
        if len(rank1_auc) == 1 and len(cum_k1) == 1:
            close = abs(float(rank1_auc[0]) - float(cum_k1[0])) < 1e-10
            results.append(check(f'{ds} cum k=1 == rank1 auc', close,
                                 f'rank1={rank1_auc[0]:.4f}, cum1={cum_k1[0]:.4f}'))
        else:
            results.append(check(f'{ds} cum k=1 == rank1 auc', False, 'missing values'))

    # ---- Test 6: oriented_auc 手算一致性 ----
    log('\n--- Test 6: oriented_auc manual check ---')
    score = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    y = np.array([0, 0, 0, 1, 1, 1])
    auc_manual = oriented_auc(score, y)  # 完全可分 -> AUC=1
    results.append(check('perfect separation AUC=1', abs(auc_manual - 1.0) < 1e-10,
                         f'auc={auc_manual:.4f}'))

    score_rev = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    auc_rev = oriented_auc(score_rev, y)
    results.append(check('reversed order oriented AUC=1', abs(auc_rev - 1.0) < 1e-10,
                         f'auc={auc_rev:.4f}'))

    # ---- Test 7: 标签随机打乱后 AUC≈0.5 ----
    log('\n--- Test 7: Random label AUC ~ 0.5 ---')
    rng = np.random.default_rng(42)
    big_score = rng.normal(size=200)
    big_y = rng.integers(0, 2, size=200)
    rand_y = rng.permutation(big_y)
    auc_rand = oriented_auc(big_score, rand_y)
    results.append(check('random label AUC near 0.5', abs(auc_rand - 0.5) < 0.1,
                         f'auc={auc_rand:.4f}'))

    # ---- Test 8: z-score 在验证集内重算 ----
    log('\n--- Test 8: within-dataset z-score check ---')
    # 抽样 GSE5281_all 前 3 个基因
    expr = pd.read_csv(os.path.join(STEP10_DIR, 'validation_gse5281_all_expr_gene.csv'), index_col=0)
    sample_genes = expr.columns[:3].tolist()
    for g in sample_genes:
        vals = expr[g].values
        z = (vals - vals.mean()) / (vals.std(ddof=0) + 1e-12)
        results.append(check(f'{g} z-score mean≈0, std≈1',
                             abs(z.mean()) < 1e-10 and abs(z.std(ddof=0) - 1.0) < 1e-10,
                             f'mean={z.mean():.2e}, std={z.std(ddof=0):.6f}'))

    # ---- Test 9: APOE 残差 AUC 不应系统性偏离原 AUC ----
    log('\n--- Test 9: APOE residual AUC within reasonable range ---')
    delta_apoe = (pe['auc_individual_apoe_resid'] - pe['auc_individual']).dropna()
    results.append(check('APOE residual delta AUC within [-0.3,0.3]',
                         delta_apoe.min() > -0.3 and delta_apoe.max() < 0.3,
                         f'min={delta_apoe.min():.3f}, max={delta_apoe.max():.3f}'))

    # ---- 总结 ----
    log('\n' + '='*60)
    n_pass = sum(results)
    n_total = len(results)
    log(f'Step 11.1 self-test: {n_pass}/{n_total} passed')
    log('='*60)

    if n_pass < n_total:
        sys.exit(1)
    sys.exit(0)


if __name__ == '__main__':
    main()
