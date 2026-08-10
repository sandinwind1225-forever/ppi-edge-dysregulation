"""
Step 11 self-test: 独立验证验证集聚焦验证结果的关键数字.

验证项目:
  1. 产物文件存在
  2. CSV 列完整、行数合理
  3. p 值范围合法
  4. 各数据集有效边数符合预期
  5. 方向一致性标记为布尔值
  6. 抽样独立复算 r_AD / r_NO (np.corrcoef) 与主程序一致
"""
import os
import sys
import time
import numpy as np
import pandas as pd

BASE = r'g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动'
STEP_DIR = os.path.join(BASE, 'step11_验证集聚焦验证')
INTER_DIR = os.path.join(BASE, '指挥者和执行者交互区')
STEP10_DIR = os.path.join(BASE, 'step10_验证集数据准备')
START_TIME = time.time()


def log(msg):
    elapsed = time.time() - START_TIME
    print(f'[{elapsed:7.1f}s] {msg}', flush=True)


def check(name, condition, details=''):
    status = 'PASS' if condition else 'FAIL'
    print(f'  [{status}] {name}: {details}', flush=True)
    return condition


def main():
    log('Step 11 self-test starting')
    results = []

    csv_path = os.path.join(INTER_DIR, 'validation_candidate_results.csv')
    summary_path = os.path.join(INTER_DIR, 'replication_summary.txt')

    # ---- Test 1: 文件存在 ----
    log('\n--- Test 1: Output files exist ---')
    results.append(check('validation_candidate_results.csv exists', os.path.exists(csv_path)))
    results.append(check('replication_summary.txt exists', os.path.exists(summary_path)))

    # ---- Test 2: CSV 基本结构 ----
    log('\n--- Test 2: CSV structure ---')
    df = pd.read_csv(csv_path)
    required_cols = [
        'dataset', 'source', 'target', 'weight', 'discovery_r_ad', 'discovery_r_no',
        'n_ad', 'n_no', 'r_ad', 'r_no', 'Z_unctrl', 'p_unctrl',
        'r_ctrl_ad', 'r_ctrl_no', 'Z_ctrl', 'p_ctrl',
        'n_ad_low', 'n_no_low', 'r_ad_low', 'r_no_low', 'Z_strat_low', 'p_strat_low',
        'n_ad_high', 'n_no_high', 'r_ad_high', 'r_no_high', 'Z_strat_high', 'p_strat_high',
        'direction_consistent'
    ]
    missing = [c for c in required_cols if c not in df.columns]
    results.append(check('Required columns present', len(missing) == 0,
                         f'missing={missing}'))
    results.append(check('Rows > 0', len(df) > 0, f'rows={len(df)}'))

    # ---- Test 3: 数据集行数 ----
    log('\n--- Test 3: Per-dataset row counts ---')
    expected = {
        'HBTRC_Cerebellum': 100,
        'HBTRC_VisualCortex': 100,
        'GSE48350_all': 97,
        'GSE48350_EC': 97,
        'GSE5281_all': 97,
        'GSE5281_EC': 97,
    }
    for ds, exp in expected.items():
        actual = (df['dataset'] == ds).sum()
        results.append(check(f'{ds} row count', actual == exp,
                             f'actual={actual}, expected={exp}'))

    # ---- Test 4: p 值范围 ----
    log('\n--- Test 4: p-value ranges ---')
    for col in ['p_unctrl', 'p_ctrl', 'p_strat_low', 'p_strat_high']:
        vals = df[col].dropna()
        results.append(check(f'{col} in [0,1]',
                             (vals >= 0).all() and (vals <= 1).all(),
                             f'min={vals.min():.3e}, max={vals.max():.3e}'))

    # ---- Test 5: 方向一致性为布尔 ----
    log('\n--- Test 5: direction_consistent is boolean ---')
    results.append(check('direction_consistent dtype is bool',
                         df['direction_consistent'].dtype == bool,
                         f'dtype={df["direction_consistent"].dtype}'))

    # ---- Test 6: 抽样独立复算 r_AD / r_NO ----
    log('\n--- Test 6: Independent recompute of r_AD/r_NO (np.corrcoef) ---')
    # 每个数据集抽样 5 条边
    np.random.seed(42)
    datasets = df['dataset'].unique()
    max_diffs = []
    for ds in datasets:
        ds_df = df[df['dataset'] == ds].reset_index(drop=True)
        if len(ds_df) == 0:
            continue
        # 加载数据
        prefix = ds.lower().replace('_', '_')
        # 特殊处理数据集名到文件前缀
        prefix_map = {
            'HBTRC_Cerebellum': 'validation_hbtrc_cerebellum',
            'HBTRC_VisualCortex': 'validation_hbtrc_visualcortex',
            'GSE48350_all': 'validation_gse48350_all',
            'GSE48350_EC': 'validation_gse48350_ec',
            'GSE5281_all': 'validation_gse5281_all',
            'GSE5281_EC': 'validation_gse5281_ec',
        }
        prefix = prefix_map[ds]
        expr = pd.read_csv(os.path.join(STEP10_DIR, f'{prefix}_expr_gene.csv'), index_col=0)
        labels = pd.read_csv(os.path.join(STEP10_DIR, f'{prefix}_labels.csv'))
        apoe = pd.read_csv(os.path.join(STEP10_DIR, f'{prefix}_apoe_proxy.csv'))

        common = sorted(set(expr.index) & set(labels['sample_id']) & set(apoe['sample_id']))
        expr_c = expr.loc[common]
        lbl_c = labels.set_index('sample_id').loc[common]
        apoe_c = apoe.set_index('sample_id').loc[common]['eps4_proxy']

        ad_samples = lbl_c.index[lbl_c['group'] == 'AD'].tolist()
        no_samples = lbl_c.index[lbl_c['group'] == 'Normal'].tolist()

        n_sample = min(5, len(ds_df))
        sampled = ds_df.sample(n=n_sample, random_state=42)
        for _, row in sampled.iterrows():
            source, target = row['source'], row['target']
            if source not in expr_c.columns or target not in expr_c.columns:
                continue
            x_ad = expr_c.loc[ad_samples, source].values
            y_ad = expr_c.loc[ad_samples, target].values
            x_no = expr_c.loc[no_samples, source].values
            y_no = expr_c.loc[no_samples, target].values

            def corr(x, y):
                m = ~(np.isnan(x) | np.isnan(y))
                if m.sum() < 3:
                    return np.nan
                return np.corrcoef(x[m], y[m])[0, 1]

            r_ad_ref = corr(x_ad, y_ad)
            r_no_ref = corr(x_no, y_no)
            if not np.isnan(r_ad_ref):
                max_diffs.append(abs(row['r_ad'] - r_ad_ref))
            if not np.isnan(r_no_ref):
                max_diffs.append(abs(row['r_no'] - r_no_ref))

    if max_diffs:
        max_diff = max(max_diffs)
        results.append(check('Independent r recompute max diff',
                             max_diff < 1e-10,
                             f'max_diff={max_diff:.2e}'))
    else:
        results.append(check('Independent r recompute max diff', False, 'no valid samples'))

    # ---- Test 7: 偏相关方向一致性自检 ----
    log('\n--- Test 7: Partial correlation does not flip signs arbitrarily ---')
    # 在控制 APOE 后, r_ctrl 与 r_unctrl 应高度相关 (不会系统性反向)
    # 仅检查两者同号比例显著 > 0.5
    valid = df.dropna(subset=['r_ad', 'r_ctrl_ad'])
    same_sign_ad = ((valid['r_ad'] * valid['r_ctrl_ad']) > 0).sum()
    total_ad = len(valid)
    results.append(check('r_ctrl_AD same sign as r_AD > 50%',
                         total_ad > 0 and same_sign_ad / total_ad > 0.5,
                         f'{same_sign_ad}/{total_ad} ({100*same_sign_ad/total_ad:.1f}%)'))

    # ---- 总结 ----
    log('\n' + '='*60)
    n_pass = sum(results)
    n_total = len(results)
    log(f'Step 11 self-test: {n_pass}/{n_total} passed')
    log('='*60)

    if n_pass < n_total:
        sys.exit(1)
    sys.exit(0)


if __name__ == '__main__':
    main()
