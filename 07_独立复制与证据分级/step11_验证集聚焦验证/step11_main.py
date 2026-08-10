"""
Step 11 (v3.0): 验证集聚焦验证（仅测试 Top 候选边）

在 Step 10 准备好的验证集上，只对 Step 9 的 discovery_top_candidates.csv
做 Fisher-z 检验、APOE 代理偏相关控制、APOE 代理分层控制，验证候选边
在独立/跨脑区数据中的复制情况。

输出:
  - 交互区/validation_candidate_results.csv
  - 交互区/replication_summary.txt
  - step11_验证集聚焦验证/step11_runtime_report.txt
"""
import os
import time
import pandas as pd
import numpy as np
from scipy import stats

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
STEP_DIR = os.path.join(BASE, "step11_验证集聚焦验证")
INTER_DIR = os.path.join(BASE, "指挥者和执行者交互区")
STEP10_DIR = os.path.join(BASE, "step10_验证集数据准备")
CANDIDATES = os.path.join(BASE, "step09_综合排名与候选筛选", "discovery_top_candidates.csv")

os.makedirs(STEP_DIR, exist_ok=True)
os.makedirs(INTER_DIR, exist_ok=True)

OUT_CSV = os.path.join(INTER_DIR, "validation_candidate_results.csv")
OUT_SUMMARY = os.path.join(INTER_DIR, "replication_summary.txt")
OUT_REPORT = os.path.join(STEP_DIR, "step11_runtime_report.txt")

# 验证集列表: (dataset_name, prefix)
DATASETS = [
    ("HBTRC_Cerebellum", "validation_hbtrc_cerebellum"),
    ("HBTRC_VisualCortex", "validation_hbtrc_visualcortex"),
    ("GSE48350_all", "validation_gse48350_all"),
    ("GSE48350_EC", "validation_gse48350_ec"),
    ("GSE5281_all", "validation_gse5281_all"),
    ("GSE5281_EC", "validation_gse5281_ec"),
]

# Fisher-z 最少样本要求 (n-3>0)
MIN_N = 4

START_TIME = time.time()


def log(msg):
    elapsed = time.time() - START_TIME
    line = f"[{elapsed:7.1f}s] {msg}"
    print(line, flush=True)
    with open(OUT_REPORT, 'a', encoding='utf-8') as f:
        f.write(line + "\n")


def fisher_z_test(r_ad, n_ad, r_no, n_no):
    """Fisher z 变换检验两组 Pearson r 是否显著不同 (与 Step 6/7/8 一致)."""
    # 样本不足时返回 p=1
    if n_ad < MIN_N or n_no < MIN_N:
        return np.nan, 1.0
    r_ad_c = np.clip(r_ad, -0.999999, 0.999999)
    r_no_c = np.clip(r_no, -0.999999, 0.999999)
    z_ad = np.arctanh(r_ad_c)
    z_no = np.arctanh(r_no_c)
    se = np.sqrt(1.0 / (n_ad - 3) + 1.0 / (n_no - 3))
    Z = (z_ad - z_no) / se
    p = 2 * (1 - stats.norm.cdf(np.abs(Z)))
    return Z, p


def pearson_r(x, y):
    """用 np.corrcoef 计算 Pearson r (项目记忆: 必须独立交叉验证)."""
    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() < 3:
        return np.nan
    return np.corrcoef(x[mask], y[mask])[0, 1]


def partial_corr_r(x, y, cov):
    """控制 cov 后计算 x,y 的 Pearson r (显式残差化 + np.corrcoef)."""
    mask = ~(np.isnan(x) | np.isnan(y) | np.isnan(cov))
    if mask.sum() < 4:
        return np.nan
    x_, y_, c_ = x[mask], y[mask], cov[mask]
    xc = x_ - x_.mean()
    yc = y_ - y_.mean()
    cc = c_ - c_.mean()
    cov_ss = (cc * cc).sum()
    if cov_ss < 1e-12:
        return np.nan
    bx = (xc * cc).sum() / cov_ss
    by = (yc * cc).sum() / cov_ss
    x_res = xc - bx * cc
    y_res = yc - by * cc
    return np.corrcoef(x_res, y_res)[0, 1]


def compute_edge_stats(expr_df, labels_df, apoe_df, source, target, disc_r_ad, disc_r_no):
    """
    对单条边在单个验证集上计算所有统计量.

    expr_df: samples x genes (DataFrame)
    labels_df: sample_id, group
    apoe_df: sample_id, eps4_proxy
    """
    # 样本对齐
    common = sorted(set(expr_df.index) & set(labels_df['sample_id']) & set(apoe_df['sample_id']))
    expr_c = expr_df.loc[common]
    lbl_c = labels_df.set_index('sample_id').loc[common]
    apoe_c = apoe_df.set_index('sample_id').loc[common]['eps4_proxy']

    ad_mask = lbl_c['group'] == 'AD'
    no_mask = lbl_c['group'] == 'Normal'
    ad_samples = lbl_c.index[ad_mask].tolist()
    no_samples = lbl_c.index[no_mask].tolist()

    n_ad = len(ad_samples)
    n_no = len(no_samples)

    # 基因存在性检查
    if source not in expr_c.columns or target not in expr_c.columns:
        return None

    # 提取表达
    x_ad = expr_c.loc[ad_samples, source].values.astype(float)
    y_ad = expr_c.loc[ad_samples, target].values.astype(float)
    x_no = expr_c.loc[no_samples, source].values.astype(float)
    y_no = expr_c.loc[no_samples, target].values.astype(float)

    # APOE 协变量
    cov_ad = apoe_c.loc[ad_samples].values.astype(float)
    cov_no = apoe_c.loc[no_samples].values.astype(float)

    # 未控制
    r_ad = pearson_r(x_ad, y_ad)
    r_no = pearson_r(x_no, y_no)
    Z_unctrl, p_unctrl = fisher_z_test(r_ad, n_ad, r_no, n_no)

    # 偏相关控制
    r_ctrl_ad = partial_corr_r(x_ad, y_ad, cov_ad)
    r_ctrl_no = partial_corr_r(x_no, y_no, cov_no)
    Z_ctrl, p_ctrl = fisher_z_test(r_ctrl_ad, n_ad, r_ctrl_no, n_no)

    # 分层: 全样本 APOE 中位数二分
    median_apoe = apoe_c.median()
    low_mask = apoe_c < median_apoe
    high_mask = ~low_mask

    ad_low = lbl_c.index[ad_mask & low_mask].tolist()
    no_low = lbl_c.index[no_mask & low_mask].tolist()
    ad_high = lbl_c.index[ad_mask & high_mask].tolist()
    no_high = lbl_c.index[no_mask & high_mask].tolist()

    n_ad_low = len(ad_low)
    n_no_low = len(no_low)
    n_ad_high = len(ad_high)
    n_no_high = len(no_high)

    if n_ad_low >= MIN_N and n_no_low >= MIN_N:
        r_ad_low = pearson_r(expr_c.loc[ad_low, source].values.astype(float),
                             expr_c.loc[ad_low, target].values.astype(float))
        r_no_low = pearson_r(expr_c.loc[no_low, source].values.astype(float),
                             expr_c.loc[no_low, target].values.astype(float))
        Z_low, p_low = fisher_z_test(r_ad_low, n_ad_low, r_no_low, n_no_low)
    else:
        r_ad_low = r_no_low = np.nan
        Z_low = np.nan
        p_low = 1.0

    if n_ad_high >= MIN_N and n_no_high >= MIN_N:
        r_ad_high = pearson_r(expr_c.loc[ad_high, source].values.astype(float),
                              expr_c.loc[ad_high, target].values.astype(float))
        r_no_high = pearson_r(expr_c.loc[no_high, source].values.astype(float),
                              expr_c.loc[no_high, target].values.astype(float))
        Z_high, p_high = fisher_z_test(r_ad_high, n_ad_high, r_no_high, n_no_high)
    else:
        r_ad_high = r_no_high = np.nan
        Z_high = np.nan
        p_high = 1.0

    # 方向一致性: (r_AD - r_NO) 与发现集同号
    disc_dir = disc_r_ad - disc_r_no
    val_dir_unctrl = (r_ad if not np.isnan(r_ad) else 0) - (r_no if not np.isnan(r_no) else 0)
    direction_consistent = (disc_dir * val_dir_unctrl) > 0

    return {
        'n_ad': n_ad, 'n_no': n_no,
        'r_ad': r_ad, 'r_no': r_no,
        'Z_unctrl': Z_unctrl, 'p_unctrl': p_unctrl,
        'r_ctrl_ad': r_ctrl_ad, 'r_ctrl_no': r_ctrl_no,
        'Z_ctrl': Z_ctrl, 'p_ctrl': p_ctrl,
        'n_ad_low': n_ad_low, 'n_no_low': n_no_low,
        'r_ad_low': r_ad_low, 'r_no_low': r_no_low,
        'Z_strat_low': Z_low, 'p_strat_low': p_low,
        'n_ad_high': n_ad_high, 'n_no_high': n_no_high,
        'r_ad_high': r_ad_high, 'r_no_high': r_no_high,
        'Z_strat_high': Z_high, 'p_strat_high': p_high,
        'direction_consistent': direction_consistent,
    }


def main():
    # 清空 runtime report
    with open(OUT_REPORT, 'w', encoding='utf-8') as f:
        f.write("Step 11 runtime report\n")
        f.write("=" * 70 + "\n")

    log("Step 11: 验证集聚焦验证")
    log("=" * 70)

    # 加载候选边
    log(f"[1/3] 加载候选边: {CANDIDATES}")
    candidates = pd.read_csv(CANDIDATES)
    log(f"  候选边总数: {len(candidates):,}")
    log(f"  列: {list(candidates.columns)}")

    # 发现集参考列名
    disc_r_ad_col = 'r_AD'
    disc_r_no_col = 'r_NO'

    all_results = []
    summary_lines = []
    summary_lines.append("=" * 70)
    summary_lines.append("Step 11 Replication Summary")
    summary_lines.append("=" * 70)
    summary_lines.append(f"Discovery candidates: {len(candidates):,}")
    summary_lines.append("")

    # 逐个验证集计算
    log("[2/3] 开始在各验证集上计算候选边...")
    for ds_name, prefix in DATASETS:
        log(f"\n=== Dataset: {ds_name} ===")
        expr_path = os.path.join(STEP10_DIR, f"{prefix}_expr_gene.csv")
        lbl_path = os.path.join(STEP10_DIR, f"{prefix}_labels.csv")
        apoe_path = os.path.join(STEP10_DIR, f"{prefix}_apoe_proxy.csv")

        expr = pd.read_csv(expr_path, index_col=0)
        labels = pd.read_csv(lbl_path)
        apoe = pd.read_csv(apoe_path)

        log(f"  expr: {expr.shape}, labels: {len(labels)}, apoe: {len(apoe)}")
        grp_counts = labels['group'].value_counts().to_dict()
        log(f"  group: {grp_counts}")

        dataset_rows = []
        n_valid = 0
        n_missing = 0
        n_dir_consistent = 0
        n_unctrl_sig = 0
        n_ctrl_sig = 0
        n_strat_low_sig = 0
        n_strat_high_sig = 0
        n_replicated = 0  # 方向一致 & (p_unctrl<0.05 or p_ctrl<0.05 or p_strat_low<0.05)

        for idx, row in candidates.iterrows():
            source = row['source']
            target = row['target']
            disc_r_ad = row[disc_r_ad_col]
            disc_r_no = row[disc_r_no_col]

            stats_dict = compute_edge_stats(expr, labels, apoe, source, target, disc_r_ad, disc_r_no)

            if stats_dict is None:
                n_missing += 1
                continue

            n_valid += 1
            if stats_dict['direction_consistent']:
                n_dir_consistent += 1
            if stats_dict['p_unctrl'] < 0.05:
                n_unctrl_sig += 1
            if stats_dict['p_ctrl'] < 0.05:
                n_ctrl_sig += 1
            if stats_dict['p_strat_low'] < 0.05:
                n_strat_low_sig += 1
            if stats_dict['p_strat_high'] < 0.05:
                n_strat_high_sig += 1
            if (stats_dict['direction_consistent'] and
                (stats_dict['p_unctrl'] < 0.05 or stats_dict['p_ctrl'] < 0.05 or stats_dict['p_strat_low'] < 0.05)):
                n_replicated += 1

            dataset_rows.append({
                'dataset': ds_name,
                'source': source,
                'target': target,
                'weight': row.get('weight', np.nan),
                'discovery_r_ad': disc_r_ad,
                'discovery_r_no': disc_r_no,
                **stats_dict
            })

            # 进度显示
            if (idx + 1) % 100 == 0 or idx == len(candidates) - 1:
                pct = (idx + 1) / len(candidates) * 100
                log(f"  progress: {idx + 1}/{len(candidates)} ({pct:.1f}%)")

        all_results.extend(dataset_rows)

        # 汇总
        replication_rate = n_replicated / n_valid * 100 if n_valid > 0 else 0
        summary_lines.append(f"Dataset: {ds_name}")
        summary_lines.append(f"  Valid edges (both genes present): {n_valid}/{len(candidates)}")
        summary_lines.append(f"  Missing genes: {n_missing}")
        summary_lines.append(f"  Direction consistent: {n_dir_consistent} ({100*n_dir_consistent/n_valid:.1f}%)")
        summary_lines.append(f"  p_unctrl < 0.05: {n_unctrl_sig} ({100*n_unctrl_sig/n_valid:.1f}%)")
        summary_lines.append(f"  p_ctrl   < 0.05: {n_ctrl_sig} ({100*n_ctrl_sig/n_valid:.1f}%)")
        summary_lines.append(f"  p_strat_low < 0.05: {n_strat_low_sig} ({100*n_strat_low_sig/n_valid:.1f}%)")
        summary_lines.append(f"  p_strat_high < 0.05: {n_strat_high_sig} ({100*n_strat_high_sig/n_valid:.1f}%)")
        summary_lines.append(f"  Replicated (direction consistent & any p<0.05): {n_replicated} ({replication_rate:.1f}%)")
        summary_lines.append("")

    # 输出 CSV
    log("\n[3/3] 写入结果...")
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')
    log(f"  写出: {OUT_CSV} ({len(results_df):,} rows)")

    # 输出 summary
    summary_text = "\n".join(summary_lines)
    with open(OUT_SUMMARY, 'w', encoding='utf-8') as f:
        f.write(summary_text + "\n")
    log(f"  写出: {OUT_SUMMARY}")

    # 跨数据集汇总
    log("\n跨数据集复制统计:")
    cross = results_df.groupby('dataset').agg(
        n_valid=('p_unctrl', 'size'),
        dir_consistent=('direction_consistent', 'sum'),
        p_unctrl_sig=('p_unctrl', lambda x: (x < 0.05).sum()),
        p_ctrl_sig=('p_ctrl', lambda x: (x < 0.05).sum()),
        p_strat_low_sig=('p_strat_low', lambda x: (x < 0.05).sum()),
        p_strat_high_sig=('p_strat_high', lambda x: (x < 0.05).sum()),
    ).reset_index()
    log(cross.to_string(index=False))

    log("\n" + "=" * 70)
    log("Step 11 done.")


if __name__ == '__main__':
    main()
