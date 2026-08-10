"""
Step 11.1 (v3.0): 验证集诊断 AUC 评价（迁移自 Step 9.1）

把 Step 9.1 在发现集做的「每条 Top 边作为 AD/非AD 诊断标志物的 ROC-AUC 评价」
原样迁移到 6 套验证集，并与发现集 AUC 直接比对（delta + Spearman 秩相关）。

输出:
  - step11_1_auc_per_edge.csv
  - step11_1_auc_cumulative.csv
  - step11_1_discovery_vs_validation.csv
  - step11_1_auc_report.txt
  - step11_1_auc_scatter.png
  - step11_1_auc_curve.png
"""
import os
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
STEP_DIR = os.path.join(BASE, "step11_1_验证集诊断AUC评价")
STEP10_DIR = os.path.join(BASE, "step10_验证集数据准备")
STEP09_DIR = os.path.join(BASE, "step09_综合排名与候选筛选")
STEP091_DIR = os.path.join(BASE, "step09_1_诊断效力AUC评价")

CANDIDATES = os.path.join(STEP09_DIR, "discovery_top_candidates.csv")
DISC_AUC = os.path.join(STEP091_DIR, "step09_1_auc_per_edge.csv")

os.makedirs(STEP_DIR, exist_ok=True)

OUT_PER_EDGE = os.path.join(STEP_DIR, "step11_1_auc_per_edge.csv")
OUT_CUM = os.path.join(STEP_DIR, "step11_1_auc_cumulative.csv")
OUT_DISC_VS_VAL = os.path.join(STEP_DIR, "step11_1_discovery_vs_validation.csv")
OUT_REPORT = os.path.join(STEP_DIR, "step11_1_auc_report.txt")
OUT_SCATTER = os.path.join(STEP_DIR, "step11_1_auc_scatter.png")
OUT_CURVE = os.path.join(STEP_DIR, "step11_1_auc_curve.png")

DATASETS = [
    ("GSE5281_all", "validation_gse5281_all"),
    ("GSE48350_all", "validation_gse48350_all"),
    ("HBTRC_Cerebellum", "validation_hbtrc_cerebellum"),
    ("HBTRC_VisualCortex", "validation_hbtrc_visualcortex"),
    ("GSE5281_EC", "validation_gse5281_ec"),
    ("GSE48350_EC", "validation_gse48350_ec"),
]

START_TIME = time.time()


def log(msg):
    elapsed = time.time() - START_TIME
    line = f"[{elapsed:7.1f}s] {msg}"
    print(line, flush=True)


def oriented_auc(score, y):
    """Mann-Whitney AUC (方向无关, 取 max(auc,1-auc)). scipy rankdata, 无需 sklearn."""
    score = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=int)
    valid = ~(np.isnan(score))
    if valid.sum() < 2:
        return float('nan')
    score = score[valid]
    y = y[valid]
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    r = rankdata(score)
    auc = (r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return max(auc, 1.0 - auc)


def zscore_within(X):
    """对样本×基因矩阵按基因（列）做 z-score."""
    X = np.asarray(X, dtype=float)
    mu = np.nanmean(X, axis=0, keepdims=True)
    sigma = np.nanstd(X, axis=0, keepdims=True)
    return (X - mu) / (sigma + 1e-12)


def residualize_apoe(X, apoe):
    """对每列基因表达线性回归去掉 apoe 效应. X: samples x genes."""
    X = np.asarray(X, dtype=float)
    apoe = np.asarray(apoe, dtype=float)
    apoe_c = apoe - np.nanmean(apoe)
    apoe_ss = np.nansum(apoe_c ** 2)
    if apoe_ss < 1e-12:
        return X
    # beta per gene
    beta = np.nansum(X * apoe_c[:, None], axis=0) / apoe_ss
    X_res = X - np.outer(apoe_c, beta)
    return X_res


def evaluate_dataset(ds_name, prefix, edges_sorted, disc_auc_df):
    """对单个验证集计算所有 AUC 指标."""
    log(f"\n=== Dataset: {ds_name} ===")
    expr = pd.read_csv(os.path.join(STEP10_DIR, f"{prefix}_expr_gene.csv"), index_col=0)
    labels = pd.read_csv(os.path.join(STEP10_DIR, f"{prefix}_labels.csv"))
    apoe = pd.read_csv(os.path.join(STEP10_DIR, f"{prefix}_apoe_proxy.csv"))

    # 样本对齐
    common = sorted(set(expr.index) & set(labels['sample_id']) & set(apoe['sample_id']))
    expr = expr.loc[common]
    labels = labels.set_index('sample_id').loc[common]
    apoe = apoe.set_index('sample_id').loc[common]['eps4_proxy']

    y = (labels['group'] == 'AD').astype(int).values
    log(f"  expr: {expr.shape}, AD={int(y.sum())}, Normal={int((1-y).sum())}")

    genes = expr.columns.tolist()
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    # 原始 z-score
    Xz = zscore_within(expr.values)
    # APOE 残差化后 z-score
    Xz_apoe = zscore_within(residualize_apoe(expr.values, apoe.values))

    K = len(edges_sorted)
    ind_auc = np.full(K, np.nan)
    ind_auc_apoe = np.full(K, np.nan)
    valid_flag = np.full(K, False)
    F_list = []
    F_apoe_list = []

    for k, (_, row) in enumerate(edges_sorted.iterrows()):
        a, b = row['source'], row['target']
        if a not in gene_to_idx or b not in gene_to_idx:
            F_list.append(None)
            F_apoe_list.append(None)
            continue
        ia, ib = gene_to_idx[a], gene_to_idx[b]
        f = Xz[:, ia] * Xz[:, ib]
        f_apoe = Xz_apoe[:, ia] * Xz_apoe[:, ib]
        F_list.append(f)
        F_apoe_list.append(f_apoe)
        ind_auc[k] = oriented_auc(f, y)
        ind_auc_apoe[k] = oriented_auc(f_apoe, y)
        valid_flag[k] = True

    # 累积 AUC: 按发现集 rank 顺序逐条累加
    cum_auc = np.full(K, np.nan)
    cum_auc_apoe = np.full(K, np.nan)
    run = np.zeros(len(y), dtype=float)
    run_apoe = np.zeros(len(y), dtype=float)
    for k in range(K):
        if F_list[k] is not None:
            run += F_list[k]
            run_apoe += F_apoe_list[k]
        cum_auc[k] = oriented_auc(run, y)
        cum_auc_apoe[k] = oriented_auc(run_apoe, y)

    # 与发现集 AUC 对齐
    merged = pd.merge(
        edges_sorted[['source', 'target']].reset_index(drop=True).assign(rank=lambda x: x.index + 1),
        disc_auc_df[['source', 'target', 'auc_individual']].rename(columns={'auc_individual': 'auc_discovery'}),
        on=['source', 'target'],
        how='left'
    )
    merged['auc_individual'] = ind_auc
    merged['auc_individual_apoe_resid'] = ind_auc_apoe
    merged['delta_auc'] = merged['auc_individual'] - merged['auc_discovery']
    merged['preserved_05'] = merged['auc_individual'] > 0.5
    merged['dataset'] = ds_name
    merged['valid_in_validation'] = valid_flag

    # 累积表
    cum_df = pd.DataFrame({
        'dataset': ds_name,
        'k': np.arange(1, K + 1),
        'auc_sum': cum_auc,
        'auc_sum_apoe_resid': cum_auc_apoe,
    })

    # 发现集比对汇总
    valid_mask = valid_flag & (~np.isnan(merged['auc_individual'].values)) & (~np.isnan(merged['auc_discovery'].values))
    disc_vals = merged.loc[valid_mask, 'auc_discovery'].values
    val_vals = merged.loc[valid_mask, 'auc_individual'].values
    if len(disc_vals) >= 3:
        rho, p_spearman = spearmanr(disc_vals, val_vals)
    else:
        rho, p_spearman = np.nan, np.nan

    summary = {
        'dataset': ds_name,
        'n_valid': int(valid_mask.sum()),
        'n_missing': int((~valid_flag).sum()),
        'mean_auc_val': float(np.nanmean(val_vals)) if len(val_vals) > 0 else np.nan,
        'mean_auc_disc': float(np.nanmean(disc_vals)) if len(disc_vals) > 0 else np.nan,
        'mean_delta': float(np.nanmean(merged['delta_auc'].values)) if len(merged) > 0 else np.nan,
        'n_val_gt_05': int((val_vals > 0.5).sum()),
        'n_val_gt_06': int((val_vals > 0.6).sum()),
        'spearman_rho': float(rho),
        'spearman_p': float(p_spearman),
        'cum_auc_top100': float(cum_auc[-1]),
        'cum_auc_apoe_resid_top100': float(cum_auc_apoe[-1]),
    }

    return merged, cum_df, summary


def main():
    # 清空报告
    with open(OUT_REPORT, 'w', encoding='utf-8') as f:
        f.write("Step 11.1 验证集诊断 AUC 评价报告\n")
        f.write("=" * 70 + "\n")

    log("Step 11.1: 验证集诊断 AUC 评价")
    log("=" * 70)

    # 加载候选边（按 rank_combined 升序）
    log("[1/4] 加载候选边与发现集 AUC")
    top = pd.read_csv(CANDIDATES).sort_values('rank_combined').reset_index(drop=True)
    edges_sorted = top.head(100)[['source', 'target', 'rank_combined']].copy()
    log(f"  Top 候选边: {len(edges_sorted)}")

    disc_auc = pd.read_csv(DISC_AUC)
    log(f"  发现集 AUC: {len(disc_auc)} rows")

    # 逐个验证集计算
    log("[2/4] 在验证集上计算 AUC...")
    all_per_edge = []
    all_cum = []
    summaries = []
    for ds_name, prefix in DATASETS:
        pe, cu, su = evaluate_dataset(ds_name, prefix, edges_sorted, disc_auc)
        all_per_edge.append(pe)
        all_cum.append(cu)
        summaries.append(su)

    # 合并输出
    log("\n[3/4] 写入 CSV...")
    per_edge_df = pd.concat(all_per_edge, ignore_index=True)
    # 调整列顺序
    col_order = ['dataset', 'rank', 'source', 'target', 'valid_in_validation',
                 'auc_individual', 'auc_discovery', 'delta_auc', 'preserved_05',
                 'auc_individual_apoe_resid']
    per_edge_df = per_edge_df[col_order]
    per_edge_df.to_csv(OUT_PER_EDGE, index=False, encoding='utf-8-sig')
    log(f"  {OUT_PER_EDGE} ({len(per_edge_df)} rows)")

    cum_df = pd.concat(all_cum, ignore_index=True)
    cum_df.to_csv(OUT_CUM, index=False, encoding='utf-8-sig')
    log(f"  {OUT_CUM} ({len(cum_df)} rows)")

    disc_vs_val = pd.DataFrame(summaries)
    disc_vs_val.to_csv(OUT_DISC_VS_VAL, index=False, encoding='utf-8-sig')
    log(f"  {OUT_DISC_VS_VAL}")

    # 文字报告
    log("\n[4/4] 写入文字报告与图表...")
    report_lines = []
    report_lines.append("Step 11.1 验证集诊断 AUC 评价报告")
    report_lines.append("=" * 70)
    report_lines.append("")
    report_lines.append("方法:")
    report_lines.append("  - 候选边: discovery_top_candidates.csv top100, 按 rank_combined 升序")
    report_lines.append("  - 边特征: f_i = z(a)_i * z(b)_i, 其中 z-score 在每个验证集内重算")
    report_lines.append("  - 标签: group=='AD' → 1, group=='Normal' → 0")
    report_lines.append("  - AUC: oriented_auc = max(auc, 1-auc), Mann-Whitney (scipy rankdata)")
    report_lines.append("  - 累积: 按发现集 rank 顺序 sum(top1..topk), 每 k 算 AUC")
    report_lines.append("  - APOE 残差: 每基因对 eps4_proxy 线性回归残差化后再 z-score/AUC")
    report_lines.append("")
    report_lines.append("=" * 70)
    report_lines.append("发现集 vs 验证集 AUC 汇总")
    report_lines.append("=" * 70)
    report_lines.append(disc_vs_val.to_string(index=False))
    report_lines.append("")

    # 每集详细解读
    report_lines.append("=" * 70)
    report_lines.append("逐数据集解读")
    report_lines.append("=" * 70)
    for su in summaries:
        ds = su['dataset']
        report_lines.append(f"\n{ds}:")
        report_lines.append(f"  有效边: {su['n_valid']}/100, 缺失基因: {su['n_missing']}")
        report_lines.append(f"  个体 AUC 均值: val={su['mean_auc_val']:.3f}, disc={su['mean_auc_disc']:.3f}, delta={su['mean_delta']:.3f}")
        report_lines.append(f"  AUC>0.5: {su['n_val_gt_05']}, AUC>0.6: {su['n_val_gt_06']}")
        report_lines.append(f"  Spearman(disc_auc, val_auc): rho={su['spearman_rho']:.3f}, p={su['spearman_p']:.3e}")
        report_lines.append(f"  累积 AUC(top100): {su['cum_auc_top100']:.3f} (APOE残差后: {su['cum_auc_apoe_resid_top100']:.3f})")
        sig = su['spearman_p'] < 0.05
        if 'GSE5281_all' in ds:
            if sig and su['spearman_rho'] > 0:
                report_lines.append("  -> 主独立验证队列；Spearman rho 正且显著，判别力排序有显著迁移.")
            elif su['spearman_rho'] > 0:
                report_lines.append("  -> 主独立验证队列；Spearman rho 为正但不显著，判别力排序迁移证据弱.")
            else:
                report_lines.append("  -> 主独立验证队列；Spearman rho 非正，判别力排序未迁移.")
        elif 'GSE48350' in ds:
            report_lines.append("  -> 对照含 young+aged 年龄混杂，仅作探索；低 rho/不显著需归因于势不足+混杂.")
        elif 'HBTRC' in ds:
            report_lines.append("  -> 同供体跨脑区，非独立；高 AUC/正 rho 反映稳健性而非独立验证.")
        elif '_EC' in ds:
            report_lines.append("  -> n 小，AUC 不稳定，仅探索.")

    report_lines.append("\n" + "=" * 70)
    report_lines.append("方法学注意事项")
    report_lines.append("=" * 70)
    report_lines.append("- 验证集 AUC 预期低于发现集（winner's curse / 回归均值）.")
    report_lines.append("- 核心迁移指标是 Spearman(disc_auc, val_auc) 与 AUC>0.6 的边比例.")
    report_lines.append("- 主迁移证据 = GSE5281_all; GSE48350_all 因年龄混杂仅探索; HBTRC 为稳健性.")
    report_lines.append("- 本步与 Step 11 相关性复制互补，共同支撑 final_candidate_list 层级.")

    report_text = "\n".join(report_lines)
    with open(OUT_REPORT, 'w', encoding='utf-8') as f:
        f.write(report_text + "\n")
    log(f"  {OUT_REPORT}")

    # 图表
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        # 散点图: discovery AUC vs validation AUC, 每集一个子图
        n_ds = len(DATASETS)
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        axes = axes.flatten()
        for idx, (ds_name, _) in enumerate(DATASETS):
            ax = axes[idx]
            sub = per_edge_df[per_edge_df['dataset'] == ds_name]
            valid = sub.dropna(subset=['auc_discovery', 'auc_individual'])
            ax.scatter(valid['auc_discovery'], valid['auc_individual'], alpha=0.6, s=25)
            ax.plot([0.45, 0.85], [0.45, 0.85], 'k--', lw=0.8, label='y=x')
            ax.axhline(0.5, color='gray', ls='--', lw=0.5)
            ax.axvline(0.5, color='gray', ls='--', lw=0.5)
            su = summaries[idx]
            ax.set_title(f"{ds_name}\nn={su['n_valid']}, rho={su['spearman_rho']:.2f}, p={su['spearman_p']:.2e}")
            ax.set_xlabel('Discovery AUC')
            ax.set_ylabel('Validation AUC')
            ax.set_xlim(0.45, 0.85)
            ax.set_ylim(0.45, 0.85)
        plt.tight_layout()
        plt.savefig(OUT_SCATTER, dpi=120)
        log(f"  {OUT_SCATTER}")

        # 累积 AUC 曲线
        plt.figure(figsize=(8, 5))
        for ds_name, _ in DATASETS:
            sub = cum_df[cum_df['dataset'] == ds_name]
            plt.plot(sub['k'], sub['auc_sum'], '-o', label=ds_name, ms=2)
        plt.axhline(0.5, color='gray', ls='--', lw=0.8)
        plt.xlabel('k (cumulative edges by discovery rank)')
        plt.ylabel('Composite AUC')
        plt.title('Step 11.1 cumulative diagnostic AUC across validation sets')
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(OUT_CURVE, dpi=120)
        log(f"  {OUT_CURVE}")
    except Exception as e:
        log(f"  (跳过绘图: {e})")

    log("\n" + "=" * 70)
    log("Step 11.1 done.")


if __name__ == '__main__':
    main()
