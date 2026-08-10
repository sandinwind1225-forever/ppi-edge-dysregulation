"""
Step 4 质量检查脚本
====================
校验探针→基因映射与基因级整合的正确性。
- hbtrc_pfc_expr_gene.csv 形状 = 12,846 基因 x 548 样本
- 基因集合与 Step3 边列表完全一致（双向包含）
- 聚合逻辑正确（多探针取均值；单探针基因值 == 探针原值）
- 数值为连续型（mlratio + Z-score）
结果写入 check_step04_report.txt
"""

import os, re, sys
import pandas as pd
import numpy as np

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
EXPR_GENE = os.path.join(BASE, r"step04_探针到基因映射与基因级整合\hbtrc_pfc_expr_gene.csv")
EDGE_LIST = os.path.join(BASE, r"step03_PPI边宇宙构建\discovery_edge_list.csv")
EXPR_PROBE = os.path.join(BASE, r"step01_数据读取与表达矩阵构建\hbtrc_pfc_expression.csv")
REPORT_PATH = os.path.join(BASE, r"step04_探针到基因映射与基因级整合\check_step04_report.txt")

report_lines = []
def log(msg=""):
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode('utf-8', errors='replace').decode('gbk', errors='replace'))
    report_lines.append(msg)

def log_sep(t):
    log(f"\n{'='*60}")
    log(f"  {t}")
    log(f"{'='*60}")

# 1. 文件存在性
log_sep("1. 文件存在性")
for p in [EXPR_GENE, EDGE_LIST, EXPR_PROBE]:
    if os.path.exists(p):
        log(f"  [OK] 存在: {os.path.basename(p)} ({os.path.getsize(p)/1024/1024:.2f} MB)")
    else:
        log(f"  [FAIL] 缺失: {p}")
        sys.exit(1)

# 2. 读取基因级矩阵
log_sep("2. 基因级矩阵基本结构")
eg = pd.read_csv(EXPR_GENE, index_col=0)
log(f"  形状: {eg.shape[0]} 基因 x {eg.shape[1]} 样本")
log(f"  index 名: {eg.index.name}")
log(f"  列名示例 (前5): {eg.columns.tolist()[:5]}")
log(f"  列名示例 (后5): {eg.columns.tolist()[-5:]}")

n_genes = eg.shape[0]
n_samples = eg.shape[1]
if n_genes == 12846:
    log(f"  [OK] 基因数 = 12,846 与报告一致")
else:
    log(f"  [FAIL] 基因数 {n_genes} != 12,846")

if n_samples == 548:
    log(f"  [OK] 样本数 = 548 与报告一致")
else:
    log(f"  [FAIL] 样本数 {n_samples} != 548")

# 3. 与 Step3 边列表基因集合一致性
log_sep("3. 与 Step3 边列表基因集合一致性")
edges = pd.read_csv(EDGE_LIST)
edge_genes = set(edges['source']) | set(edges['target'])
log(f"  Step3 边列表 unique 基因数: {len(edge_genes)}")

eg_genes = set(eg.index.tolist())
log(f"  基因级矩阵 unique 基因数: {len(eg_genes)}")

missing_in_eg = edge_genes - eg_genes
extra_in_eg = eg_genes - edge_genes
if not missing_in_eg and not extra_in_eg:
    log(f"  [OK] 基因集合完全一致（双向包含）")
else:
    log(f"  [FAIL] 基因集合不一致! 边列表缺: {len(missing_in_eg)}, 矩阵多余: {len(extra_in_eg)}")
    if missing_in_eg:
        log(f"    边列表有但矩阵缺: {sorted(missing_in_eg)[:10]}")
    if extra_in_eg:
        log(f"    矩阵有但边列表无: {sorted(extra_in_eg)[:10]}")

# 4. 数值类型与范围
log_sep("4. 数值类型与范围")
vals = eg.values
assert np.issubdtype(vals.dtype, np.floating), "矩阵非浮点型"
nan_total = np.isnan(vals).sum()
nan_rate = nan_total / vals.size
log(f"  类型: {vals.dtype}")
log(f"  全局 NaN: {nan_total} ({nan_rate*100:.4f}%)")
log(f"  值范围: [{np.nanmin(vals):.3f}, {np.nanmax(vals):.3f}]")
log(f"  均值(忽略NaN): {np.nanmean(vals):.4f}")
log(f"  标准差(忽略NaN): {np.nanstd(vals):.4f}")

# 检查是否连续型（非离散/分类值）
# Z-score 化后标准差应接近 1（每样本内部），或整体范围合理
if -5 <= np.nanmin(vals) and np.nanmax(vals) <= 5:
    log(f"  [OK] 值范围合理（疑似 Z-score 化连续值）")
else:
    log(f"  [WARN] 值范围超出 [-5,5]，需确认预处理")

# 5. NaN 分布验证
log_sep("5. NaN 分布验证")
nan_per_gene = eg.isna().sum(axis=1)
n_full = (nan_per_gene == 0).sum()
n_with_nan = (nan_per_gene > 0).sum()
log(f"  无 NaN 基因数: {n_full}")
log(f"  含 NaN 基因数: {n_with_nan}")
log(f"  每基因最大 NaN 样本数: {nan_per_gene.max()}")
log(f"  每基因平均 NaN 样本数: {nan_per_gene.mean():.2f}")

if n_with_nan == 109:
    log(f"  [OK] 含 NaN 基因数 = 109 与报告一致 (0.85%)")
elif n_with_nan <= 120:
    log(f"  [WARN] 含 NaN 基因数 {n_with_nan} 接近 109，但略不同")
else:
    log(f"  [FAIL] 含 NaN 基因数 {n_with_nan} 与 109 差异较大")

if nan_per_gene.max() <= 7:
    log(f"  [OK] 单基因最大 NaN 样本数 <= 7 与报告一致")
else:
    log(f"  [FAIL] 单基因最大 NaN 样本数 {nan_per_gene.max()} > 7")

# 6. 聚合逻辑验证（核心）
log_sep("6. 聚合逻辑验证")
# 6a. 单探针基因：基因值应 == 探针原值（精确）
# 6b. 多探针基因：基因值 == 探针均值（忽略 NaN）
# 挑选若干基因验证
probe_df = pd.read_csv(EXPR_PROBE, dtype=str, low_memory=False)
gs_col = probe_df['Gene Symbol'].fillna('').astype(str).str.strip()
sample_cols = [c for c in probe_df.columns if re.match(r'^HB_\d+_(AD|N)$', c)]
probe_df = probe_df[gs_col != '']
probe_df = probe_df[~gs_col.str.startswith('AgHu44K')]
probe_df['Gene Symbol'] = probe_df['Gene Symbol'].astype(str).str.strip()
probe_df = probe_df[probe_df['Gene Symbol'].isin(eg_genes)]
# 全部数值化
probe_df[sample_cols] = probe_df[sample_cols].apply(pd.to_numeric, errors='coerce')

# 单探针基因验证
single_genes = nan_per_gene  # placeholder
probe_per_gene = probe_df.groupby('Gene Symbol').size()
single_list = probe_per_gene[probe_per_gene == 1].index.tolist()[:5]
log(f"  单探针验证基因: {single_list}")
single_ok = 0
for g in single_list:
    probe_row = probe_df[probe_df['Gene Symbol'] == g][sample_cols].iloc[0]
    gene_row = eg.loc[g]
    if np.allclose(probe_row.values, gene_row.values, equal_nan=True):
        single_ok += 1
    else:
        log(f"    [MISMATCH] {g}")
if single_ok == len(single_list):
    log(f"  [OK] {single_ok}/{len(single_list)} 单探针基因值 == 探针原值")
else:
    log(f"  [FAIL] 单探针验证 {single_ok}/{len(single_list)} 通过")

# 多探针基因验证（重新聚合对比）
multi_list = probe_per_gene[probe_per_gene > 1].index.tolist()[:5]
log(f"  多探针验证基因: {multi_list} (探针数: {[int(probe_per_gene[g]) for g in multi_list]})")
multi_ok = 0
for g in multi_list:
    probe_rows = probe_df[probe_df['Gene Symbol'] == g][sample_cols]
    reagg = probe_rows.mean(axis=0, skipna=True)  # pandas 默认 skipna
    gene_row = eg.loc[g]
    if np.allclose(reagg.values, gene_row.values, equal_nan=True, atol=1e-6):
        multi_ok += 1
    else:
        # 找出差异
        diff = np.abs(reagg.values - gene_row.values)
        max_diff_idx = np.nanargmax(diff)
        log(f"    [MISMATCH] {g}: 最大差 = {diff[max_diff_idx]:.6f} at {sample_cols[max_diff_idx]}")
if multi_ok == len(multi_list):
    log(f"  [OK] {multi_ok}/{len(multi_list)} 多探针基因值 == 探针均值（skipna）")
else:
    log(f"  [FAIL] 多探针验证 {multi_ok}/{len(multi_list)} 通过")

# 7. 与 Step 2 样本标签交叉验证列名
log_sep("7. 样本列名与 Step2 标签一致性")
LABEL_FILE = os.path.join(BASE, r"step02_样本标签与分组确认\hbtrc_pfc_labels.csv")
labels = pd.read_csv(LABEL_FILE)
label_samples = set(labels['sample_id'])
eg_samples = set(eg.columns.tolist())
if eg_samples == label_samples:
    log(f"  [OK] 基因矩阵样本列与 Step2 标签完全一致 ({len(eg_samples)} 个)")
else:
    log(f"  [FAIL] 样本不一致! 矩阵独有: {len(eg_samples-label_samples)}, 标签独有: {len(label_samples-eg_samples)}")

# 8. 完整性评分
log_sep("8. 完整性评分")
score = 0
max_score = 0
issues = []

max_score += 1
if n_genes == 12846 and n_samples == 548:
    score += 1
else:
    issues.append("形状不对")

max_score += 1
if not missing_in_eg and not extra_in_eg:
    score += 1
else:
    issues.append("基因集合与 Step3 不一致")

max_score += 1
if n_with_nan <= 120 and nan_per_gene.max() <= 7:
    score += 1
else:
    issues.append("NaN 分布异常")

max_score += 1
if single_ok == len(single_list) and multi_ok == len(multi_list):
    score += 1
else:
    issues.append("聚合逻辑验证未通过")

max_score += 1
if eg_samples == label_samples:
    score += 1
else:
    issues.append("样本列与 Step2 不一致")

log(f"  得分: {score}/{max_score}")
if issues:
    log(f"  问题清单: {issues}")
else:
    log(f"  [OK] 全部检查通过")

log_sep("审核结论")
if score == max_score:
    log("  [PASS] Step 4 通过审核")
elif score >= max_score * 0.6:
    log("  [CONDITIONAL_PASS] Step 4 有条件通过")
else:
    log("  [FAIL] Step 4 未通过，需重新执行")

with open(REPORT_PATH, 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))
print(f"\n审核报告已写出: {REPORT_PATH}")
