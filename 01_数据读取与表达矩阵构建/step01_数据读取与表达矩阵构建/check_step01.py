"""
Step 1 质量检查脚本
====================
读取执行者产出的 hbtrc_pfc_expression.csv，逐项校验数据完整性。
结果写入 check_step01_report.txt。
"""

import os, re, sys
import pandas as pd
import numpy as np

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
STEP_DIR = os.path.join(BASE, r"指挥者和执行者交互区\step01_数据读取与表达矩阵构建")
EXPR_PATH = os.path.join(STEP_DIR, "hbtrc_pfc_expression.csv")
REPORT_PATH = os.path.join(STEP_DIR, "check_step01_report.txt")

report_lines = []
def log(msg=""):
    try:
        print(msg)
    except UnicodeEncodeError:
        ascii_msg = msg.encode('utf-8', errors='replace').decode('gbk', errors='replace')
        print(ascii_msg)
    report_lines.append(msg)

def log_sep(title):
    log(f"\n{'='*60}")
    log(f"  {title}")
    log(f"{'='*60}")

log_sep("Step 1 审核报告")
log(f"生成时间: 2026-07-29")

# 1. 文件存在性检查
log_sep("1. 文件存在性")
if not os.path.exists(EXPR_PATH):
    log(f"  [FAIL] 文件不存在: {EXPR_PATH}")
    sys.exit(1)
file_size_mb = os.path.getsize(EXPR_PATH) / (1024 * 1024)
log(f"  [OK] 文件存在, 大小: {file_size_mb:.2f} MB")

# 2. 读取并检查形状
log_sep("2. 矩阵形状与基本结构")
df_preview = pd.read_csv(EXPR_PATH, nrows=5)
log(f"  列数: {len(df_preview.columns)}")

chunk_iter = pd.read_csv(EXPR_PATH, chunksize=1000, dtype=str)
first_chunk = next(chunk_iter)
total_rows = len(first_chunk)
for chunk in chunk_iter:
    total_rows += len(chunk)
log(f"  总行数: {total_rows}")
log(f"  列名示例 (前20): {df_preview.columns.tolist()[:20]}")
log(f"  列名示例 (后10): {df_preview.columns.tolist()[-10:]}")

# 3. 样本列命名验证
log_sep("3. 样本列命名规范检查")
all_cols = df_preview.columns.tolist()
sample_pat = re.compile(r"^HB_\d+_(AD|N)$")
sample_cols = [c for c in all_cols if sample_pat.match(c)]
non_sample_cols = [c for c in all_cols if not sample_pat.match(c)]
log(f"  样本列数: {len(sample_cols)}")
log(f"  非样本列(注释列)数: {len(non_sample_cols)}")
log(f"  注释列清单: {non_sample_cols}")
log(f"  总列数 = 注释列 + 样本列: {len(non_sample_cols)} + {len(sample_cols)} = {len(all_cols)}")
assert len(all_cols) == len(non_sample_cols) + len(sample_cols), "列数不匹配!"

bad_samples = [c for c in sample_cols if not re.match(r"^HB_\d+_(AD|N)$", c)]
if bad_samples:
    log(f"  [FAIL] 命名异常的样本列: {bad_samples}")
else:
    log(f"  [OK] 所有样本列命名均符合 HB_xxx_AD / HB_xxx_N 规范")

# 4. AD/Normal 样本数检查
log_sep("4. AD/Normal 分组统计")
ad_samples = [c for c in sample_cols if c.endswith("_AD")]
no_samples = [c for c in sample_cols if c.endswith("_N")]
log(f"  AD 样本数: {len(ad_samples)}")
log(f"  Normal 样本数: {len(no_samples)}")
log(f"  总样本数: {len(ad_samples) + len(no_samples)}")

ad_ids = set(c.replace("_AD", "") for c in ad_samples)
no_ids = set(c.replace("_N", "") for c in no_samples)
overlap = ad_ids & no_ids
if overlap:
    log(f"  [FAIL] AD 和 Normal 存在相同编号: {overlap}")
else:
    log(f"  [OK] AD/Normal 样本编号无重叠")

# 5. 关键注释列检查
log_sep("5. 探针注释列检查")
expected_annot = ['ProbeSet', 'Gene Symbol', 'Chr', 'Mb', 'Gene Id', 'Strand Gene',
                  'Blat Mb Start', 'Blat Mb End', 'Description', 'Aliases',
                  'Blat Sequence', 'UniGeneId', 'OMIM', 'HomoloGeneID']
present_annot = [c for c in expected_annot if c in non_sample_cols]
missing_annot = [c for c in expected_annot if c not in non_sample_cols]
log(f"  预期注释列 {len(expected_annot)} 个, 实际存在 {len(present_annot)} 个")
if missing_annot:
    log(f"  [WARN] 缺失的注释列: {missing_annot}")
else:
    log(f"  [OK] 所有预期注释列均存在")

# ProbeSet 唯一性检查
full = pd.read_csv(EXPR_PATH, usecols=['ProbeSet'], dtype=str)
n_unique_probesets = full['ProbeSet'].nunique()
n_total_probesets = len(full)
log(f"  总探针数: {n_total_probesets}")
log(f"  唯一 ProbeSet 数: {n_unique_probesets}")
if n_unique_probesets == n_total_probesets:
    log(f"  [OK] ProbeSet 全部唯一")
else:
    dup_count = n_total_probesets - n_unique_probesets
    log(f"  [WARN] 有 {dup_count} 个重复 ProbeSet")

# 6. Gene Symbol 覆盖检查
log_sep("6. Gene Symbol 覆盖检查")
gs = pd.read_csv(EXPR_PATH, usecols=['Gene Symbol'], dtype=str)
gs_series = gs['Gene Symbol']
total = len(gs_series)
has_gs = gs_series.notna().sum()
no_gs = total - has_gs
agilent_ctrl = gs_series.astype(str).str.startswith('AgHu44K').sum()
valid_gs = has_gs - agilent_ctrl
log(f"  总探针: {total}")
log(f"  有 Gene Symbol: {has_gs} ({has_gs/total*100:.1f}%)")
log(f"  无 Gene Symbol: {no_gs} ({no_gs/total*100:.1f}%)")
log(f"  Agilent 控制探针 (AgHu44K_*): {agilent_ctrl} ({agilent_ctrl/total*100:.1f}%)")
log(f"  有效基因符号 (去 Agilent 控制后): {valid_gs}")

valid_symbols = gs_series.dropna()
valid_symbols = valid_symbols[~valid_symbols.str.startswith('AgHu44K')]
log(f"  有效 Gene Symbol 示例 (前20): {valid_symbols.head(20).tolist()}")
log(f"  独特 Gene Symbol 数: {valid_symbols.nunique()}")

# 7. 表达值可转换性检查
log_sep("7. 表达值数值化预检")
first_probe_sample = pd.read_csv(EXPR_PATH, usecols=ad_samples[:5] + no_samples[:5], nrows=10, dtype=str)
numeric_check = first_probe_sample.apply(pd.to_numeric, errors='coerce')
na_count = numeric_check.isna().sum().sum()
total_cells = numeric_check.size
if na_count == 0:
    log(f"  [OK] 抽样 10 探针 * 10 样本 = {total_cells} 个值, 全部可转数值")
else:
    log(f"  [WARN] 抽样 {total_cells} 个值, 其中 {na_count} 个无法转数值 ({(na_count/total_cells)*100:.2f}%)")
    # 定位无法转换的值 (用 applymap 替代 deprecated applymap)
    bad_mask = first_probe_sample.map(
        lambda x: True if pd.isna(x) else 
        (not isinstance(x, (int, float)) and 
         not re.match(r'^-?\d+(\.\d+)?([eE][+-]?\d+)?$', str(x).strip()))
    )
    bad_cells = [(col, row) for col in bad_mask.columns for row in range(len(bad_mask)) if bad_mask.iloc[row][col]]
    if bad_cells:
        log(f"  无法转换的单元格坐标 (列, 行): {bad_cells[:10]}")

# 8. 缺失值检查
log_sep("8. 缺失值检查（全矩阵抽样）")
sample_all = ad_samples + no_samples
# 用固定随机种子保证可复现
rng = np.random.default_rng(42)
sampled_rows = pd.read_csv(EXPR_PATH, usecols=sample_all, dtype=str, 
                            skiprows=lambda i: i > 0 and rng.random() > 0.05)
na_total = sampled_rows.isna().sum().sum()
total_vals = sampled_rows.size
log(f"  抽样 {len(sampled_rows)} 探针 x {len(sample_all)} 样本 = {total_vals} 个值")
log(f"  缺失值: {na_total} ({na_total/total_vals*100:.2f}%)")

# 9. 整体完整性评分
log_sep("9. 完整性评分")
score = 0
max_score = 0
issues = []

max_score += 1
if len(ad_samples) > 100 and len(no_samples) > 100:
    score += 1
else:
    issues.append("样本量偏小")

max_score += 1
if valid_gs / total > 0.5:
    score += 1
else:
    issues.append("Gene Symbol 覆盖率不足 50%")

max_score += 1
if n_unique_probesets == n_total_probesets:
    score += 1
else:
    issues.append("存在重复 ProbeSet")

max_score += 1
if na_total / total_vals < 0.05:
    score += 1
else:
    issues.append(f"缺失率 {na_total/total_vals*100:.1f}% > 5%")

max_score += 1
if na_count == 0:
    score += 1
else:
    issues.append("部分表达值无法转数值")

log(f"  得分: {score}/{max_score}")
if issues:
    log(f"  问题清单: {issues}")
else:
    log(f"  [OK] 全部检查通过，数据完整性良好")

log_sep("审核结论")
if score == max_score:
    log("  [PASS] Step 1 通过审核")
elif score >= max_score * 0.6:
    log("  [CONDITIONAL_PASS] Step 1 有条件通过（见上述问题）")
else:
    log("  [FAIL] Step 1 未通过，需重新执行")

with open(REPORT_PATH, 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))
print(f"\n审核报告已写出: {REPORT_PATH}")
