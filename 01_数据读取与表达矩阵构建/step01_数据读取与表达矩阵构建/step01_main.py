"""
Step 1 正式脚本: HBTRC 前额叶皮层数据读取与表达矩阵构建
- 读取 GN367 (Normal) 和 GN368 (AD) 两个前额叶皮层 mlratio 文件
- 探针级合并为统一表达矩阵
- 输出 hbtrc_pfc_expression.csv (含探针+注释) 和 hbtrc_pfc_sample_info.txt
"""
import os
import re
import pandas as pd
import numpy as np

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
AD_FILE = os.path.join(BASE, r"data\AD-HBTRC-MLC Human Prefrontal Cortex Agilent AD (Jun11) mlratio\GN368_MeanDataAnnotated_rev081815.txt")
NO_FILE = os.path.join(BASE, r"data\Normal-HBTRC-MLC Human Prefrontal Cortex Agilent Normal (Jun11) mlratio\GN367_MeanDataAnnotated_rev081815.txt")
OUT_DIR = os.path.join(BASE, r"指挥者和执行者交互区\step01_数据读取与表达矩阵构建")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_EXPR = os.path.join(OUT_DIR, "hbtrc_pfc_expression.csv")
OUT_INFO = os.path.join(OUT_DIR, "hbtrc_pfc_sample_info.txt")


def find_header_line(path):
    """扫描文件找到包含 'ProbeSet' 字段的表头行号"""
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for i, line in enumerate(f):
            if line.startswith('  ProbeSet') or line.startswith('ProbeSet'):
                return i
    raise ValueError(f"未找到表头行: {path}")


def read_hbtrc(path, group):
    """读取 HBTRC 注释型表达文件"""
    header_idx = find_header_line(path)
    print(f"[{group}] 表头行号 = {header_idx}")
    df = pd.read_csv(path, sep='\t', skiprows=header_idx, low_memory=False, dtype=str)
    # 去掉 Unnamed: * 空列
    df = df.loc[:, ~df.columns.str.startswith('Unnamed:')]
    print(f"[{group}] 读入 shape (去空列后) = {df.shape}")
    return df


def identify_sample_columns(cols):
    """识别哪些列是样本表达列（HB_xxx_AD / HB_xxx_N 格式）"""
    sample_pat = re.compile(r"^HB_\d+_(AD|N)$")
    sample_cols = [c for c in cols if sample_pat.match(c)]
    return sample_cols


# ================== 主流程 ==================
print("=" * 70)
print("Step 1: HBTRC 前额叶皮层数据读取")
print("=" * 70)

df_ad = read_hbtrc(AD_FILE, "AD")
df_no = read_hbtrc(NO_FILE, "Normal")

# 识别样本列
ad_samples = identify_sample_columns(df_ad.columns.tolist())
no_samples = identify_sample_columns(df_no.columns.tolist())
print(f"\nAD 文件样本列数: {len(ad_samples)}")
print(f"AD 样本示例: {ad_samples[:5]} ... {ad_samples[-3:]}")
print(f"Normal 文件样本列数: {len(no_samples)}")
print(f"Normal 样本示例: {no_samples[:5]} ... {no_samples[-3:]}")

# 检查样本列是否互不重叠（除注释列外）
ad_set = set(ad_samples)
no_set = set(no_samples)
overlap = ad_set & no_set
print(f"AD/Normal 样本列交集（应为空）: {len(overlap)} 个")

# 探针列（注释列）应一致
non_sample_ad = [c for c in df_ad.columns if c not in ad_samples]
non_sample_no = [c for c in df_no.columns if c not in no_samples]
print(f"\nAD 文件非样本列数: {len(non_sample_ad)}")
print(f"Normal 文件非样本列数: {len(non_sample_no)}")
print(f"非样本列（注释）示例: {non_sample_ad[:6]}")

# 检验注释列是否完全一致
if set(non_sample_ad) != set(non_sample_no):
    diff1 = set(non_sample_ad) - set(non_sample_no)
    diff2 = set(non_sample_no) - set(non_sample_ad)
    print(f"  AD 有但 Normal 没有: {diff1}")
    print(f"  Normal 有但 AD 没有: {diff2}")

# ========== 合并 ==========
print("\n" + "=" * 70)
print("合并 AD + Normal 为统一表达矩阵...")

# 选取探针注释列 + 样本列
annot_cols = non_sample_ad  # 假设与 normal 一致
keep_cols = annot_cols + sorted(set(ad_samples) | set(no_samples))

# 将两个 DataFrame 各自只保留其有数据的列
df_ad_part = df_ad[annot_cols + ad_samples].copy()
df_no_part = df_no[annot_cols + no_samples].copy()
# 重置索引让 ProbeSet 作为主键
df_ad_part = df_ad_part.rename(columns={c: c.strip() for c in df_ad_part.columns})
df_no_part = df_no_part.rename(columns={c: c.strip() for c in df_no_part.columns})

# 用 ProbeSet 做外连接
merged = pd.merge(df_ad_part, df_no_part, on='ProbeSet', how='outer',
                  suffixes=('_dup_ad', '_dup_no'))
print(f"合并后 shape: {merged.shape}")

# 处理重复列：因 AD 和 Normal 注释列相同，merge 加了后缀
# 我们只保留一份注释列
dup_cols = [c for c in merged.columns if c.endswith('_dup_ad') or c.endswith('_dup_no')]
for c in dup_cols:
    if c.endswith('_dup_no'):
        continue
    base = c[:-7]  # 去掉 _dup_ad
    dup_no_col = f"{base}_dup_no"
    if dup_no_col in merged.columns:
        # 用 AD 的版本（或合并两边的非空值）
        merged[base] = merged[c].combine_first(merged[dup_no_col])
        merged = merged.drop(columns=[c, dup_no_col])
    else:
        merged = merged.rename(columns={c: base})

# 清理列名空格
merged.columns = [c.strip() for c in merged.columns]

print(f"去重注释列后 shape: {merged.shape}")
print(f"最终列数: {len(merged.columns)}")
print(f"最终列名: {merged.columns.tolist()}")

# 检查探针总数
print(f"\n探针总数: {len(merged)}")
print(f"  有 Gene Symbol 的探针数: {merged['Gene Symbol'].notna().sum() - (merged['Gene Symbol'].astype(str).str.startswith('AgHu44K')).sum()}")
print(f"  有效基因符号示例: {merged['Gene Symbol'].dropna().head(10).tolist()}")

# 统计各组样本的样本量
n_ad = len(ad_samples)
n_no = len(no_samples)

# ========== 写出 ==========
print("\n" + "=" * 70)
print("写出结果...")

# 探针级表达矩阵（含注释列 + 样本列）
merged.to_csv(OUT_EXPR, index=False, encoding='utf-8-sig')
print(f"写出: {OUT_EXPR}")
print(f"  探针数: {len(merged)}")
print(f"  样本数: {len(ad_samples) + len(no_samples)}")

# 样本信息文件
with open(OUT_INFO, 'w', encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("HBTRC 前额叶皮层样本信息\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"数据集 AD (GN368) 样本数: {n_ad}\n")
    f.write(f"数据集 Normal (GN367) 样本数: {n_no}\n")
    f.write(f"总样本数: {n_ad + n_no}\n\n")
    f.write("-" * 60 + "\n")
    f.write("AD 样本列表:\n")
    for s in sorted(ad_samples):
        f.write(f"  {s}\n")
    f.write("\n" + "-" * 60 + "\n")
    f.write("Normal 样本列表:\n")
    for s in sorted(no_samples):
        f.write(f"  {s}\n")
    f.write("\n" + "=" * 60 + "\n")
    f.write(f"探针级表达矩阵: hbtrc_pfc_expression.csv\n")
    f.write(f"  行数 (探针数): {len(merged)}\n")
    f.write(f"  列数: {len(merged.columns)} (含注释列 {len(annot_cols)} + 样本列 {n_ad + n_no})\n")
print(f"写出: {OUT_INFO}")

# 简要预览
print("\n" + "=" * 70)
print("Step 1 完成 ✅")
print("=" * 70)
print(f"输出物:")
print(f"  - {OUT_EXPR}")
print(f"  - {OUT_INFO}")
print(f"\n关键统计:")
print(f"  - AD 样本数: {n_ad}")
print(f"  - Normal 样本数: {n_no}")
print(f"  - 总样本数: {n_ad + n_no}")
print(f"  - 总探针数: {len(merged)}")
print(f"  - 注释列: {annot_cols}")
