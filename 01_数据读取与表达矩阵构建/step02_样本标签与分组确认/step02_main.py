"""
Step 2: 样本标签与分组确认
- 从 sample_labels.csv 提取所有 HBTRC 前额叶皮层样本的分组
- 与 Step 1 输出的样本列做交叉验证
- 输出 hbtrc_pfc_labels.csv (sample_id, group, label)
"""
import os
import pandas as pd

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
LABEL_FILE = os.path.join(BASE, r"data\other\sample_labels.csv")
EXPR_FILE = os.path.join(BASE, r"指挥者和执行者交互区\step01_数据读取与表达矩阵构建\hbtrc_pfc_expression.csv")
SAMPLE_INFO = os.path.join(BASE, r"指挥者和执行者交互区\step01_数据读取与表达矩阵构建\hbtrc_pfc_sample_info.txt")
OUT_DIR = os.path.join(BASE, r"指挥者和执行者交互区\step02_样本标签与分组确认")
OUT_LABELS = os.path.join(OUT_DIR, "hbtrc_pfc_labels.csv")
OUT_REPORT = os.path.join(OUT_DIR, "step02_match_report.txt")

# ============ 读 sample_labels.csv ============
labels = pd.read_csv(LABEL_FILE)
print(f"[Labels] shape = {labels.shape}")
print(f"[Labels] 列: {labels.columns.tolist()}")
print(f"[Labels] Dataset 分布: {labels['Dataset'].value_counts().to_dict()}")

# ============ 从 Step 1 输出获取样本列 ============
# 读取 CSV 第一行（列名）来拿到所有列
expr_cols = pd.read_csv(EXPR_FILE, nrows=0).columns.tolist()
# 排除注释列
annot_cols = ['ProbeSet', 'Gene Symbol', 'Chr', 'Mb', 'Gene Id', 'Strand Gene',
              'Blat Mb Start', 'Blat Mb End', 'Description', 'Aliases',
              'Blat Sequence', 'UniGeneId', 'OMIM', 'HomoloGeneID']
sample_cols = [c for c in expr_cols if c not in annot_cols]
print(f"\n[Step1 表达矩阵] 样本列数: {len(sample_cols)}")

# ============ 匹配 ============
# Sample 列直接是 HB_xxx_AD / HB_xxx_N，可直接 merge
label_set = set(labels['Sample'].tolist())
sample_set = set(sample_cols)

matched = label_set & sample_set
labels_only = label_set - sample_set  # 在 sample_labels 但不在 Step 1
samples_only = sample_set - label_set  # 在 Step 1 但不在 sample_labels

print(f"\n匹配情况:")
print(f"  完全匹配: {len(matched)}")
print(f"  在 labels 但不在 Step 1: {len(labels_only)}")
print(f"  在 Step 1 但不在 labels: {len(samples_only)}")

if labels_only:
    print(f"  labels 多余示例: {sorted(labels_only)[:5]}")
if samples_only:
    print(f"  Step 1 多余示例: {sorted(samples_only)[:5]}")

# ============ 产出 labels 表（仅含 Step 1 中实际存在的样本）===========
out = labels[labels['Sample'].isin(sample_cols)].copy()
out = out.rename(columns={'Sample': 'sample_id', 'Dataset': 'group', 'Label': 'label'})
out = out[['sample_id', 'group', 'label']].sort_values('sample_id').reset_index(drop=True)
print(f"\n[输出] labels 行数: {len(out)}")
print(f"[输出] group 分布: {out['group'].value_counts().to_dict()}")

# ============ 写出 ============
out.to_csv(OUT_LABELS, index=False, encoding='utf-8-sig')
print(f"\n写出: {OUT_LABELS}")

# 写出匹配报告
with open(OUT_REPORT, 'w', encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("Step 2 样本标签匹配报告\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"sample_labels.csv 总样本数: {len(labels)}\n")
    f.write(f"Step 1 hbtrc_pfc_expression.csv 样本列数: {len(sample_cols)}\n")
    f.write(f"完全匹配: {len(matched)}\n")
    f.write(f"在 sample_labels 但不在 Step 1: {len(labels_only)}\n")
    f.write(f"  示例: {sorted(labels_only)[:10]}\n")
    f.write(f"在 Step 1 但不在 sample_labels: {len(samples_only)}\n")
    f.write(f"  示例: {sorted(samples_only)[:10]}\n\n")
    f.write(f"输出 hbtrc_pfc_labels.csv 行数: {len(out)}\n")
    f.write(f"  AD (label=1): {(out['label']==1).sum()}\n")
    f.write(f"  Normal (label=0): {(out['label']==0).sum()}\n\n")
    f.write("匹配方式: 直接用 sample_labels.csv 的 Sample 列做 key\n")
    f.write("原因: sample_labels.csv 的 Sample 列本身就是完整样本名 HB_xxx_AD / HB_xxx_N，\n")
    f.write("       与 Step 1 表达矩阵中的样本列名完全一致，无需去后缀再匹配。\n")
    f.write("       AD 样本长度 9 (HB_xxx_AD)，Normal 样本长度 8 (HB_xxx_N)。\n")
print(f"写出: {OUT_REPORT}")

print("\n" + "=" * 60)
print("Step 2 完成 ✅")
print("=" * 60)
print(f"输出物:")
print(f"  - {OUT_LABELS}")
print(f"  - {OUT_REPORT}")
print(f"\n关键统计:")
print(f"  - 完全匹配: {len(matched)} / 548")
print(f"  - AD: {(out['label']==1).sum()}, Normal: {(out['label']==0).sum()}")
