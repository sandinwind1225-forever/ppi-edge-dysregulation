"""
Step 4: 探针→基因映射与表达矩阵基因级整合
- 将探针级表达矩阵汇总到基因级
- 多探针→同一基因时取均值
- 只保留 Step 3 边列表涉及的基因
- 输出 hbtrc_pfc_expr_gene.csv (行=Gene, 列=样本)
- 输出 probe_to_gene_mapping.txt
"""
import os
import pandas as pd
import numpy as np

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
EXPR_FILE = os.path.join(BASE, r"step01_数据读取与表达矩阵构建\hbtrc_pfc_expression.csv")
EDGE_FILE = os.path.join(BASE, r"step03_PPI边宇宙构建\discovery_edge_list.csv")
LABEL_FILE = os.path.join(BASE, r"step02_样本标签与分组确认\hbtrc_pfc_labels.csv")
OUT_DIR = os.path.join(BASE, r"step04_探针到基因映射与基因级整合")

OUT_EXPR_GENE = os.path.join(OUT_DIR, "hbtrc_pfc_expr_gene.csv")
OUT_MAP = os.path.join(OUT_DIR, "probe_to_gene_mapping.txt")
OUT_REPORT = os.path.join(OUT_DIR, "step04_report.txt")

# 注释列
ANNOT_COLS = ['ProbeSet', 'Gene Symbol', 'Chr', 'Mb', 'Gene Id', 'Strand Gene',
              'Blat Mb Start', 'Blat Mb End', 'Description', 'Aliases',
              'Blat Sequence', 'UniGeneId', 'OMIM', 'HomoloGeneID']

# ============ 1) 加载探针级表达矩阵 ============
print("加载探针级表达矩阵...")
expr = pd.read_csv(EXPR_FILE, dtype=str, low_memory=False)
print(f"[Expr 原始] shape = {expr.shape}")

# 2) 过滤有效 Gene Symbol
gs = expr['Gene Symbol'].fillna('').astype(str).str.strip()
mask_valid = (gs != '') & (~gs.str.startswith('AgHu44K'))
n_drop_nogs = (~mask_valid).sum()
expr_valid = expr[mask_valid].copy()
expr_valid['Gene Symbol'] = expr_valid['Gene Symbol'].astype(str).str.strip()
print(f"  丢弃无 Gene Symbol 或 AgHu44K 探针: {n_drop_nogs}")
print(f"[Expr 有效] shape = {expr_valid.shape}")
print(f"  unique Gene Symbol 数: {expr_valid['Gene Symbol'].nunique()}")

# 3) 探针→基因分布
probe_per_gene = expr_valid.groupby('Gene Symbol').size()
n_one_probe = (probe_per_gene == 1).sum()
n_multi_probe = (probe_per_gene > 1).sum()
print(f"\n[探针→基因] 单探针基因数: {n_one_probe}")
print(f"[探针→基因] 多探针基因数: {n_multi_probe}")
print(f"[探针→基因] 多探针最大数: {probe_per_gene.max()}")
print(f"  多探针分布 top 5: {probe_per_gene[probe_per_gene>1].sort_values(ascending=False).head(5).to_dict()}")

# 4) 加载 Step 3 边列表涉及的基因
print("\n加载 Step 3 边列表...")
edges = pd.read_csv(EDGE_FILE)
genes_in_edges = set(edges['source']) | set(edges['target'])
print(f"  边列表涉及的 unique 基因数: {len(genes_in_edges)}")

# 5) 数值化样本列
sample_cols = [c for c in expr_valid.columns if c not in ANNOT_COLS]
print(f"  样本列数: {len(sample_cols)}")
expr_valid[sample_cols] = expr_valid[sample_cols].apply(pd.to_numeric, errors='coerce')
print(f"  数值化完成。NaN 总数: {expr_valid[sample_cols].isna().sum().sum()}")

# 6) 按基因聚合：均值
print("\n按基因聚合（多探针取均值）...")
# 只保留边列表涉及的基因
genes_avail = set(expr_valid['Gene Symbol'].unique()) & genes_in_edges
n_genes_dropped = len(genes_in_edges) - len(genes_avail)
print(f"  边列表基因中可表达的: {len(genes_avail)}")
print(f"  边列表基因中不可表达（被丢弃）: {n_genes_dropped}")

expr_gene = expr_valid[expr_valid['Gene Symbol'].isin(genes_avail)].groupby('Gene Symbol')[sample_cols].mean()
print(f"[Expr Gene] shape = {expr_gene.shape}")

# 7) 检查边列表中因基因缺失而需丢弃的边
src_in = edges['source'].isin(genes_avail)
tgt_in = edges['target'].isin(genes_avail)
edges_keep = edges[src_in & tgt_in]
edges_drop = edges[~(src_in & tgt_in)]
print(f"  边列表中可计算的边: {len(edges_keep)}")
print(f"  边列表中因基因缺失被丢弃: {len(edges_drop)}")
# 基因缺失类型分布
drop_src_only = edges[~src_in & tgt_in].shape[0]
drop_tgt_only = edges[src_in & ~tgt_in].shape[0]
drop_both = edges[~src_in & ~tgt_in].shape[0]
print(f"    - source 缺失: {drop_src_only}")
print(f"    - target 缺失: {drop_tgt_only}")
print(f"    - 双方都缺失: {drop_both}")

# 8) NaN 比例检查
nan_per_gene = expr_gene.isna().sum(axis=1)
print(f"\n每个基因的 NaN 样本数分布:")
print(f"  max: {nan_per_gene.max()}, mean: {nan_per_gene.mean():.1f}")
n_full = (nan_per_gene == 0).sum()
print(f"  无 NaN 的基因数: {n_full} / {len(expr_gene)}")

# 9) 写 gene 表达矩阵
expr_gene.index.name = 'Gene Symbol'
expr_gene.to_csv(OUT_EXPR_GENE, encoding='utf-8-sig')
print(f"\n写出: {OUT_EXPR_GENE}")
print(f"  基因数: {len(expr_gene)}")
print(f"  样本数: {len(sample_cols)}")

# 10) 写 probe→gene 映射
print(f"\n写出 probe→gene 映射...")
mapping = expr_valid[['ProbeSet', 'Gene Symbol']].copy()
mapping['probes_per_gene'] = mapping.groupby('Gene Symbol')['ProbeSet'].transform('size')
mapping = mapping.sort_values(['Gene Symbol', 'ProbeSet'])
mapping.to_csv(OUT_MAP, sep='\t', index=False, encoding='utf-8-sig')
print(f"  映射条目数: {len(mapping)}")
print(f"  写出: {OUT_MAP}")

# 11) 写报告
with open(OUT_REPORT, 'w', encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("Step 4: 探针→基因映射与基因级整合报告\n")
    f.write("=" * 60 + "\n\n")
    f.write("输入:\n")
    f.write(f"  Step 1 hbtrc_pfc_expression.csv (探针级): {expr.shape[0]:,} 探针 × {expr.shape[1]:,} 列\n")
    f.write(f"  Step 3 discovery_edge_list.csv: {len(edges):,} 条边 (m')\n")
    f.write(f"  Step 3 边列表 unique 基因: {len(genes_in_edges):,}\n\n")
    f.write("过滤:\n")
    f.write(f"  因无 Gene Symbol 或 AgHu44K 探针丢弃: {n_drop_nogs:,}\n")
    f.write(f"  有效探针数: {len(expr_valid):,}\n")
    f.write(f"  有效 Gene Symbol 数: {expr_valid['Gene Symbol'].nunique():,}\n\n")
    f.write("探针-基因对应:\n")
    f.write(f"  单探针基因数: {n_one_probe:,}\n")
    f.write(f"  多探针基因数: {n_multi_probe:,} (最大 {probe_per_gene.max()} 探针)\n\n")
    f.write("基因级整合 (按基因聚合, 多探针取均值):\n")
    f.write(f"  边列表基因在表达矩阵中可表达: {len(genes_avail):,}\n")
    f.write(f"  边列表基因在表达矩阵中缺失（被丢弃）: {n_genes_dropped:,}\n")
    f.write(f"  整合后基因数: {len(expr_gene):,}\n")
    f.write(f"  整合后样本数: {len(sample_cols):,}\n")
    f.write(f"  无 NaN 的基因数: {n_full:,} / {len(expr_gene):,}\n\n")
    f.write("边列表影响:\n")
    f.write(f"  Step 3 边列表原始 m': {len(edges):,}\n")
    f.write(f"  基因级整合后可计算边数 m: {len(edges_keep):,}\n")
    f.write(f"  因基因缺失被丢弃的边: {len(edges_drop):,}\n")
    f.write(f"    - source 缺失: {drop_src_only:,}\n")
    f.write(f"    - target 缺失: {drop_tgt_only:,}\n")
    f.write(f"    - 双方都缺失: {drop_both:,}\n\n")
    f.write("=" * 60 + "\n")
    f.write(f"输出: hbtrc_pfc_expr_gene.csv ({len(expr_gene)} genes × {len(sample_cols)} samples)\n")
    f.write(f"输出: probe_to_gene_mapping.txt ({len(mapping)} 映射条目)\n")
    f.write("=" * 60 + "\n")
print(f"写出: {OUT_REPORT}")

print("\n" + "=" * 60)
print("Step 4 完成 ✅")
print("=" * 60)
print(f"关键统计:")
print(f"  - 探针级有效基因: {expr_valid['Gene Symbol'].nunique():,}")
print(f"  - 多探针基因: {n_multi_probe:,}")
print(f"  - 边列表基因可表达: {len(genes_avail):,}")
print(f"  - **基因级整合后 m (实际可算边数) = {len(edges_keep):,}**")
print(f"  - 无 NaN 基因: {n_full:,} / {len(expr_gene):,}")
