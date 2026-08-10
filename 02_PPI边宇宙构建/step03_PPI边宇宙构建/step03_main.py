"""
Step 3: 全量 PPI 边宇宙构建（从 ppi_edges.csv）
- 加载 ppi_edges.csv (source, target, weight)
- 按 weight ≥ 0.7 过滤（该文件已天然满足）
- 与 Step 1 表达矩阵中能映射到基因的集合取交集
- 去重 A-B / B-A 视为同一条，保留 weight 最大值
- 输出 discovery_edge_list.csv 和 edge_universe_stats.txt
"""
import os
import pandas as pd
import numpy as np

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
PPI_FILE = os.path.join(BASE, r"data\other\ppi_edges.csv")
EXPR_FILE = os.path.join(BASE, r"指挥者和执行者交互区\step01_数据读取与表达矩阵构建\hbtrc_pfc_expression.csv")
OUT_DIR = os.path.join(BASE, r"step03_PPI边宇宙构建")
WEIGHT_THRESH = 0.7

OUT_EDGES = os.path.join(OUT_DIR, "discovery_edge_list.csv")
OUT_STATS = os.path.join(OUT_DIR, "edge_universe_stats.txt")

# ============ 加载 PPI 边 ============
ppi = pd.read_csv(PPI_FILE)
print(f"[PPI 原始] shape = {ppi.shape}")
print(f"  weight 范围: [{ppi['weight'].min()}, {ppi['weight'].max()}]")

# 1) weight 阈值过滤
ppi_f = ppi[ppi['weight'] >= WEIGHT_THRESH].copy()
print(f"[weight ≥ {WEIGHT_THRESH}] 边数 = {len(ppi_f)}")

# 2) 加载表达矩阵中可测基因（带 Gene Symbol 的非 AgHu44K 探针对应的基因）
print("\n加载表达矩阵...")
# 只读必要列
expr = pd.read_csv(EXPR_FILE, usecols=['ProbeSet', 'Gene Symbol'], dtype=str)
print(f"[Expr] 探针数 = {len(expr)}")

# 过滤 Gene Symbol：去掉 None、空、以 AgHu44K 开头的无名探针
gs = expr['Gene Symbol'].fillna('').astype(str).str.strip()
mask_valid = (gs != '') & (~gs.str.startswith('AgHu44K'))
valid_genes = set(gs[mask_valid].unique())
print(f"[Expr] 有效 Gene Symbol 数 = {len(valid_genes)}")

# 3) 取两端基因都在 valid_genes 中的边
mask_src = ppi_f['source'].isin(valid_genes)
mask_tgt = ppi_f['target'].isin(valid_genes)
ppi_in = ppi_f[mask_src & mask_tgt].copy()
print(f"\n[两端基因都可测] 边数 = {len(ppi_in)}")
n_drop_src = mask_src.sum()  # 实际上是被保留的，lost_src = ~mask_src.sum()
n_dropped = len(ppi_f) - len(ppi_in)
print(f"  因基因不在表达矩阵丢失的边数 = {n_dropped}")

# 4) 去重 A-B / B-A，保留 weight 最大值
# 用 sorted tuple 作为无向对 key
ppi_in['pair'] = ppi_in.apply(lambda r: tuple(sorted([r['source'], r['target']])), axis=1)
print(f"\n[无向对去重前] 边数 = {len(ppi_in)}")
# 对同一 pair，按 weight 最大保留
ppi_dedup = ppi_in.sort_values('weight', ascending=False).drop_duplicates('pair', keep='first')
print(f"[无向对去重后] 边数 = {len(ppi_dedup)}")

# 自环检验
self_loop = ppi_dedup[ppi_dedup['source'] == ppi_dedup['target']]
print(f"[自环] 数 = {len(self_loop)}（应为 0）")

# 5) 整理输出
out = ppi_dedup[['source', 'target', 'weight']].sort_values(
    ['source', 'target']
).reset_index(drop=True)

# ============ 写出 ============
out.to_csv(OUT_EDGES, index=False, encoding='utf-8-sig')
print(f"\n写出: {OUT_EDGES}")
print(f"  边数: {len(out)}")

# 统计涉及的基因数
all_genes_in_edges = set(out['source']) | set(out['target'])
print(f"  涉及的 unique 基因数: {len(all_genes_in_edges)}")

# ============ 统计报告 ============
with open(OUT_STATS, 'w', encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("Step 3: PPI 边宇宙统计报告\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"数据来源: data/other/ppi_edges.csv\n")
    f.write(f"weight 阈值: ≥ {WEIGHT_THRESH}\n\n")
    f.write("-" * 60 + "\n")
    f.write("边数流:\n")
    f.write(f"  原始 PPI 边数:                       {len(ppi):>10,}\n")
    f.write(f"  weight ≥ {WEIGHT_THRESH} 边数:                    {len(ppi_f):>10,}\n")
    f.write(f"  两端基因都在表达矩阵可测的边数:     {len(ppi_in):>10,}\n")
    f.write(f"  去重 A-B / B-A 后边数 (m):         {len(out):>10,}\n")
    f.write(f"  涉及的 unique 基因数:                {len(all_genes_in_edges):>10,}\n\n")
    f.write("-" * 60 + "\n")
    f.write(f"表达矩阵覆盖:\n")
    f.write(f"  表达矩阵总探针数:                    {len(expr):>10,}\n")
    f.write(f"  表达矩阵中有效 Gene Symbol 数:       {len(valid_genes):>10,}\n")
    f.write(f"  有效基因中被 PPI 边覆盖数:           {len(all_genes_in_edges):>10,}\n")
    f.write(f"  覆盖率 = PPI覆盖/有效基因:           {len(all_genes_in_edges)/len(valid_genes)*100:>9.2f}%\n\n")
    f.write("-" * 60 + "\n")
    f.write(f"weight 分布（去重后, m = {len(out)} 条）:\n")
    bins = [0.7, 0.8, 0.9, 0.95, 1.0]
    counts = pd.cut(out['weight'], bins=bins).value_counts().sort_index()
    for interval, c in counts.items():
        f.write(f"  {interval}: {c:>8,}\n")
    f.write(f"\n  mean: {out['weight'].mean():.4f}\n")
    f.write(f"  median: {out['weight'].median():.4f}\n\n")
    f.write("=" * 60 + "\n")
    f.write(f"输出: discovery_edge_list.csv ({len(out)} 条边)\n")
    f.write("=" * 60 + "\n")
print(f"写出: {OUT_STATS}")

print("\n" + "=" * 60)
print("Step 3 完成 ✅")
print("=" * 60)
print(f"输出物:")
print(f"  - {OUT_EDGES}")
print(f"  - {OUT_STATS}")
print(f"\n关键统计:")
print(f"  - 原始边数: {len(ppi):,}")
print(f"  - weight≥0.7 后: {len(ppi_f):,}")
print(f"  - 两端可测: {len(ppi_in):,}")
print(f"  - 去重后 m = {len(out):,}")
print(f"  - 涉及 unique 基因: {len(all_genes_in_edges):,}")
print(f"  - 有效基因覆盖率: {len(all_genes_in_edges)/len(valid_genes)*100:.2f}%")
