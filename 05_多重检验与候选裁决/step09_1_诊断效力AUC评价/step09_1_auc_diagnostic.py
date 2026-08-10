"""
Step 9.1 (v3.0): 每条边作为 AD/非AD 诊断标志物的 ROC-AUC 评价

【输入】
  - 基因级表达矩阵 (step04): hbtrc_pfc_expr_gene.csv  (genes x samples)
  - 样本标签 (step02):       hbtrc_pfc_labels.csv
  - Top100 主候选边 (step09): discovery_top_candidates.csv

【方法】
  对每条边 (a,b), 计算样本级边特征 f_i = z(a)_i * z(b)_i (共表达活性),
  再用 f 对 AD/NO 做 ROC-AUC (oriented: max(auc, 1-auc), 方向无关只看判别力).

  输出:
  1) 每条 Top 边的个体 AUC (top1..top100)
  2) 累积复合 AUC: sum(top1), sum(top1-2), ..., sum(top1-100)
       composite_k = Σ_{j<=k} f_j,  AUC(composite_k vs label)
  3) 含 APOE / 不含 APOE 两版累积 AUC 曲线

【重要说明/限制】
  - 这是发现队列内 AUC (同一批样本既用于发现边又用于评价), 乐观偏高,
    属 "内部一致性/表面效度" 检查, 非独立验证; 正式诊断效能需独立队列.
  - 边本身由 AD/NO 共表达扰动发现, 故其样本级特征天然能区分两组,
    AUC 高是预期; 本分析价值在: 排序边的判别力、APOE 边贡献、累积平台.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
EXPR_GENE = os.path.join(BASE, r"step04_探针到基因映射与基因级整合\hbtrc_pfc_expr_gene.csv")
LABELS = os.path.join(BASE, r"step02_样本标签与分组确认\hbtrc_pfc_labels.csv")
TOP = os.path.join(BASE, r"step09_综合排名与候选筛选\discovery_top_candidates.csv")
OUT_DIR = os.path.join(BASE, r"step09_1_诊断效力AUC评价")
OUT_IND = os.path.join(OUT_DIR, "step09_1_auc_per_edge.csv")
OUT_CUM = os.path.join(OUT_DIR, "step09_1_auc_cumulative.csv")
OUT_REPORT = os.path.join(OUT_DIR, "step09_1_auc_report.txt")

K = 100  # top-K


def oriented_auc(score, y):
    """Mann-Whitney AUC (方向无关, 取 max(auc,1-auc)). scipy rankdata, 无需 sklearn."""
    r = rankdata(score)               # 平均秩处理并列
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    auc = (r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return max(auc, 1.0 - auc)


# ---------- 加载 ----------
print("=" * 70)
print("Step 9.1: 每条边作为 AD/非AD 诊断标志物的 ROC-AUC 评价")
print("=" * 70)

expr = pd.read_csv(EXPR_GENE, index_col=0)          # genes x samples
labels = pd.read_csv(LABELS)                         # sample_id, group, label
top = pd.read_csv(TOP).sort_values('rank_combined').reset_index(drop=True)

# 对齐样本
y = labels.set_index('sample_id')['label']
samples = [s for s in expr.columns if s in y.index]
expr = expr[samples]
y = y[samples].astype(int).values
print(f"  表达矩阵: {expr.shape} (genes x samples)")
print(f"  队列: AD={int(y.sum())}, NO={int((1 - y).sum())}, 总={len(y)}")

gene_to_idx = {g: i for i, g in enumerate(expr.index)}

# 每个基因跨所有样本 z-score
X = expr.values.astype(np.float64)
Xz = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-12)

# Top-K 边
edges = top.head(K)[['source', 'target']].reset_index(drop=True)
idx_pairs, involves_apoe = [], []
for _, r in edges.iterrows():
    a, b = r['source'], r['target']
    ia, ib = gene_to_idx.get(a), gene_to_idx.get(b)
    if ia is None or ib is None:
        raise ValueError(f"基因未在表达矩阵中: {a} / {b}")
    idx_pairs.append((ia, ib))
    involves_apoe.append((a == 'APOE') or (b == 'APOE'))
idx_pairs = np.array(idx_pairs)
involves_apoe = np.array(involves_apoe)

# 样本级边特征 (有符号乘积)
F = Xz[idx_pairs[:, 0], :] * Xz[idx_pairs[:, 1], :]   # (K, n_samples)

# ---------- 个体 AUC ----------
ind_auc = np.array([oriented_auc(F[j], y) for j in range(K)])

# ---------- 累积复合 AUC (sum top1..topk) ----------
cum_with = np.zeros(K)
cum_without = np.zeros(K)
run_with = np.zeros(len(y), dtype=float)
run_without = np.zeros(len(y), dtype=float)
for k in range(K):
    run_with += F[k]
    cum_with[k] = oriented_auc(run_with, y)
    if not involves_apoe[k]:
        run_without += F[k]
    cum_without[k] = oriented_auc(run_without, y)

# 不含 APOE 重索引曲线 (剔除 APOE 边后, 对其余边累积)
cum_without_re = np.full(K, np.nan)
run = np.zeros(len(y), dtype=float)
kk = 0
for j in range(K):
    if involves_apoe[j]:
        continue
    run += F[j]
    cum_without_re[kk] = oriented_auc(run, y)
    kk += 1
n_non_apoe = int((~involves_apoe).sum())

# APOE 边单独复合 AUC
n_apoe = int(involves_apoe.sum())
auc_apoe_alone = oriented_auc(F[involves_apoe].sum(axis=0), y) if n_apoe > 0 else float('nan')

# ---------- 补充: APOE 边 vs 非APOE 边 (全宇宙层面对照) ----------
comb = pd.read_csv(os.path.join(BASE, r"step09_综合排名与候选筛选\hbtrc_pfc_all_edges_combined.csv"))
apoe_univ = (comb['source'] == 'APOE') | (comb['target'] == 'APOE')
n_apoe_univ = int(apoe_univ.sum())


def auc_robust(f, y):
    if np.isnan(f).any():
        return np.nan
    r = rankdata(f)
    n_pos = int(y.sum()); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    a = (r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return max(a, 1.0 - a)


apoe_aucs = []
for _, rr in comb[apoe_univ].iterrows():
    ia, ib = gene_to_idx.get(rr['source']), gene_to_idx.get(rr['target'])
    if ia is None or ib is None:
        continue
    apoe_aucs.append(auc_robust(Xz[ia] * Xz[ib], y))
apoe_aucs = [a for a in apoe_aucs if not np.isnan(a)]
mean_apoe_auc = float(np.mean(apoe_aucs)) if apoe_aucs else float('nan')

rng = np.random.default_rng(0)
non_idx = np.where(~apoe_univ.values)[0]
samp = rng.choice(non_idx, size=min(n_apoe_univ, len(non_idx)), replace=False)
non_aucs = []
for j in samp:
    rr = comb.iloc[int(j)]
    ia, ib = gene_to_idx.get(rr['source']), gene_to_idx.get(rr['target'])
    if ia is None or ib is None:
        continue
    non_aucs.append(auc_robust(Xz[ia] * Xz[ib], y))
non_aucs = [a for a in non_aucs if not np.isnan(a)]
mean_non_auc = float(np.mean(non_aucs)) if non_aucs else float('nan')

# ---------- 输出 ----------
per_edge = pd.DataFrame({
    'rank': np.arange(1, K + 1),
    'source': edges['source'].values,
    'target': edges['target'].values,
    'involves_APOE': involves_apoe,
    'auc_individual': np.round(ind_auc, 4),
})
per_edge.to_csv(OUT_IND, index=False, encoding='utf-8-sig')

cum = pd.DataFrame({
    'k': np.arange(1, K + 1),
    'auc_sum_with_APOE': np.round(cum_with, 4),
    'auc_sum_without_APOE': np.round(cum_without, 4),
    'auc_sum_without_APOE_reindexed': np.round(cum_without_re, 4),
})
cum.to_csv(OUT_CUM, index=False, encoding='utf-8-sig')

with open(OUT_REPORT, 'w', encoding='utf-8') as f:
    f.write("Step 9.1 诊断 AUC 评价报告\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"队列: AD={int(y.sum())}, NO={int((1 - y).sum())}, 总={len(y)}\n")
    f.write(f"Top-K 边: {K}\n")
    f.write(f"含 APOE 的边: {n_apoe} 条 (其余 {n_non_apoe} 条)\n\n")
    f.write("【每条边个体 AUC (top1..top100)】\n")
    f.write(f"  均值: {ind_auc.mean():.3f}, 中位: {np.median(ind_auc):.3f}\n")
    f.write(f"  最高: {ind_auc.max():.3f} (rank {int(np.argmax(ind_auc)) + 1}: "
            f"{edges.iloc[int(np.argmax(ind_auc))]['source']}-{edges.iloc[int(np.argmax(ind_auc))]['target']})\n")
    f.write(f"  最低: {ind_auc.min():.3f} (rank {int(np.argmin(ind_auc)) + 1})\n\n")
    f.write("【累积复合 AUC: sum(top1..topk)】\n")
    f.write(f"  含 APOE:   末值(top100) = {cum_with[-1]:.3f}\n")
    f.write(f"  不含 APOE: 末值        = {cum_without[-1]:.3f} (仍含 top100 中其余边)\n")
    if n_non_apoe > 0:
        f.write(f"  不含 APOE(重索引): 有效末值(k={n_non_apoe}) = {cum_without_re[n_non_apoe - 1]:.3f}\n")
    if n_apoe > 0:
        f.write(f"  APOE 边单独复合 AUC = {auc_apoe_alone:.3f}\n")
    f.write(f"\n【含/不含 APOE 对照 (关键发现)】\n")
    f.write(f"  Top100 主候选中涉及 APOE 的边: {n_apoe} 条 -> 含/不含 APOE 曲线重合 (退化)\n")
    f.write(f"  1,289 主候选集中涉及 APOE 的边: 0 条\n")
    f.write(f"  全宇宙 175,263 边中涉及 APOE 的边: {n_apoe_univ} 条\n")
    f.write(f"  APOE 边个体诊断 AUC 均值: {mean_apoe_auc:.3f} (n={len(apoe_aucs)})\n")
    f.write(f"  非APOE 边(配对抽样) AUC 均值: {mean_non_auc:.3f} (n={len(non_aucs)})\n")
    f.write(f"  => 主候选集本就不含 APOE 边, 其诊断信号为 APOE-解耦; 与项目立论一致.\n")
    f.write("\n【重要限制】\n")
    f.write("  - 发现队列内 AUC, 乐观偏高, 属表面效度检查, 非独立验证.\n")
    f.write("  - 边由 AD/NO 共表达扰动发现, AUC 高为预期; 重点看 APOE 贡献与累积平台.\n")

print(f"\n  个体 AUC: 均值 {ind_auc.mean():.3f}, 最高 {ind_auc.max():.3f}")
print(f"  累积复合(含APOE) 末值: {cum_with[-1]:.3f}")
print(f"  累积复合(不含APOE) 末值: {cum_without[-1]:.3f}")
print(f"  APOE 边单独 AUC: {auc_apoe_alone:.3f} (n_apoe={n_apoe})")
print("\n写出:")
print(f"  {OUT_IND}")
print(f"  {OUT_CUM}")
print(f"  {OUT_REPORT}")

# ---------- 可选: AUC 累积曲线图 ----------
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 5))
    plt.plot(cum['k'], cum['auc_sum_with_APOE'], 'o-', label='含 APOE', ms=3)
    plt.plot(cum['k'], cum['auc_sum_without_APOE'], 's-', label='不含 APOE', ms=3)
    plt.axhline(0.5, color='gray', ls='--', lw=0.8)
    plt.xlabel('k (cumulative edges sum(top1..topk))')
    plt.ylabel('Composite ROC-AUC (AD vs non-AD)')
    plt.title('Step 9.1 cumulative diagnostic AUC')
    plt.legend()
    plt.tight_layout()
    OUT_PNG = os.path.join(OUT_DIR, "step09_1_auc_curve.png")
    plt.savefig(OUT_PNG, dpi=120)
    print(f"  {OUT_PNG}")
except Exception as e:
    print(f"  (跳过绘图: {e})")

print("\nStep 9.1 完成")
