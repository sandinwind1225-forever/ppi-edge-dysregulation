"""
Step 6 (v3.0): 全量 PPI 边 Fisher-z 共表达扰动检验（发现集扫描）
- 输入 m=175,263 条边
- 分批向量化计算 AD/Normal 组内 Pearson r + Fisher-z
- 输出 hbtrc_pfc_all_edges_unctrl.csv
- 实时显示进度（百分比 + 已用时间 + ETA）
"""
import os
import time
import pandas as pd
import numpy as np
from scipy import stats

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
EXPR_GENE = os.path.join(BASE, r"step04_探针到基因映射与基因级整合\hbtrc_pfc_expr_gene.csv")
LABELS = os.path.join(BASE, r"step02_样本标签与分组确认\hbtrc_pfc_labels.csv")
EDGES = os.path.join(BASE, r"step03_PPI边宇宙构建\discovery_edge_list.csv")
OUT_DIR = os.path.join(BASE, r"step06_全量PPI边Fisherz扫描")
OUT_RESULT = os.path.join(OUT_DIR, "hbtrc_pfc_all_edges_unctrl.csv")
OUT_REPORT = os.path.join(OUT_DIR, "step06_runtime_report.txt")

os.makedirs(OUT_DIR, exist_ok=True)
BATCH = 5000  # 每批边数

# ============ 加载数据 ============
print("=" * 70)
print("Step 6 (v3.0): 全量 PPI 边 Fisher-z 共表达扰动检验")
print("=" * 70)
t_start = time.time()

print("\n[1/4] 加载基因级表达矩阵...")
expr = pd.read_csv(EXPR_GENE, index_col=0)
print(f"  shape: {expr.shape}  (genes x samples)")

print("\n[2/4] 加载样本分组...")
labels = pd.read_csv(LABELS)
ad_samples = labels[labels['group'] == 'AD']['sample_id'].tolist()
no_samples = labels[labels['group'] == 'Normal']['sample_id'].tolist()
print(f"  AD: {len(ad_samples)}, Normal: {len(no_samples)}")

# 提取 AD 和 Normal 表达矩阵
expr_ad = expr[ad_samples].astype(np.float64)  # genes × n_ad
expr_no = expr[no_samples].astype(np.float64)  # genes × n_no
print(f"  expr_ad shape: {expr_ad.shape}, expr_no shape: {expr_no.shape}")

# 基因 → 行号映射（用于快速索引）
gene_to_idx = {g: i for i, g in enumerate(expr.index.tolist())}
print(f"  gene_to_idx 映射: {len(gene_to_idx)}")

print("\n[3/4] 加载边列表...")
edges = pd.read_csv(EDGES)
m = len(edges)
print(f"  边数 m = {m:,}")

# 把 source/target 转为行号
src_idx = edges['source'].map(gene_to_idx).values
tgt_idx = edges['target'].map(gene_to_idx).values
n_missing = (np.isnan(src_idx) | np.isnan(tgt_idx)).sum()
if n_missing > 0:
    print(f"  ⚠️ {n_missing} 条边的基因未在表达矩阵中（理论应为 0）")

# 过滤掉缺失基因的边（保险起见）
valid = ~(np.isnan(src_idx) | np.isnan(tgt_idx))
src_idx = src_idx[valid].astype(int)
tgt_idx = tgt_idx[valid].astype(int)
m_valid = len(src_idx)
print(f"  实际可算边数: {m_valid:,}")

# ============ Fisher-z 函数 ============
def fisher_z_test(r_ad, n_ad, r_no, n_no):
    """
    Fisher z 变换检验两组 Pearson r 是否显著不同
    Z = (z_ad - z_no) / sqrt(1/(n_ad-3) + 1/(n_no-3))
    近似 (n-3) 来自方法学手册 §3.5
    """
    # 避免 r=±1 时 z 爆炸
    r_ad_c = np.clip(r_ad, -0.999999, 0.999999)
    r_no_c = np.clip(r_no, -0.999999, 0.999999)
    z_ad = np.arctanh(r_ad_c)
    z_no = np.arctanh(r_no_c)
    se = np.sqrt(1.0 / (n_ad - 3) + 1.0 / (n_no - 3))
    Z = (z_ad - z_no) / se
    # 双侧 p
    p = 2 * (1 - stats.norm.cdf(np.abs(Z)))
    return Z, p

# ============ 分批向量化计算 ============
print("\n[4/4] 分批计算 (batch={})...".format(BATCH))
n_ad = expr_ad.shape[1]
n_no = expr_no.shape[1]

# 预分配结果数组
r_ad_arr = np.zeros(m_valid, dtype=np.float64)
r_no_arr = np.zeros(m_valid, dtype=np.float64)
Z_arr = np.zeros(m_valid, dtype=np.float64)
p_arr = np.zeros(m_valid, dtype=np.float64)
n_ad_actual = np.zeros(m_valid, dtype=np.int32)
n_no_actual = np.zeros(m_valid, dtype=np.int32)

n_batches = (m_valid + BATCH - 1) // BATCH
t0 = time.time()
last_print = t0

for b in range(n_batches):
    s = b * BATCH
    e = min(s + BATCH, m_valid)
    bi = e - s  # 本批实际条数

    src_batch = src_idx[s:e]
    tgt_batch = tgt_idx[s:e]

    # 提取 AD 表达：(bi*2) x n_ad
    ad_idx = np.empty(bi * 2, dtype=int)
    ad_idx[0::2] = src_batch
    ad_idx[1::2] = tgt_batch
    ad_block = expr_ad.values[ad_idx, :]  # (2*bi) x n_ad

    # 提取 NO 表达
    no_block = expr_no.values[ad_idx, :]  # (2*bi) x n_no

    # 计算相关系数矩阵
    # np.corrcoef 对行计算 → 返回 (2*bi)x(2*bi) 矩阵
    # 因为可能有 NaN，用 masked 处理
    # 为效率，用手写向量化：
    #   对每对 (i, j) 计算 corr(X[i], X[j])
    # 用 (X - X.mean(1, keepdims=True)) 标准化
    def corr_pairs(X):
        # X: (2*bi) x n
        Xc = X - X.mean(axis=1, keepdims=True)
        Xs = Xc / (Xc.std(axis=1, keepdims=True) + 1e-12)
        # 归一化相关矩阵 = (Xs @ Xs.T) / (n-1)
        # 修正 (v3.0 校验): Xs 已用 ddof=0 标准化, 点积再除以 n(非 n-1) 才等于 Pearson r
        # 原代码除以 (n-1) 会输出 n/(n-1)*r, 导致相关系数系统性偏高 ~0.26%~0.61%
        C = (Xs @ Xs.T) / X.shape[1]
        # 提取配对 (0,1), (2,3), ... 的对角配对
        rows = np.arange(0, X.shape[0], 2)
        cols = np.arange(1, X.shape[0], 2)
        return C[rows, cols]  # bi 长度向量

    r_ad = corr_pairs(ad_block)
    r_no = corr_pairs(no_block)

    # 记录有效样本数（去除 NaN 后）
    n_ad_use = (~np.isnan(ad_block[0::2]) & ~np.isnan(ad_block[1::2])).sum(axis=1)
    n_no_use = (~np.isnan(no_block[0::2]) & ~np.isnan(no_block[1::2])).sum(axis=1)

    # Fisher-z
    Z, p = fisher_z_test(r_ad, n_ad, r_no, n_no)

    # 处理 r=NaN（完全无变异）：Z=0, p=1
    r_ad = np.where(np.isnan(r_ad), 0, r_ad)
    r_no = np.where(np.isnan(r_no), 0, r_no)
    Z = np.where(np.isnan(Z), 0, Z)
    p = np.where(np.isnan(p), 1, p)

    r_ad_arr[s:e] = r_ad
    r_no_arr[s:e] = r_no
    Z_arr[s:e] = Z
    p_arr[s:e] = p
    n_ad_actual[s:e] = n_ad_use
    n_no_actual[s:e] = n_no_use

    # 进度显示：每 5% 一次 + 每 30s 一次
    now = time.time()
    pct = e / m_valid * 100
    if (now - last_print > 5) or (b == n_batches - 1):
        elapsed = now - t0
        speed = e / elapsed
        eta = (m_valid - e) / speed if speed > 0 else 0
        print(f"  进度: {e:>8,}/{m_valid:,} ({pct:5.1f}%)  "
              f"已用 {elapsed:6.1f}s  速度 {speed:>7.0f} edges/s  "
              f"ETA {eta:6.1f}s", flush=True)
        last_print = now

t_compute = time.time() - t0
print(f"\n计算完成: {t_compute:.1f}s")

# ============ 组装结果 ============
print("\n组装结果...")
result = pd.DataFrame({
    'source': edges.loc[valid, 'source'].values,
    'target': edges.loc[valid, 'target'].values,
    'weight': edges.loc[valid, 'weight'].values,
    'r_AD': r_ad_arr,
    'r_NO': r_no_arr,
    'Z': Z_arr,
    'p_unctrl': p_arr,
    'n_AD': n_ad_actual,
    'n_NO': n_no_actual,
})
# 按 p_unctrl 升序排列
result = result.sort_values('p_unctrl').reset_index(drop=True)
result.to_csv(OUT_RESULT, index=False, encoding='utf-8-sig')
print(f"写出: {OUT_RESULT}")
print(f"  行数: {len(result):,}")

# ============ 统计 ============
print("\n" + "=" * 70)
print("Step 6 结果统计")
print("=" * 70)
print(f"m = {len(result):,} 条边")
print(f"\np_unctrl 分布:")
for thr in [1e-10, 1e-5, 1e-3, 0.01, 0.05]:
    n = (result['p_unctrl'] < thr).sum()
    print(f"  p < {thr}: {n:>6} 条 ({n/len(result)*100:.2f}%)")
print(f"\nBonferroni 阈值 = 0.05/m = {0.05/len(result):.3e}")
print(f"通过 Bonferroni 边数: {(result['p_unctrl'] < 0.05/len(result)).sum()}")

print(f"\n|Z| 分布:")
for thr in [2, 3, 4, 5]:
    n = (result['Z'].abs() > thr).sum()
    print(f"  |Z| > {thr}: {n:>6} 条")

print(f"\n扰动方向 (sign(Z)):")
n_pos = (result['Z'] > 0).sum()
n_neg = (result['Z'] < 0).sum()
n_zero = (result['Z'] == 0).sum()
print(f"  Z > 0 (AD 中正相关增强): {n_pos:,}")
print(f"  Z < 0 (AD 中正相关减弱或符号翻转): {n_neg:,}")
print(f"  Z = 0 (无效): {n_zero:,}")

print(f"\nr_AD 范围: [{result['r_AD'].min():.3f}, {result['r_AD'].max():.3f}], mean={result['r_AD'].mean():.3f}")
print(f"r_NO 范围: [{result['r_NO'].min():.3f}, {result['r_NO'].max():.3f}], mean={result['r_NO'].mean():.3f}")

# Top 10
print(f"\nTop 10 扰动最强的边 (按 p_unctrl 升序):")
print(result.head(10)[['source', 'target', 'r_AD', 'r_NO', 'Z', 'p_unctrl']].to_string(index=False))

# ============ 写出报告 ============
total_t = time.time() - t_start
with open(OUT_REPORT, 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("Step 6 (v3.0) 运行报告\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"输入: {m_valid:,} 条 PPI 边 (来自 Step 3)\n")
    f.write(f"分批大小: {BATCH}\n")
    f.write(f"总计算时间: {total_t:.1f}s\n\n")
    f.write(f"p_unctrl 阈值通过数:\n")
    for thr in [1e-10, 1e-5, 1e-3, 0.01, 0.05]:
        n = (result['p_unctrl'] < thr).sum()
        f.write(f"  p < {thr}: {n:,} ({n/len(result)*100:.2f}%)\n")
    f.write(f"\nBonferroni 阈值 = 0.05/m = {0.05/len(result):.3e}\n")
    f.write(f"通过 Bonferroni 边数: {(result['p_unctrl'] < 0.05/len(result)).sum()}\n\n")
    f.write(f"扰动方向:\n")
    f.write(f"  Z > 0 (AD 中正相关增强): {n_pos:,}\n")
    f.write(f"  Z < 0 (AD 中正相关减弱或符号翻转): {n_neg:,}\n\n")
    f.write(f"输出: hbtrc_pfc_all_edges_unctrl.csv ({len(result):,} 行)\n")
print(f"\n写出: {OUT_REPORT}")
print(f"\n总耗时: {total_t:.1f}s")
print("\n" + "=" * 70)
print("Step 6 完成")
print("=" * 70)
