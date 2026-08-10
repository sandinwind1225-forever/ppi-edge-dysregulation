"""
Step 6 (v3.0) 独立校验脚本
- 从 Step 4 原始基因级矩阵 + Step 2 标签 + Step 3 边列表，重新计算 r_AD / r_NO / Z / p
- 与 step06 输出 hbtrc_pfc_all_edges_unctrl.csv 逐边比对
- 重点验证：
  (1) 向量化结果是否等于 np.corrcoef 逐条计算
  (2) Fisher-z 公式是否数学正确
  (3) n_AD 实际样本数（去除 NaN 后）是否真的用于检验（潜在隐患诊断）
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
EXPR_GENE = os.path.join(BASE, r"step04_探针到基因映射与基因级整合\hbtrc_pfc_expr_gene.csv")
LABELS    = os.path.join(BASE, r"step02_样本标签与分组确认\hbtrc_pfc_labels.csv")
EDGES     = os.path.join(BASE, r"step03_PPI边宇宙构建\discovery_edge_list.csv")
OUT       = os.path.join(BASE, r"step06_全量PPI边Fisherz扫描\hbtrc_pfc_all_edges_unctrl.csv")

print("加载数据 ...")
expr = pd.read_csv(EXPR_GENE, index_col=0)
labels = pd.read_csv(LABELS)
ad_samples = labels[labels['group'] == 'AD']['sample_id'].tolist()
no_samples = labels[labels['group'] == 'Normal']['sample_id'].tolist()
expr_ad = expr[ad_samples].astype(np.float64).values   # genes x n_ad
expr_no = expr[no_samples].astype(np.float64).values   # genes x n_no
gene_pos = {g: i for i, g in enumerate(expr.index.tolist())}
n_ad, n_no = expr_ad.shape[1], expr_no.shape[1]
print(f"  n_AD={n_ad}, n_NO={n_no}, genes={expr.shape[0]}")

out = pd.read_csv(OUT)

# ---- 诊断1：NaN 处理 —— 统计实际有 NaN 的边 ----
def count_nan_in_group(mat, gpos, src, tgt):
    i, j = gpos[src], gpos[tgt]
    a = mat[i]; b = mat[j]
    return int(np.isnan(a).sum() + np.isnan(b).sum())

nan_edges = 0
for _, row in out.iterrows():
    na_ad = count_nan_in_group(expr_ad, gene_pos, row['source'], row['target'])
    na_no = count_nan_in_group(expr_no, gene_pos, row['source'], row['target'])
    if na_ad > 0 or na_no > 0:
        nan_edges += 1
print(f"\n[诊断1] 含任意 NaN 样本的边（基因在 AD 或 Normal 组有缺失）: {nan_edges:,} / {len(out):,}")
print(f"  报告中 Z==0 的边（p=1, 被判定无效）: {(out['Z']==0).sum():,}")
print(f"  -> 两者应一致：{ '[OK]一致' if nan_edges == (out['Z']==0).sum() else '[WARN]不一致' }")

# ---- 诊断2：向量化 vs np.corrcoef（独立重算）----
print("\n[诊断2] 分层抽样 600 条边，独立用 np.corrcoef 重算 r_AD/r_NO 并比对 ...")
rng = np.random.default_rng(42)
idx_top = out.index[:100].tolist()
idx_bot = out.index[-100:].tolist()
idx_mid = rng.choice(out.index[100:-100], size=400, replace=False).tolist()
sel = idx_top + idx_bot + idx_mid

max_diff_r_ad = max_diff_r_no = max_diff_Z = max_diff_p = 0.0
mismatch = 0
for ix in sel:
    row = out.loc[ix]
    i, j = gene_pos[row['source']], gene_pos[row['target']]
    # 独立逐条计算
    ra = np.corrcoef(expr_ad[i], expr_ad[j])[0, 1]
    rn = np.corrcoef(expr_no[i], expr_no[j])[0, 1]
    if np.isnan(ra) or np.isnan(rn):
        ra = 0.0 if np.isnan(ra) else ra
        rn = 0.0 if np.isnan(rn) else rn
    # Fisher-z
    ra_c = np.clip(ra, -0.999999, 0.999999)
    rn_c = np.clip(rn, -0.999999, 0.999999)
    za = np.arctanh(ra_c); zn = np.arctanh(rn_c)
    se = np.sqrt(1.0/(n_ad-3) + 1.0/(n_no-3))
    Z = (za - zn)/se
    p = 2*(1 - stats.norm.cdf(abs(Z)))
    max_diff_r_ad = max(max_diff_r_ad, abs(ra - row['r_AD']))
    max_diff_r_no = max(max_diff_r_no, abs(rn - row['r_NO']))
    max_diff_Z    = max(max_diff_Z, abs(Z - row['Z']))
    max_diff_p    = max(max_diff_p, abs(p - row['p_unctrl']))
    if abs(ra - row['r_AD']) > 1e-6 or abs(rn - row['r_NO']) > 1e-6:
        mismatch += 1

print(f"  比对边数: {len(sel)}")
print(f"  r_AD max |diff| = {max_diff_r_ad:.3e}")
print(f"  r_NO max |diff| = {max_diff_r_no:.3e}")
print(f"  Z    max |diff| = {max_diff_Z:.3e}")
print(f"  p    max |diff| = {max_diff_p:.3e}")
print(f"  r 偏差>1e-6 的边数: {mismatch}")
print(f"  结论: {'[OK] 向量化 == np.corrcoef' if max_diff_r_ad<1e-9 and max_diff_r_no<1e-9 else '[WARN] 存在偏差'}")

# ---- 诊断3：Fisher-z 公式数学检查（用 Top1 边手算）----
print("\n[诊断3] Fisher-z 公式复核（Top1 边）...")
r0 = out.iloc[0]
ra_c = np.clip(r0['r_AD'], -0.999999, 0.999999)
rn_c = np.clip(r0['r_NO'], -0.999999, 0.999999)
za, zn = np.arctanh(ra_c), np.arctanh(rn_c)
se = np.sqrt(1.0/(n_ad-3) + 1.0/(n_no-3))
Z_ref = (za - zn)/se
p_ref = 2*(1 - stats.norm.cdf(abs(Z_ref)))
print(f"  r_AD={r0['r_AD']:.4f}, r_NO={r0['r_NO']:.4f}")
print(f"  手算 Z={Z_ref:.6f} vs 输出 Z={r0['Z']:.6f}  -> {'[OK]' if abs(Z_ref-r0['Z'])<1e-9 else '[WARN]'}")
print(f"  手算 p={p_ref:.3e} vs 输出 p={r0['p_unctrl']:.3e}  -> {'[OK]' if abs(p_ref-r0['p_unctrl'])<1e-12 else '[WARN]'}")

# ---- 诊断4：Bonferroni 与方向分布复核 ----
print("\n[诊断4] Bonferroni 阈值与方向分布复核 ...")
thr = 0.05 / len(out)
n_bonf = (out['p_unctrl'] < thr).sum()
n_pos = (out['Z'] > 0).sum(); n_neg = (out['Z'] < 0).sum(); n_zero = (out['Z'] == 0).sum()
print(f"  Bonferroni 阈值 = {thr:.3e}")
print(f"  通过 Bonferroni 边数: {n_bonf:,}  (执行者报告 5,553) -> {'[OK]一致' if n_bonf==5553 else '[WARN]不一致'}")
print(f"  Z>0: {n_pos:,} ({n_pos/len(out)*100:.1f}%)")
print(f"  Z<0: {n_neg:,} ({n_neg/len(out)*100:.1f}%)")
print(f"  Z=0: {n_zero:,} ({n_zero/len(out)*100:.1f}%)")

# ---- 诊断5（关键隐患）：n_AD 实际样本数是否真正用于检验 ----
print("\n[诊断5] 潜在隐患：实际样本数用全组 n 还是去 NaN 的 n_ad_use？")
# 检验逻辑：若某边存在 NaN 但 n_AD 列仍 = 383（满组），说明 SE 用了满组 n
# 而 r 因 NaN 被置 0 -> 该边无论数据如何都被判 p=1。验证输出中 Z=0 边的 n_AD 分布：
z0 = out[out['Z'] == 0]
print(f"  Z=0 边中 n_AD 列 = {n_ad}（满组）的占比: {(z0['n_AD']==n_ad).mean()*100:.1f}%")
print(f"  -> 若含 NaN 的边 n_AD 仍记作满组 {n_ad}，则其 '实际有效样本数' 未纳入 SE，")
print(f"     且 r 被强制置 0（丢失真实共变）。这是保守但需记录的偏差。")

print("\n=== Step 6 校验完成 ===")
