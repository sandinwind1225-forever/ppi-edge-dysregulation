"""
Step 7 (v3.0): 全量 PPI 边 APOE 代理偏相关控制扫描（敏感性分析）

【★ 定位】受过度控制风险约束，本步为【敏感性分析】，不作为唯一主控制。
主证据以 Step 8 分层为硬证据。

【★ 强制应对（v3.0·全局挑战二）】
- 必须并列输出控制前后 p 值，禁止只给 p_ctrl
- shrink_flag 判定: p_unctrl<0.05 且 p_ctrl 相对 p_unctrl 抬升 ≥ 2 个数量级 → suspect_apoe_collinearity
- 偏相关后 r 自由度为 n-2-k (k=1); 为与手册保持一致, Fisher-z SE 仍用 1/(n-3) 近似, 报告中注明

【v3.0 自验硬要求】禁止用本函数自比, 必须用 np.corrcoef 独立交叉验证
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
APOE_PROXY = os.path.join(BASE, r"step05_APOE代理变量\apoe_expression_proxy.csv")
UNCTRL = os.path.join(BASE, r"step06_全量PPI边Fisherz扫描\hbtrc_pfc_all_edges_unctrl.csv")
OUT_DIR = os.path.join(BASE, r"step07_APOE代理偏相关控制扫描")
OUT_RESULT = os.path.join(OUT_DIR, "hbtrc_pfc_all_edges_ctrl.csv")
OUT_REPORT = os.path.join(OUT_DIR, "step07_runtime_report.txt")
OUT_SELFTEST = os.path.join(OUT_DIR, "step07_selftest_report.txt")

os.makedirs(OUT_DIR, exist_ok=True)
BATCH = 5000
SHRINK_FACTOR = 100  # p_ctrl 抬升 ≥ 100 倍（即 log10 抬升 ≥ 2）


def fisher_z_test(r_ad, n_ad, r_no, n_no):
    """Fisher z 检验 (与 Step 6 一致)"""
    r_ad_c = np.clip(r_ad, -0.999999, 0.999999)
    r_no_c = np.clip(r_no, -0.999999, 0.999999)
    z_ad = np.arctanh(r_ad_c)
    z_no = np.arctanh(r_no_c)
    se = np.sqrt(1.0 / (n_ad - 3) + 1.0 / (n_no - 3))
    Z = (z_ad - z_no) / se
    p = 2 * (1 - stats.norm.cdf(np.abs(Z)))
    return Z, p


def partial_corr_pairs(X, cov):
    """
    偏相关: 控制 cov 后, 对 (2*bi) 基因的 X 计算两两配对相关
    残差化: x_res = (x - mean(x)) - beta*(cov - mean(cov))
    """
    n = X.shape[1]
    Xc = X - X.mean(axis=1, keepdims=True)
    cov_c = cov - cov.mean()
    cov_ss = cov_c @ cov_c
    if cov_ss < 1e-12:
        return np.zeros(X.shape[0] // 2)
    # beta = (Xc @ cov_c) / cov_ss  → shape (2*bi,)
    betas = (Xc @ cov_c) / cov_ss
    # 残差
    X_res = Xc - np.outer(betas, cov_c)
    # 标准化 (ddof=0)
    Xs = X_res / (X_res.std(axis=1, keepdims=True) + 1e-12)
    # 相关矩阵 (除以 n, 与 Step 6 修正后保持一致)
    C = (Xs @ Xs.T) / n
    rows = np.arange(0, X.shape[0], 2)
    cols = np.arange(1, X.shape[0], 2)
    return C[rows, cols]


# ============ 1) 加载数据 ============
print("=" * 70)
print("Step 7 (v3.0): APOE 代理偏相关控制扫描")
print("=" * 70)
t_start = time.time()

print("\n[1/5] 加载数据...")
expr = pd.read_csv(EXPR_GENE, index_col=0)
labels = pd.read_csv(LABELS)
ad_samples = labels[labels['group'] == 'AD']['sample_id'].tolist()
no_samples = labels[labels['group'] == 'Normal']['sample_id'].tolist()
expr_ad = expr[ad_samples].astype(np.float64)
expr_no = expr[no_samples].astype(np.float64)
gene_to_idx = {g: i for i, g in enumerate(expr.index.tolist())}
edges = pd.read_csv(EDGES)
m = len(edges)
src_idx = edges['source'].map(gene_to_idx).values.astype(int)
tgt_idx = edges['target'].map(gene_to_idx).values.astype(int)
m_valid = len(src_idx)
print(f"  m = {m_valid:,} 条边")

# 加载 APOE 表达代理
apoe = pd.read_csv(APOE_PROXY).set_index('sample_id')['eps4_proxy']
cov_ad = apoe[ad_samples].values.astype(np.float64)
cov_no = apoe[no_samples].values.astype(np.float64)
print(f"  APOE 协变量: AD cov_var={cov_ad.var():.4f}, NO cov_var={cov_no.var():.4f}")

# 加载 Step 6 未控制结果
unctrl = pd.read_csv(UNCTRL)
print(f"  Step 6 结果行数: {len(unctrl)}")

# ============ 2) 自验 (用 np.corrcoef 独立验证) ============
print("\n[2/5] 自验: 对 100 条边用 np.corrcoef 独立验证 partial_corr_pairs...")
N_TEST = 100
s_test, t_test = src_idx[:N_TEST], tgt_idx[:N_TEST]
ad_idx_t = np.empty(2*N_TEST, dtype=int)
ad_idx_t[0::2] = s_test; ad_idx_t[1::2] = t_test
ad_block_t = expr_ad.values[ad_idx_t]
no_block_t = expr_no.values[ad_idx_t]

# 向量化方法
r_ad_vec = partial_corr_pairs(ad_block_t, cov_ad)
r_no_vec = partial_corr_pairs(no_block_t, cov_no)

# 独立验证: 用 np.corrcoef 残差化后计算
def partial_corr_ref(x, y, cov):
    mask = ~(np.isnan(x) | np.isnan(y) | np.isnan(cov))
    x_, y_, c_ = x[mask], y[mask], cov[mask]
    # 残差化
    xc = x_ - x_.mean()
    yc = y_ - y_.mean()
    cc = c_ - c_.mean()
    b_x = (xc * cc).sum() / (cc * cc).sum()
    b_y = (yc * cc).sum() / (cc * cc).sum()
    x_res = xc - b_x * cc
    y_res = yc - b_y * cc
    return np.corrcoef(x_res, y_res)[0, 1]

r_ad_ref, r_no_ref = [], []
for i in range(N_TEST):
    r_ad_ref.append(partial_corr_ref(ad_block_t[2*i], ad_block_t[2*i+1], cov_ad))
    r_no_ref.append(partial_corr_ref(no_block_t[2*i], no_block_t[2*i+1], cov_no))
r_ad_ref = np.array(r_ad_ref)
r_no_ref = np.array(r_no_ref)

diff_ad = np.abs(r_ad_vec - r_ad_ref)
diff_no = np.abs(r_no_vec - r_no_ref)
print(f"  r_AD max diff: {np.nanmax(diff_ad):.2e}, mean: {np.nanmean(diff_ad):.2e}")
print(f"  r_NO max diff: {np.nanmax(diff_no):.2e}, mean: {np.nanmean(diff_no):.2e}")

with open(OUT_SELFTEST, 'w', encoding='utf-8') as f:
    f.write(f"Step 7 自验报告\n")
    f.write(f"=" * 60 + "\n")
    f.write(f"测试样本: {N_TEST} 条边\n")
    f.write(f"独立验证: 用 np.corrcoef + 显式残差化\n")
    f.write(f"r_ctrl_AD max diff: {np.nanmax(diff_ad):.2e}\n")
    f.write(f"r_ctrl_NO max diff: {np.nanmax(diff_no):.2e}\n")
    f.write(f"结论: {'✅ 通过' if max(diff_ad.max(), diff_no.max()) < 1e-10 else '⚠️ 有偏差'}\n")
print(f"  自验报告: {OUT_SELFTEST}")

if max(diff_ad.max(), diff_no.max()) > 1e-10:
    print("  ⚠️ 自验偏差 > 1e-10, 请检查 partial_corr_pairs 实现!")

# ============ 3) 分批全量计算 ============
print("\n[3/5] 分批全量偏相关计算...")
n_ad = expr_ad.shape[1]
n_no = expr_no.shape[1]

r_ctrl_ad = np.zeros(m_valid, dtype=np.float64)
r_ctrl_no = np.zeros(m_valid, dtype=np.float64)
Z_ctrl = np.zeros(m_valid, dtype=np.float64)
p_ctrl = np.zeros(m_valid, dtype=np.float64)

n_batches = (m_valid + BATCH - 1) // BATCH
t0 = time.time()
last_print = t0

for b in range(n_batches):
    s = b * BATCH
    e = min(s + BATCH, m_valid)
    bi = e - s

    src_batch = src_idx[s:e]
    tgt_batch = tgt_idx[s:e]
    ad_idx = np.empty(bi * 2, dtype=int)
    ad_idx[0::2] = src_batch
    ad_idx[1::2] = tgt_batch

    ad_block = expr_ad.values[ad_idx]
    no_block = expr_no.values[ad_idx]

    r_ad = partial_corr_pairs(ad_block, cov_ad)
    r_no = partial_corr_pairs(no_block, cov_no)

    Z, p = fisher_z_test(r_ad, n_ad, r_no, n_no)

    # NaN 处理
    r_ad = np.where(np.isnan(r_ad), 0, r_ad)
    r_no = np.where(np.isnan(r_no), 0, r_no)
    Z = np.where(np.isnan(Z), 0, Z)
    p = np.where(np.isnan(p), 1, p)

    r_ctrl_ad[s:e] = r_ad
    r_ctrl_no[s:e] = r_no
    Z_ctrl[s:e] = Z
    p_ctrl[s:e] = p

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

# ============ 4) 合并输出 (强制双列对照) ============
print("\n[4/5] 合并输出 (双列对照 + shrink_flag)...")

# 边顺序对齐 Step 6（按 p_unctrl 升序）
# Step 6 排序: 但源数据 edges 顺序与 Step 6 排序后顺序不同
# 简化: 按原始 edges 顺序存, 用 source+target 与 Step 6 merge
result_ctrl = pd.DataFrame({
    'source': edges['source'].values,
    'target': edges['target'].values,
    'weight': edges['weight'].values,
    'r_ctrl_AD': r_ctrl_ad,
    'r_ctrl_NO': r_ctrl_no,
    'Z_ctrl': Z_ctrl,
    'p_ctrl': p_ctrl,
})
# 与 Step 6 (按 p_unctrl 升序) 对齐
result = unctrl.merge(result_ctrl, on=['source', 'target', 'weight'], how='left')

# delta_logp = -log10(p_ctrl) - (-log10(p_unctrl)) = log10(p_unctrl) - log10(p_ctrl)
# 增大表示控制后 p 抬升 (信号被削弱)
p_un = result['p_unctrl'].clip(lower=1e-300)
p_ct = result['p_ctrl'].clip(lower=1e-300)
delta_logp = np.log10(p_un) - np.log10(p_ct)  # > 0 → p 抬升 (削弱)
result['delta_logp'] = delta_logp

# shrink_flag: p_unctrl<0.05 且 p_ctrl 相对 p_unctrl 抬升 >= 2 个数量级(控制后被 APOE 解释掉)
#   delta_logp = log10(p_un) - log10(p_ct); p_ct 抬升(变大, 控制后更不显著) => delta_logp <= -2
#   [v3.0 校验修正]: 原代码误用 delta_logp >= 2, 实际标中的是 p_ctrl 更小/控制后更显著的边,
#   方向恰好颠倒; 正确的 APOE-解释边应为 delta_logp <= -2
#   额外排除 p_unctrl==0 的下溢边(其 delta_logp 被 1e-300 flooring 放大为假衰减)
result['shrink_flag'] = (result['p_unctrl'] > 0) & (result['p_unctrl'] < 0.05) & (result['delta_logp'] <= -np.log10(SHRINK_FACTOR))

result = result.sort_values('p_ctrl').reset_index(drop=True)
result.to_csv(OUT_RESULT, index=False, encoding='utf-8-sig')
print(f"  写出: {OUT_RESULT}")
print(f"  行数: {len(result):,}")

# ============ 5) 统计与报告 ============
print("\n[5/5] 统计...")
n_un_sig_05 = (result['p_unctrl'] < 0.05).sum()
n_ct_sig_05 = (result['p_ctrl'] < 0.05).sum()
n_shrink = result['shrink_flag'].sum()

print(f"\n【双列对照】p < 0.05 通过数:")
print(f"  控制前 (p_unctrl): {n_un_sig_05:,}")
print(f"  控制后 (p_ctrl):   {n_ct_sig_05:,}")
print(f"  减少: {n_un_sig_05 - n_ct_sig_05:,} 条 ({(n_un_sig_05 - n_ct_sig_05)/n_un_sig_05*100:.1f}%)")
print(f"  shrink_flag (p_un<0.05 & delta_logp<=-2, 即控制后被APOE解释): {n_shrink:,}")

# Bonferroni 对照
bonf = 0.05 / len(result)
n_un_bonf = (result['p_unctrl'] < bonf).sum()
n_ct_bonf = (result['p_ctrl'] < bonf).sum()
print(f"\n【双列对照】Bonferroni ({bonf:.2e}) 通过数:")
print(f"  控制前: {n_un_bonf:,}")
print(f"  控制后: {n_ct_bonf:,}")

# shrink_flag 的边具体长啥样
if n_shrink > 0:
    print(f"\nshrink_flag 边数: {n_shrink} (示例前 5):")
    print(result[result['shrink_flag']].head(5)[['source', 'target', 'r_AD', 'r_NO',
                                                  'p_unctrl', 'r_ctrl_AD', 'r_ctrl_NO',
                                                  'p_ctrl', 'delta_logp']].to_string(index=False))

# 方向变化
z_sign_change = ((np.sign(result['Z']) != np.sign(result['Z_ctrl'])) & (result['Z'] != 0) & (result['Z_ctrl'] != 0)).sum()
print(f"\nZ 符号翻转条数: {z_sign_change:,} ({z_sign_change/len(result)*100:.2f}%)")

with open(OUT_REPORT, 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("Step 7 (v3.0) 运行报告\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"输入: {m_valid:,} 条 PPI 边 (Step 3)\n")
    f.write(f"分批大小: {BATCH}\n")
    f.write(f"APOE 协变量: 来自 step05 (APOE 表达代理)\n")
    f.write(f"自验: partial_corr_pairs vs np.corrcoef 残差化, 见 step07_selftest_report.txt\n")
    f.write(f"偏相关公式: x_res = x_c - beta*(cov_c), beta = (x_c @ cov_c) / (cov_c @ cov_c)\n")
    f.write(f"标准化: ddof=0, 归一化分母 = n (与 Step 6 修正后一致)\n")
    f.write(f"Fisher-z SE 近似: 仍用 1/(n-3) (与手册保持一致; 偏相关理论 SE 应为 1/(n-1-k) 但此处 k=1 影响小)\n\n")

    f.write(f"总计算时间: {t_compute:.1f}s\n")
    f.write(f"总耗时: {time.time() - t_start:.1f}s\n\n")

    f.write(f"【双列对照】p < 0.05 通过数:\n")
    f.write(f"  控制前 (p_unctrl): {n_un_sig_05:,}\n")
    f.write(f"  控制后 (p_ctrl):   {n_ct_sig_05:,}\n")
    f.write(f"  减少: {n_un_sig_05 - n_ct_sig_05:,} ({(n_un_sig_05 - n_ct_sig_05)/n_un_sig_05*100:.1f}%)\n")
    f.write(f"  shrink_flag 边数: {n_shrink:,}\n")
    f.write(f"  Z 符号翻转条数: {z_sign_change:,} ({z_sign_change/len(result)*100:.2f}%)\n\n")

    f.write(f"【双列对照】Bonferroni ({bonf:.2e}) 通过数:\n")
    f.write(f"  控制前: {n_un_bonf:,}\n")
    f.write(f"  控制后: {n_ct_bonf:,}\n\n")

    f.write(f"输出: hbtrc_pfc_all_edges_ctrl.csv ({len(result):,} 行)\n")
    f.write(f"列: source, target, weight, r_AD, r_NO, Z_unctrl, p_unctrl,\n")
    f.write(f"     r_ctrl_AD, r_ctrl_NO, Z_ctrl, p_ctrl, delta_logp, shrink_flag\n")
print(f"\n写出: {OUT_REPORT}")

print("\n" + "=" * 70)
print("Step 7 完成")
print("=" * 70)
print(f"关键统计:")
print(f"  - m = {m_valid:,}")
print(f"  - p_unctrl<0.05: {n_un_sig_05:,} → p_ctrl<0.05: {n_ct_sig_05:,}")
print(f"  - shrink_flag: {n_shrink:,} ({n_shrink/n_un_sig_05*100 if n_un_sig_05>0 else 0:.1f}% of unctrl significant)")
print(f"  - Z 符号翻转: {z_sign_change:,}")
print(f"  - 耗时: {t_compute:.1f}s")
