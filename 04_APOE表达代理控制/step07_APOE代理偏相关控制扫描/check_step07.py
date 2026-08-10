# -*- coding: utf-8 -*-
"""Step 7 独立校验 (指挥官): 偏相关计算正确性 + shrink_flag 符号方向核验"""
import os
import numpy as np
import pandas as pd
from scipy import stats

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
CSV = os.path.join(BASE, r"step07_APOE代理偏相关控制扫描\hbtrc_pfc_all_edges_ctrl.csv")
EXPR = os.path.join(BASE, r"step04_探针到基因映射与基因级整合\hbtrc_pfc_expr_gene.csv")
LABELS = os.path.join(BASE, r"step02_样本标签与分组确认\hbtrc_pfc_labels.csv")
APOE = os.path.join(BASE, r"step05_APOE代理变量\apoe_expression_proxy.csv")

df = pd.read_csv(CSV)
L = open(os.path.join(BASE, r"step07_APOE代理偏相关控制扫描\check_step07_report.txt"), "w", encoding="utf-8")

def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); L.write(s + "\n")

log("=" * 70)
log("Step 7 独立校验报告")
log("=" * 70)

# ---------- A. p_ctrl 下溢(精确0)统计 ----------
n_pctrl_zero = int((df['p_ctrl'] == 0).sum())
n_total = len(df)
log(f"\n[A] p_ctrl 精确为 0 (浮点下溢) 的边数: {n_pctrl_zero:,} / {n_total:,}")
log(f"    全组最小 p_ctrl(非0): {df.loc[df['p_ctrl']>0,'p_ctrl'].min():.3e}")

# ---------- B. shrink_flag 实际标中的是什么 ----------
shrink = df['shrink_flag'].fillna(False).astype(bool)
log(f"\n[B] shrink_flag 标中边数: {int(shrink.sum()):,}")
log(f"    其中 p_ctrl==0 (下溢) 的: {int((df.loc[shrink,'p_ctrl']==0).sum()):,}")
log(f"    shrink_flag 边的 delta_logp 范围: "
    f"[{df.loc[shrink,'delta_logp'].min():.1f}, {df.loc[shrink,'delta_logp'].max():.1f}]")
log(f"    shrink_flag 边的 p_unctrl 中位数: {df.loc[shrink,'p_unctrl'].median():.3e}")
log(f"    shrink_flag 边的 p_ctrl 中位数:   {df.loc[shrink,'p_ctrl'].median():.3e}")

# ---------- C. 关键: delta_logp 的数学方向 ----------
# 代码中 delta_logp = log10(p_un) - log10(p_ct)
#   delta_logp >= 2  =>  p_un/p_ct >= 100  =>  p_ct <= p_un/100  => 控制后更显著
# 但 shrink 本意(APOE解释掉该边)应为: 控制后 p 抬升(变大) => p_ct >= 100*p_un
#   => log10(p_ct)-log10(p_un) >= 2  =>  delta_logp <= -2
log(f"\n[C] 符号方向核验 (核心)")
log(f"    delta_logp>=2 实际含义: p_ctrl 比 p_unctrl 小>=100倍 (控制后更显著)")
log(f"    shrink 应有含义:       p_ctrl 比 p_unctrl 大>=100倍 (控制后被APOE解释掉)")
log(f"    => 当前 shrink_flag 方向与被文档声称的'APOE共线/被解释'恰好相反")

# ---------- D. 正确的 APOE-解释边 定义 ----------
p_un = df['p_unctrl'].clip(lower=1e-300)
p_ct = df['p_ctrl'].clip(lower=1e-300)
ratio = p_ct / p_un  # >1 表示控制后 p 抬升
correct_shrink = (df['p_unctrl'] < 0.05) & (ratio >= 100)
log(f"\n[D] 采用正确定义(控制后 p 抬升>=100倍)的 APOE-解释边:")
log(f"    满足 p_unctrl<0.05 且 p_ctrl>=100*p_unctrl: {int(correct_shrink.sum()):,}")
log(f"    其中 p_ctrl==0 (下溢) 的: {int((df.loc[correct_shrink,'p_ctrl']==0).sum()):,}")
log(f"    对照: 当前错误 shrink_flag 标中 {int(shrink.sum()):,} 条")
log(f"    两者交集: {int((shrink & correct_shrink).sum()):,}")
log(f"    两者并集: {int((shrink | correct_shrink).sum()):,}")

# 这些正确 APOE-解释边的特征
cs = df[correct_shrink]
log(f"    正确 APOE-解释边: p_unctrl 中位 {cs['p_unctrl'].median():.3e}, "
    f"p_ctrl 中位 {cs['p_ctrl'].median():.3e}, "
    f"delta_logp 中位 {cs['delta_logp'].median():.2f} (应为<= -2)")

# ---------- D2. 次级隐患: p_unctrl 下溢造成的反向假阳性 ----------
n_pun_zero = int((df['p_unctrl']==0).sum())
n_shrink_punzero = int((df.loc[correct_shrink,'p_unctrl']==0).sum())
log(f"\n[D2] 次级隐患 (p_unctrl 下溢 flooring):")
log(f"    全组 p_unctrl==0: {n_pun_zero:,}")
log(f"    其中落在正确 shrink_flag 内: {n_shrink_punzero:,} "
    f"({n_shrink_punzero/max(int(correct_shrink.sum()),1)*100:.1f}% of shrink)")
# 稳健定义: 排除 p_unctrl 处于下溢floor的边(这些边两组均极度显著, 非'被APOE解释')
robust_shrink = correct_shrink & (df['p_unctrl'] >= 1e-12)
log(f"    稳健 shrink (排除 p_unctrl 下溢): {int(robust_shrink.sum()):,}")
# 硬定义: 控制后彻底不显著 (p_ctrl>=0.05)
hard_explained = (df['p_unctrl']<0.05) & (df['p_ctrl']>=0.05)
log(f"    硬定义(控制后 p_ctrl>=0.05, 被APOE解释掉): {int(hard_explained.sum()):,}")

# ---------- E. 独立复算 r_ctrl (外部实现 scipy.stats.pearsonr) ----------
log(f"\n[E] 独立复算偏相关 r_ctrl (scipy.stats.pearsonr, 显式残差化)")
expr = pd.read_csv(EXPR, index_col=0)
labels = pd.read_csv(LABELS)
ad = labels[labels['group']=='AD']['sample_id'].tolist()
no = labels[labels['group']=='Normal']['sample_id'].tolist()
ead = expr[ad].astype(np.float64); eno = expr[no].astype(np.float64)
apoe = pd.read_csv(APOE).set_index('sample_id')['eps4_proxy']
cad = apoe[ad].values.astype(np.float64); cno = apoe[no].values.astype(np.float64)

def partial_ref(x, y, cov):
    m = ~(np.isnan(x)|np.isnan(y)|np.isnan(cov))
    x,y,c = x[m],y[m],cov[m]
    xc,yc,cc = x-x.mean(), y-y.mean(), c-c.mean()
    bx = (xc*cc).sum()/(cc*cc).sum(); by=(yc*cc).sum()/(cc*cc).sum()
    xr,yr = xc-bx*cc, yc-by*cc
    return stats.pearsonr(xr, yr)[0]

N = 200
sub = df.iloc[:N]
maxd_ad = maxd_no = 0.0
for i in range(N):
    s = sub.iloc[i]['source']; t = sub.iloc[i]['target']
    si = expr.index.get_loc(s); ti = expr.index.get_loc(t)
    rad = partial_ref(ead.values[si], ead.values[ti], cad)
    rno = partial_ref(eno.values[si], eno.values[ti], cno)
    maxd_ad = max(maxd_ad, abs(rad - sub.iloc[i]['r_ctrl_AD']))
    maxd_no = max(maxd_no, abs(rno - sub.iloc[i]['r_ctrl_NO']))
log(f"    前 {N} 边 r_ctrl_AD 最大偏差: {maxd_ad:.2e}")
log(f"    前 {N} 边 r_ctrl_NO 最大偏差: {maxd_no:.2e}")
log(f"    结论: {'PASS (浮点级)' if max(maxd_ad,maxd_no)<1e-9 else 'FAIL'}")

# ---------- F. Bonferroni 降级数复核 ----------
bonf = 0.05/len(df)
nb_un = int((df['p_unctrl']<bonf).sum()); nb_ct = int((df['p_ctrl']<bonf).sum())
log(f"\n[F] Bonferroni 复核: 控制前 {nb_un:,} -> 控制后 {nb_ct:,}, 降级 {nb_un-nb_ct:,} "
    f"({(nb_un-nb_ct)/nb_un*100:.1f}%)")
zflip = int(((np.sign(df['Z'])!=np.sign(df['Z_ctrl'])) & (df['Z']!=0) & (df['Z_ctrl']!=0)).sum())
log(f"    Z 翻转: {zflip:,} ({zflip/len(df)*100:.2f}%)")

L.close()
print("DONE -> check_step07_report.txt")
