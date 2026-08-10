"""
Step 6 修正版全量重算（仅修正 corr_pairs 的 /(n-1) -> /n 分母 bug）
- 与 buggy 输出 hbtrc_pfc_all_edges_unctrl.csv 对比，量化影响
"""
import os, time, numpy as np, pandas as pd
from scipy import stats
BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
EXPR_GENE = os.path.join(BASE, r"step04_探针到基因映射与基因级整合\hbtrc_pfc_expr_gene.csv")
LABELS    = os.path.join(BASE, r"step02_样本标签与分组确认\hbtrc_pfc_labels.csv")
EDGES     = os.path.join(BASE, r"step03_PPI边宇宙构建\discovery_edge_list.csv")
BUGGY     = os.path.join(BASE, r"step06_全量PPI边Fisherz扫描\hbtrc_pfc_all_edges_unctrl.csv")

expr = pd.read_csv(EXPR_GENE, index_col=0)
labels = pd.read_csv(LABELS)
ad = labels[labels['group']=='AD']['sample_id'].tolist()
no = labels[labels['group']=='Normal']['sample_id'].tolist()
expr_ad = expr[ad].astype(np.float64).values
expr_no = expr[no].astype(np.float64).values
gpos = {g:i for i,g in enumerate(expr.index.tolist())}
edges = pd.read_csv(EDGES)
src = edges['source'].map(gpos).values.astype(int)
tgt = edges['target'].map(gpos).values.astype(int)
n_ad, n_no = expr_ad.shape[1], expr_no.shape[1]
m = len(edges)
BATCH = 2500

def corr_pairs_fixed(X):
    Xc = X - X.mean(axis=1, keepdims=True)
    Xs = Xc / (Xc.std(axis=1, keepdims=True) + 1e-12)
    C = (Xs @ Xs.T) / X.shape[1]   # FIX: 除以 n 才是 Pearson r
    rows = np.arange(0, X.shape[0], 2); cols = np.arange(1, X.shape[0], 2)
    return C[rows, cols]

def fisher_z_test(r_ad, r_no):
    r_ad_c = np.clip(r_ad, -0.999999, 0.999999)
    r_no_c = np.clip(r_no, -0.999999, 0.999999)
    Z = (np.arctanh(r_ad_c) - np.arctanh(r_no_c)) / np.sqrt(1/(n_ad-3)+1/(n_no-3))
    p = 2*(1-stats.norm.cdf(np.abs(Z)))
    return Z, p

r_ad_a=np.zeros(m); r_no_a=np.zeros(m); Z_a=np.zeros(m); p_a=np.zeros(m)
t0=time.time()
for b in range(0, m, BATCH):
    e=min(b+BATCH,m); bi=e-b
    idx=np.empty(bi*2,dtype=int); idx[0::2]=src[b:e]; idx[1::2]=tgt[b:e]
    ad_bl=expr_ad[idx]; no_bl=expr_no[idx]
    r_ad_a[b:e]=corr_pairs_fixed(ad_bl); r_no_a[b:e]=corr_pairs_fixed(no_bl)
    Z,p=fisher_z_test(r_ad_a[b:e], r_no_a[b:e]); Z_a[b:e]=Z; p_a[b:e]=p
    if (b//BATCH)%5==0: print(f"  {e:,}/{m:,}  {time.time()-t0:.0f}s")
print(f"修正版重算完成 {time.time()-t0:.0f}s")

# NaN 边：r=NaN -> 0
nanmask = np.isnan(r_ad_a) | np.isnan(r_no_a)
r_ad_a=np.where(np.isnan(r_ad_a),0,r_ad_a); r_no_a=np.where(np.isnan(r_no_a),0,r_no_a)
Z_a=np.where(np.isnan(Z_a),0,Z_a); p_a=np.where(np.isnan(p_a),1,p_a)

buggy = pd.read_csv(BUGGY)
# buggy 已按 p 排序；用 source/target 对齐
key_b = buggy['source']+ '|' + buggy['target']
key_f = edges['source']+ '|' + edges['target']
order = key_b.map({k:i for i,k in enumerate(key_f)}).values.astype(int)
# 重排 fixed 到 buggy 顺序
r_ad_f=r_ad_a[order]; r_no_f=r_no_a[order]; Z_f=Z_a[order]; p_f=p_a[order]

print("\n========== 修正 vs buggy 影响量化 ==========")
print(f"buggy 中 |r_AD|>1 或 |r_NO|>1 (被clip成0.999999) 的边: "
      f"{((buggy['r_AD'].abs()>1)|(buggy['r_NO'].abs()>1)).sum():,}")
print(f"  -> 这些边相关系数本身已越界，必然失真")
# 偏差幅度
print(f"r_AD 最大 |diff| (buggy-correct): {np.abs(buggy['r_AD'].values-r_ad_f).max():.4e}")
print(f"r_NO 最大 |diff| (buggy-correct): {np.abs(buggy['r_NO'].values-r_no_f).max():.4e}")
# Bonferroni
thr=0.05/m
print(f"\nBonferroni 阈值 = {thr:.3e}")
print(f"  buggy    通过数: {(buggy['p_unctrl']<thr).sum():,}")
print(f"  修正版  通过数: {(p_f<thr).sum():,}")
print(f"  Z 符号翻转的边数: {(np.sign(buggy['Z'].values)!=np.sign(Z_f)).sum():,}")
print(f"  p<0.05 结论变化边数: {((buggy['p_unctrl']<0.05)!=(p_f<0.05)).sum():,}")
# Top100 重叠
top_b=set(buggy.sort_values('p_unctrl').head(100).index)
# 修正版排序
order_p = np.argsort(p_f)
top_f=set(order_p[:100])
print(f"\nTop100 边重叠: {len(top_b & top_f)}/100")
# 排名相关性
rank_b = np.argsort(np.argsort(buggy['p_unctrl'].values))
rank_f = np.argsort(np.argsort(p_f))
from scipy.stats import spearmanr
print(f"Z 排名 Spearman 相关 (buggy vs 修正): {spearmanr(rank_b,rank_f).correlation:.4f}")
print("\n=== 完成 ===")
