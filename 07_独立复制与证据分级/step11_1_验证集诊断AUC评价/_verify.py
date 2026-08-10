import os, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr

BASE = r"G:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
S10 = os.path.join(BASE, "step10_验证集数据准备")
S11 = os.path.join(BASE, "step11_1_验证集诊断AUC评价")

def oriented_auc(score, y):
    score = np.asarray(score, float); y = np.asarray(y, int)
    m = ~np.isnan(score)
    if m.sum() < 2: return np.nan
    score, y = score[m], y[m]
    np_, nn = int(y.sum()), int(len(y)-y.sum())
    if np_==0 or nn==0: return np.nan
    r = rankdata(score)
    a = (r[y==1].sum() - np_*(np_+1)/2.0)/(np_*nn)
    return max(a, 1-a)

pe = pd.read_csv(os.path.join(S11, "step11_1_auc_per_edge.csv"))

# (1) 复算 Spearman vs 报告
print("=== Spearman(disc,val) 复算 vs 报告 ===")
for ds in pe['dataset'].unique():
    sub = pe[pe['dataset']==ds].dropna(subset=['auc_discovery','auc_individual'])
    rho,p = spearmanr(sub['auc_discovery'], sub['auc_individual'])
    print(f"  {ds:20s} rho={rho:+.3f} p={p:.2e} n={len(sub)}")

# (2) GSE5281_all: 标签置换得到 AUC>0.6 的随机基线
ds = "GSE5281_all"; pref = "validation_gse5281_all"
expr = pd.read_csv(os.path.join(S10, pref+"_expr_gene.csv"), index_col=0)
lbl = pd.read_csv(os.path.join(S10, pref+"_labels.csv"))
apoe = pd.read_csv(os.path.join(S10, pref+"_apoe_proxy.csv"))
common = sorted(set(expr.index)&set(lbl['sample_id']))
expr = expr.loc[common]; lbl = lbl.set_index('sample_id').loc[common]
y = (lbl['group']=='AD').astype(int).values
genes = expr.columns.tolist(); g2i = {g:i for i,g in enumerate(genes)}
Xz = (expr.values - np.nanmean(expr.values,0,keepdims=True))/(np.nanstd(expr.values,0,keepdims=True)+1e-12)
sub = pe[pe['dataset']==ds].reset_index(drop=True)
valid = [(g2i[a],g2i[b]) for _,r in sub.iterrows() for a,b in [(r['source'],r['target'])] if a in g2i and b in g2i]
F = np.array([Xz[:,a]*Xz[:,b] for a,b in valid])  # (nvalid, n_samples)
obs_gt06 = (np.array([oriented_auc(F[j],y) for j in range(F.shape[0])])>0.6).mean()
# 置换
rng = np.random.default_rng(0); nulls=[]
for _ in range(300):
    yp = rng.permutation(y)
    nulls.append((np.array([oriented_auc(F[j],yp) for j in range(F.shape[0])])>0.6).mean())
null = np.mean(nulls)
print("\n=== GSE5281_all 个体 AUC>0.6 占比 vs 置换基线 ===")
print(f"  观测: {obs_gt06*100:.1f}%   置换随机基线: {null*100:.1f}%")
print(f"  => 观测{('显著' if obs_gt06>null*1.5 else '≈随机/未超基线')}")

# (3) 复算各集 mean AUC
print("\n=== 各集 均值(val/disc) 与 AUC>0.6 占比 ===")
for ds in pe['dataset'].unique():
    sub = pe[pe['dataset']==ds]
    print(f"  {ds:20s} mean_val={sub['auc_individual'].mean():.3f} mean_disc={sub['auc_discovery'].mean():.3f} >0.6={ (sub['auc_individual']>0.6).sum() }/{sub['auc_individual'].notna().sum()}")
