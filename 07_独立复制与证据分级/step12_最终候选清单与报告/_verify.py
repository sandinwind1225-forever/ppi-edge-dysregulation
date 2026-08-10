import os, numpy as np, pandas as pd
BASE = r"G:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
INTER = os.path.join(BASE, "指挥者和执行者交互区")
STEP09 = os.path.join(BASE, "step09_综合排名与候选筛选")

def holm_adjust(pvals):
    p = np.asarray(pvals, float); n = len(p)
    order = np.argsort(p); sp = p[order]; adj = np.empty(n); prev = 0.0
    for i in range(n):
        ai = min(max(sp[i]*(n-i), prev), 1.0); adj[order[i]] = ai; prev = ai
    return adj

disc = pd.read_csv(os.path.join(STEP09, "discovery_top_candidates.csv"))
val = pd.read_csv(os.path.join(INTER, "validation_candidate_results.csv"))
ALPHA = 0.05

g = val[val['dataset']=='GSE5281_all'].dropna(subset=['p_unctrl']).copy()
g['holm'] = holm_adjust(g['p_unctrl'].values)
disc = disc.merge(g[['source','target','p_unctrl','holm','direction_consistent']].rename(
    columns={'p_unctrl':'g_p','holm':'g_holm','direction_consistent':'g_dir'}),
    on=['source','target'], how='left')
for ds,pre in [('HBTRC_Cerebellum','cb'),('HBTRC_VisualCortex','vc'),
              ('GSE48350_all','g50'),('GSE5281_EC','ec'),('GSE48350_EC','ec2')]:
    s = val[val['dataset']==ds]
    disc = disc.merge(s[['source','target','p_unctrl','direction_consistent']].rename(
        columns={'p_unctrl':f'{pre}_p','direction_consistent':f'{pre}_dir'}),
        on=['source','target'], how='left')

def tier(r):
    if not pd.isna(r['g_holm']):
        if r['g_holm']<ALPHA and r['g_dir']: return 'S'
        if r['g_p']<ALPHA and r['g_dir']: return 'N'
    if ((r['cb_p']<ALPHA and r['cb_dir']) or (r['vc_p']<ALPHA and r['vc_dir'])): return 'R'
    if ((r['g50_p']<ALPHA and r['g50_dir']) or (r['ec_p']<ALPHA and r['ec_dir']) or (r['ec2_p']<ALPHA and r['ec2_dir'])): return 'E'
    return 'D'

disc['tier'] = disc.apply(tier, axis=1)
c = disc['tier'].value_counts().to_dict()
print("重算 tier 分布:", {k:c.get(k,0) for k in ['S','N','R','E','D']}, " 总计", len(disc))
print("报告声称:      S=19 N=18 R=50 E=3 D=10")
print("GSE5281_all 有效边:", int(disc['g_holm'].notna().sum()), " Holm<0.05:", int((disc['g_holm']<ALPHA).sum()),
      " Holm<0.05&方向一致(Tier S):", int(((disc['g_holm']<ALPHA)&(disc['g_dir'])).sum()))

# APOE 独立性检查
apoe = {'APOE'}
all_edges = set(zip(disc['source'], disc['target']))
inv = [ (a,b) for a,b in all_edges if a in apoe or b in apoe ]
print("涉及 APOE 的候选边总数:", len(inv))
tierS = disc[disc['tier']=='S']
s_inv = [ (a,b) for _,r in tierS.iterrows() if r['source'] in apoe or r['target'] in apoe ]
print("Tier S 中涉及 APOE 的边:", len(s_inv))
print("Tier S 边样例(前5):", list(zip(tierS['source'], tierS['target']))[:5])
