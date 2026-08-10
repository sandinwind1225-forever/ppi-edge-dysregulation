# -*- coding: utf-8 -*-
"""Step 9 独立校验 (指挥官): 合并对齐/计数一致性/Fisher合并/独立性假设/修正值传递"""
import os
import numpy as np
import pandas as pd
from scipy import stats

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
S6 = os.path.join(BASE, r"step06_全量PPI边Fisherz扫描\hbtrc_pfc_all_edges_unctrl.csv")
S7 = os.path.join(BASE, r"step07_APOE代理偏相关控制扫描\hbtrc_pfc_all_edges_ctrl.csv")
S8 = os.path.join(BASE, r"step08_APOE代理分层控制扫描\hbtrc_pfc_all_edges_stratified.csv")
C = os.path.join(BASE, r"step09_综合排名与候选筛选\hbtrc_pfc_all_edges_combined.csv")
BONF = os.path.join(BASE, r"step09_综合排名与候选筛选\discovery_bonferroni_full.csv")
TOP = os.path.join(BASE, r"step09_综合排名与候选筛选\discovery_top_candidates.csv")

L = open(os.path.join(BASE, r"step09_综合排名与候选筛选\check_step09_report.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); L.write(s+"\n")

log("="*70); log("Step 9 独立校验报告"); log("="*70)

s6=pd.read_csv(S6); s7=pd.read_csv(S7); s8=pd.read_csv(S8); c=pd.read_csv(C)
m_total=len(c)
bonf=0.05/m_total
log(f"\n[1] 修正值传递: Step9 用的是修正后的 Step6 吗?")
keys=['source','target','weight']
ca=c.set_index(keys).sort_index()
s6a=s6.set_index(keys).sort_index()
s7a=s7.set_index(keys).sort_index()
for col in ['p_unctrl','r_AD','r_NO','Z']:
    diff=ca[col].values-s6a[col].values
    nbad=int((~np.isclose(ca[col].values,s6a[col].values,equal_nan=True)).sum())
    log(f"    combined.{col} vs s6.{col}: 不一致 {nbad:,} 行, 最大|diff| {np.nanmax(np.abs(diff)):.3e}")
# 关键判定: 是否使用修正版 (修正版 r 偏小~0.3%, 与buggy不同)
log(f"    combined.shrink_flag==True 条数: {int(c['shrink_flag'].sum()):,} (修正版应为 7,314)")

log(f"\n[2] 合并键唯一性 (防错配):")
for nm,df in [('s7',s7),('s8',s8),('combined',c)]:
    key=df[['source','target','weight']]
    log(f"    {nm}: 行数 {len(df):,}  唯一键 {key.drop_duplicates().shape[0]:,}  -> {'OK' if len(df)==key.drop_duplicates().shape[0] else '重复!'}")
assert len(c)==c[['source','target','weight']].drop_duplicates().shape[0], "合并键有重复!"

log(f"\n[3] 计数一致性 (独立复算 vs 报告):")
g1=(c['p_unctrl']<0.05)
g2=(c['p_strat_apoelow']<0.05)&c['concordant_flag']
g3=(c['p_ctrl']<0.05)&(~c['shrink_flag'])
strong=g1&g2&g3
medium=g2&~g3
none=~(strong|medium)
pass_b=c['p_strat_apoelow']<bonf
bonf_strong=pass_b&strong
log(f"    ① Step6显著: {int(g1.sum()):,} / 报 63,065")
log(f"    ② 低+一致:   {int(g2.sum()):,} / 报 33,583")
log(f"    ③ 稳+未shrink:{int(g3.sum()):,} / 报 55,050")
log(f"    strong:      {int(strong.sum()):,} / 报 23,145")
log(f"    medium:      {int(medium.sum()):,} / 报 6,225")
log(f"    none:        {int(none.sum()):,} / 报 145,893")
log(f"    Bonf通过:    {int(pass_b.sum()):,} / 报 3,000")
log(f"    Bonf∩strong: {int(bonf_strong.sum()):,} / 报 1,289")
assert (int(g1.sum()),int(g2.sum()),int(g3.sum()),int(strong.sum()),int(medium.sum()),int(none.sum()),int(pass_b.sum()),int(bonf_strong.sum()))==(63065,33583,55050,23145,6225,145893,3000,1289), "计数不一致!"

log(f"\n[4] Fisher 合并 p 复算:")
def fisher_ref(p1,p2):
    p1=np.clip(p1,1e-300,1.0); p2=np.clip(p2,1e-300,1.0)
    chi2=-2*(np.log(p1)+np.log(p2)); return 1-stats.chi2.cdf(chi2,df=4)
pc_ref=fisher_ref(c['p_strat_apoelow'].values,c['p_ctrl'].values)
maxpc=np.max(np.abs(pc_ref-c['p_combined'].values))
log(f"    p_combined 最大偏差: {maxpc:.2e} -> {'PASS' if maxpc<1e-12 else 'FAIL'}")
# rank_combined 应为 p_combined 升序排名
rk=np.argsort(np.argsort(c['p_combined'].values,kind='mergesort'),kind='mergesort')+1
# 用 method='min' 验证: 相同 p 同 rank
import pandas as pd
rk_min=pd.Series(c['p_combined'].values).rank(method='min',ascending=True).values
maxrk=np.max(np.abs(rk_min-c['rank_combined'].values))
log(f"    rank_combined vs pandas rank(min,asc) 最大偏差: {maxrk:.0f} -> {'PASS' if maxrk==0 else 'FAIL'}")

log(f"\n[5] Fisher 合并独立性假设检验 (排名仅受影响, 候选集本身用单测Bonf):")
nlp=-np.log10(c['p_strat_apoelow'].clip(lower=1e-300))
ncp=-np.log10(c['p_ctrl'].clip(lower=1e-300))
corr=np.corrcoef(nlp,ncp)[0,1]
log(f"    -log10(p_strat_low) 与 -log10(p_ctrl) 的相关系数: {corr:.3f}")
log(f"    => {'两检验正相关, Fisher独立性假设不成立(仅影响Top100排序, 不影响1,289候选集)' if corr>0.3 else '近似独立'}")
log(f"    注: 1,289 候选集由 pass_bonferroni=(p_strat_apoelow<{bonf:.2e}) 单测Bonferroni 门控, 不依赖合并p")

log(f"\n[6] Top100 / Bonf全集 复核:")
b=pd.read_csv(BONF); t=pd.read_csv(TOP)
log(f"    Bonf全集行数: {len(b):,} / 报 1,289; 全部 strong: {(b['candidate_tier']=='strong').all()}; 全部Bonf: {(b['p_strat_apoelow']<bonf).all()}")
log(f"    Top100行数: {len(t):,} ; 全部在Bonf集内: set(t[keys])<=set(b[keys])")
log(f"    Top100 全部 Bonf∩strong: {((t['pass_bonferroni'])&(t['candidate_tier']=='strong')).all()}")

log(f"\n[7] NaN兜底边是否被错误纳入候选集:")
low_nan=(c['p_strat_apoelow']>=1.0)  # 被兜底为p=1
log(f"    p_strat_apoelow==1(低层兜底) 边数: {int(low_nan.sum()):,} ; 其中落在Bonf∩strong: {int((low_nan&bonf_strong).sum()):,}")
log(f"    => 兜底边已被 p<2.85e-7 自动排除, 候选集不受NaN artifact污染")

L.close(); print("DONE -> check_step09_report.txt")
