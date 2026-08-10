# -*- coding: utf-8 -*-
"""Step 8 独立校验 (指挥官): 分层分组/逐层 Fisher-z/concordant/NaN 兜底/报告一致性"""
import os
import numpy as np
import pandas as pd
from scipy import stats

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
EXPR = os.path.join(BASE, r"step04_探针到基因映射与基因级整合\hbtrc_pfc_expr_gene.csv")
LABELS = os.path.join(BASE, r"step02_样本标签与分组确认\hbtrc_pfc_labels.csv")
EDGES = os.path.join(BASE, r"step03_PPI边宇宙构建\discovery_edge_list.csv")
APOE = os.path.join(BASE, r"step05_APOE代理变量\apoe_expression_proxy.csv")
CSV = os.path.join(BASE, r"step08_APOE代理分层控制扫描\hbtrc_pfc_all_edges_stratified.csv")

L = open(os.path.join(BASE, r"step08_APOE代理分层控制扫描\check_step08_report.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); L.write(s+"\n")

log("="*70); log("Step 8 独立校验报告"); log("="*70)

# ---------- 1) 分组复算 ----------
expr = pd.read_csv(EXPR, index_col=0)
labels = pd.read_csv(LABELS)
apoe = pd.read_csv(APOE).set_index('sample_id')['eps4_proxy']
common = sorted(set(expr.columns) & set(labels['sample_id']) & set(apoe.index))
median_apoe = apoe.loc[common].median()
low_mask = apoe.loc[common] < median_apoe
high_mask = ~low_mask
label_map = labels.set_index('sample_id')['group'].to_dict()
groups = pd.Series({s: label_map[s] for s in common})
ad_low=[s for s in common if groups[s]=='AD' and low_mask[s]]
no_low=[s for s in common if groups[s]=='Normal' and low_mask[s]]
ad_high=[s for s in common if groups[s]=='AD' and high_mask[s]]
no_high=[s for s in common if groups[s]=='Normal' and high_mask[s]]
log(f"\n[1] 分组复算: median={median_apoe:.4f}")
log(f"    AD_low={len(ad_low)} NO_low={len(no_low)} AD_high={len(ad_high)} NO_high={len(no_high)} 和={len(ad_low)+len(no_low)+len(ad_high)+len(no_high)}")
assert (len(ad_low),len(no_low),len(ad_high),len(no_high))==(154,119,229,46), "分组数不符!"

e_al=expr[ad_low].astype(float); e_nl=expr[no_low].astype(float)
e_ah=expr[ad_high].astype(float); e_nh=expr[no_high].astype(float)
sub_mats={'ad_low':e_al,'no_low':e_nl,'ad_high':e_ah,'no_high':e_nh}

# ---------- 2) 报告数字内部一致性 (从CSV复算) ----------
df = pd.read_csv(CSV)
bonf = 0.05/len(df)
c_low = int((df['p_strat_apoelow']<0.05).sum())
c_high = int((df['p_strat_apoehigh']<0.05).sum())
c_conc = int(df['concordant_flag'].sum())
c_lc = int(((df['p_strat_apoelow']<0.05)&df['concordant_flag']).sum())
c_loh = int(((df['p_strat_apoelow']<0.05)|(df['p_strat_apoehigh']<0.05)).sum())
c_blow=int((df['p_strat_apoelow']<bonf).sum()); c_bhigh=int((df['p_strat_apoehigh']<bonf).sum())
c_blc=int(((df['p_strat_apoelow']<bonf)&df['concordant_flag']).sum())
log(f"\n[2] 报告一致性 (从CSV复算 vs 报告):")
log(f"    低层 p<0.05: 复算 {c_low:,} / 报告 51,308")
log(f"    高层 p<0.05: 复算 {c_high:,} / 报告 30,131")
log(f"    方向一致:    复算 {c_conc:,} / 报告 102,798")
log(f"    低显著+一致: 复算 {c_lc:,} / 报告 33,583")
log(f"    低或高显著:  复算 {c_loh:,} / 报告 69,905")
log(f"    Bonf低/高/低+一致: 复算 {c_blow:,}/{c_bhigh:,}/{c_blc:,} / 报告 3,000/175/1,383")
assert (c_low,c_high,c_conc,c_lc,c_loh,c_blow,c_bhigh,c_blc)==(51308,30131,102798,33583,69905,3000,175,1383), "报告数字与CSV不一致!"

# ---------- 3) 逐边独立复算 (Fisher-z + r) ----------
gene_to_idx={g:i for i,g in enumerate(expr.index)}
edges=pd.read_csv(EDGES)
rng=np.random.default_rng(0); rand_idx=rng.integers(0,len(df),150)
idxs=list(range(150))+list(rand_idx)

def fisher_ref(r_ad,r_no,nad,nno):
    rad=min(max(r_ad,-0.999999),0.999999); rno=min(max(r_no,-0.999999),0.999999)
    zad=np.arctanh(rad); zno=np.arctanh(rno)
    se=np.sqrt(1/(nad-3)+1/(nno-3)); Z=(zad-zno)/se; p=2*(1-stats.norm.cdf(abs(Z)))
    return Z,p

max_r=max_Z=max_p=0.0; n_floor=0; n_ok=0; bad_conc=0
for k in idxs:
    row=df.iloc[k]; s=row['source']; t=row['target']
    si=gene_to_idx[s]; ti=gene_to_idx[t]
    for tag,emat_ad,emat_no,nad,nno,pref in [('low',e_al,e_nl,len(ad_low),len(no_low),'elow'),
                                              ('high',e_ah,e_nh,len(ad_high),len(no_high),'ehigh')]:
        xs_ad=emat_ad.values[si]; xt_ad=emat_ad.values[ti]
        xs_no=emat_no.values[si]; xt_no=emat_no.values[ti]
        nan_ad = (np.isnan(xs_ad).any() or np.isnan(xt_ad).any())
        nan_no = (np.isnan(xs_no).any() or np.isnan(xt_no).any())
        if nan_ad or nan_no:
            n_floor+=1
            continue
        r_ad=stats.pearsonr(xs_ad,xt_ad)[0]; r_no=stats.pearsonr(xs_no,xt_no)[0]
        Z,p=fisher_ref(r_ad,r_no,nad,nno)
        max_r=max(max_r,abs(r_ad-row[f'r_AD_apo{pref}']),abs(r_no-row[f'r_NO_apo{pref}']))
        max_Z=max(max_Z,abs(Z-row[f'Z_strat_apo{pref}']))
        max_p=max(max_p,abs(p-row[f'p_strat_apo{pref}']))
        n_ok+=1
    # concordant 抽样复核
    zl=row['Z_strat_apoelow']; zh=row['Z_strat_apoehigh']
    exp=(np.sign(zl)==np.sign(zh)) and (zl!=0) and (zh!=0)
    if exp!=bool(row['concordant_flag']): bad_conc+=1
log(f"\n[3] 逐边独立复算 (scipy.pearsonr + Fisher-z): 有效比对 {n_ok} 层, NaN兜底跳过 {n_floor} 层")
log(f"    r 最大偏差: {max_r:.2e} | Z 最大偏差: {max_Z:.2e} | p 最大偏差: {max_p:.2e}")
log(f"    结论: {'PASS (浮点级)' if max(max_r,max_Z,max_p)<1e-9 else 'FAIL'}")
log(f"    concordant_flag 抽样复核不一致: {bad_conc}")

# ---------- 4) NaN 兜底全局规模 ----------
nan_per_sub={name:int((m.isna().any(axis=1)).sum()) for name,m in sub_mats.items()}
log(f"\n[4] NaN 兜底规模: 各子组含NaN基因数 {nan_per_sub}")
edges_arr=edges[['source','target']].values
aff={}
for name,m in sub_mats.items():
    nan_genes=set(expr.index[m.isna().any(axis=1)])
    cnt=sum(1 for s,t in edges_arr if (s in nan_genes or t in nan_genes))
    aff[name]=cnt
log(f"    各子组受NaN兜底影响的边数(估算): {aff}")
log(f"    低层(主证据)受影响: {aff['ad_low']+aff['no_low']:,} 边 -> 被强制 r=0/Z=0/p=1")

# ---------- 5) 科学提示: 分层后 AD/Normal 构成失衡 ----------
log(f"\n[5] 分层构成 (科学提示):")
log(f"    低层 AD占比 {len(ad_low)/(len(ad_low)+len(no_low))*100:.1f}%  高层 AD占比 {len(ad_high)/(len(ad_high)+len(no_high))*100:.1f}%")
log(f"    => 高层 Normal 仅 {len(no_high)} 样本, 该层统计势偏低(SE更大), 显著性少于低层主要源于样本量而非生物学")
L.close(); print("DONE -> check_step08_report.txt")
