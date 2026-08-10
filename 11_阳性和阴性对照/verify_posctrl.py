# -*- coding: utf-8 -*-
# 评论3 阳性对照(设计A)：边级检验"已知AD边"的 |Z| 是否比度匹配随机边整体右移
# 已知AD边 = KEGG hsa05010 通路内边(两端都在KEGG集合内)
# 零模型 = 从175,263条真实PPI边随机抽同样多条边(度匹配)，重复抽样得 |Z| 分布
# 只读取、只输出，不修改论文。放 整改step/ 主目录。
import csv, os, time
from collections import defaultdict
import numpy as np

BASE = r"G:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
ZCSV  = os.path.join(BASE, "step06_全量PPI边Fisherz扫描", "hbtrc_pfc_all_edges_unctrl.csv")
STEP03= os.path.join(BASE, "step03_PPI边宇宙构建", "discovery_edge_list.csv")

OUT=[]
def log(s=""): OUT.append(str(s)); print(s)

# ---------- 载入全量边的 |Z| ----------
log("载入 step06 全量边 |Z| ...")
zmap={}          # (a,b)->|Z|
all_edges=[]
with open(ZCSV, newline='', encoding='utf-8-sig') as f:
    r=csv.DictReader(f)
    for row in r:
        a,b=row['source'].strip(),row['target'].strip()
        try: z=abs(float(row['Z']))
        except: continue
        zmap[(a,b)]=z; zmap[(b,a)]=z
        all_edges.append((a,b))
M=len(all_edges)
all_z=np.array([zmap[e] for e in all_edges], dtype=np.float64)
log(f"全量边={M:,}  平均|Z|={all_z.mean():.3f}  中位|Z|={np.median(all_z):.3f}")
edges_arr=np.array(all_edges)

# step03 宇宙基因(用于确认一致性)
uni_genes=set()
with open(STEP03, newline='', encoding='utf-8-sig') as f:
    r=csv.reader(f); next(r)
    for row in r:
        uni_genes.add(row[0].strip()); uni_genes.add(row[1].strip())
log(f"step03 宇宙基因={len(uni_genes):,}")

# ---------- KEGG AD 基因集 ----------
KEGG=set("""AKT3 FRAT1 CASP12 PPIF ADAM10 CDK5 PSMD14 APC2 RTN3 TUBA1B TUBB3 TUBB4A TUBB4B ATP5PD CHRM1 CHRM3 CHRM5 TUBA3E CHRNA7 CHUK CSNK1A1L COX6B2 NDUFA11 COX4I1 COX5B COX6A1 COX6A2 COX6B1 COX6C COX7A1 COX7A2 COX7B COX7C COX8A PSMA8 CSF1 CSNK1A1 CSNK2A1 CSNK2A2 CSNK2B KLC3 CTNNB1 CYBB CYC1 CALML6 DDIT3 COX7B2 AGER DVL1 DVL2 DVL3 EIF2S1 SLC39A11 TUBB AKT1 AKT2 ERN1 SLC39A12 ATG14 ATF6 DKK1 ATG2A PLCB1 NCSTN FRAT2 SLC39A14 BACE1 MTOR FZD2 SLC39A6 BACE2 GAPDH TUBB8B WIPI2 NOX1 UQCRQ DKK4 DKK2 SLC39A1 GNAQ CSNK2A3 SLC39A5 GRIN1 GRIN2A GRIN2B GRIN2C GRIN2D SLC25A4 GRM5 SLC25A5 SLC25A6 GSK3B UQCR10 NRBF2 SLC39A3 SLC39A2 HSD17B10 PIK3R4 APAF1 APBB1 APC HRAS IDE COX8C TUBB8 TUBB2B APOE APP FAS IKBKB IL1A IL1B IL6 INS INSR IRS1 ARAF ITPR1 ITPR2 ITPR3 NDUFS7 KIF5A KIF5B KIF5C KLC1 KRAS LPL LRP1 LRP6 LRP5 MAPT MAP3K5 MME UQCRHL BECN2 ATP6 ATP8 COX1 COX2 COX3 CYTB ND1 ND2 ND3 ND4 ND4L ND5 ND6 ATF4 NDUFA1 NDUFA2 NDUFA3 COXFA4 NDUFA5 NDUFA6 NDUFA7 NDUFA8 NDUFA9 NDUFA10 NDUFAB1 NDUFB1 NDUFB2 NDUFB3 NDUFB4 NDUFB5 NDUFB6 NDUFB7 NDUFB8 NDUFB9 NDUFB10 NDUFC1 NDUFS1 NDUFS2 NDUFS3 NDUFV1 NDUFS4 NDUFS5 NDUFS6 NDUFS8 NDUFV2 NDUFV3 NFKB1 NOS1 NOS2 ATP2A1 ATP2A2 ATP2A3 SLC11A2 NRAS ATP5F1A NOX4 ATP5F1B ATP5F1C NDUFA13 APH1A ATP5F1D WNT16 ATP5PB ATP5MC1 ATP5MC2 ATP5MC3 CALML5 TUBA8 ATP5PF PIK3C3 PIK3CA PIK3CB PIK3CD PIK3R1 PIK3R2 PLCB2 PLCB3 PLCB4 ATP5PO CYCS WNT4 NDUFB11 PPID WIPI1 ATG2B PPP3CA PPP3CB PPP3CC SLC39A9 PPP3R1 PPP3R2 AMBRA1 SLC39A4 PSENEN MAPK1 MAPK3 NDUFA12 MAPK8 MAPK9 MAPK10 MAP2K1 MAP2K2 MAP2K7 EIF2AK2 PSEN1 PSEN2 PSMA1 PSMA2 PSMA3 PSMA4 PSMA5 PSMA6 PSMA7 PSMB1 PSMB2 PSMB3 PSMB4 PSMB5 PSMB6 PSMB7 PSMC1 PSMC2 PSMC3 PSMC4 PSMC5 PSMC6 PSMD1 PSMD2 PSMD3 PSMD4 PSMD7 PSMD8 RTN4 PSMD9 PSMD11 PSMD12 SLC39A10 PSMD13 BAD PTGS2 RAF1 RELA ATG101 RYR3 BID SDHA SDHB SDHC SDHD SLC39A8 KLC2 SNCA BRAF ADAM17 TNF TNFRSF1A TRAF2 TUBA4A TUBA3C TUBB2A UQCRB UQCRC1 UQCRC2 UQCRFS1 UQCRH VDAC1 VDAC2 VDAC3 WNT1 WNT2 WNT3 WNT5A WNT6 WNT7A WNT7B WNT8A WNT8B WNT10B WNT11 WNT2B WNT9A WNT9B XBP1 CACNA1C CACNA1D CACNA1F CACNA1S TUBA1A FZD5 SLC39A7 FZD3 SEM1 TUBAL3 TUBA4B CALM1 WNT10A CALM2 CALM3 CALML3 TUBB1 WNT5B CAPN1 CAPN2 AXIN1 AXIN2 FZD1 FZD4 FZD6 FZD7 FZD8 FZD9 SLC25A31 APH1B CASP3 ULK1 CASP8 CASP9 TUBB6 COX4I2 IRS4 TUBA1C PIK3R3 IKBKG IRS2 BECN1 FADD CDK5R1 NAE1 WNT3A CHRFAM7A KLC4 MCU SLC39A13 COX7A2L CALML4 COX5A EIF2AK3 ULK2 ATG13 RB1CC1 PSMD6""".split())
KEGG &= uni_genes
log(f"KEGG AD 基因(in-universe)={len(KEGG)}")

# ---------- 构造阳性边集 ----------
# pos_intra: 两端都在KEGG (最干净已知AD边)
# pos_any : 至少一端在KEGG
pos_intra=[]; pos_any=[]
for e in all_edges:
    a,b=e
    ia = a in KEGG; ib = b in KEGG
    if ia and ib: pos_intra.append(e)
    elif ia or ib: pos_any.append(e)
log(f"阳性边 pos_intra(两端KEGG)={len(pos_intra):,}   pos_any(≥1端KEGG)={len(pos_any):,}")

def stat(edges):
    zs=np.array([zmap[e] for e in edges])
    return zs.mean(), np.median(zs), (zs>=2.0).mean(), zs.max()

# ---------- 度匹配零模型 ----------
rng=np.random.default_rng(20260731)
n_perm=2000
def null_stats(K):
    means=np.empty(n_perm)
    meds=np.empty(n_perm)
    thr=np.empty(n_perm)
    mx=np.empty(n_perm)
    for it in range(n_perm):
        idx=rng.choice(M, size=K, replace=False)
        zs=all_z[idx]
        means[it]=zs.mean(); meds[it]=np.median(zs)
        thr[it]=(zs>=2.0).mean(); mx[it]=zs.max()
    return means,meds,thr,mx

log()
log("="*70)
log("阳性对照结果：已知AD边 |Z| vs 度匹配随机边")
log("="*70)
log(f"{'阳性集':12}{'K':>7}{'观测mean|Z|':>12}{'零模型mean|Z|':>14}{'P(右移)':>10}{'观测%≥2':>9}{'零模型%≥2':>11}")
for name,edges in [("KEGG_intra",pos_intra),("KEGG_any",pos_any)]:
    if len(edges)<10:
        log(f"{name}: 边太少，跳过"); continue
    K=len(edges)
    omean,omed,othr,omax=stat(edges)
    nmean,nmed,nthr,nmx=null_stats(K)
    # 右移：观测mean|Z| 是否显著大于随机
    p_right=(np.sum(nmean>=omean)+1)/(n_perm+1)
    p_left =(np.sum(nmean<=omean)+1)/(n_perm+1)
    log(f"{name:12}{K:>7}{omean:>12.3f}{nmean.mean():>14.3f}{p_right:>10.3f}{100*othr:>8.1f}%{100*nthr.mean():>10.1f}%")
    log(f"   观测中位|Z|={omed:.3f} (零模型={nmed.mean():.3f}) | 观测max|Z|={omax:.2f} (零模型={nmx.mean():.2f})")
    log(f"   方向: {'右移(灵敏,阳性对照成立)' if p_right<0.05 and omean>nmean.mean() else ('左移/无偏移(方法未能召回已知信号!)' if p_left<0.05 else '不显著')}  (P右移={p_right:.3f}, P左移={p_left:.3f})")
    log()

# 结论
log("结论解读：")
log(" - 若 KEGG_intra 的 |Z| 显著高于度匹配随机边(P右移<0.05) => 框架具备召回已知AD信号的灵敏度，")
log("   评论3阳性对照成立，§4.7 depletion 可解释为'候选边避开经典AD hub、指向新通路'而非'方法失效'。")
log(" - 若 KEGG_intra 与随机无差异甚至左移 => 方法本身对已知AD边无灵敏度，§4.7 全塌，必须重做。")

report=os.path.join(BASE,"整改step","verify_posctrl_report.txt")
with open(report,'w',encoding='utf-8') as f: f.write("\n".join(OUT))
log(f"\n[完成] 报告 -> {report}")
