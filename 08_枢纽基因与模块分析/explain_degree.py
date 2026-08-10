# -*- coding: utf-8 -*-
# 解释"度匹配期望为什么高" + "候选集 vs 随机集 度分布对比"
import csv, os
from collections import defaultdict
import numpy as np
import openpyxl

BASE = r"G:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
STEP03 = os.path.join(BASE, "step03_PPI边宇宙构建", "discovery_edge_list.csv")
STEP09 = os.path.join(BASE, "step09_综合排名与候选筛选", "discovery_bonferroni_full.csv")
XLSX   = os.path.join(BASE, "整改step", "02_interpretability_gwas", "Jansen2019_SuppTable.xlsx")

# --- 载入边宇宙 ---
deg = defaultdict(int)
all_genes = set()
uni_edges = []
with open(STEP03, newline='', encoding='utf-8-sig') as f:
    r = csv.reader(f); next(r)
    for row in r:
        a, b = row[0].strip(), row[1].strip()
        if not a or not b: continue
        deg[a]+=1; deg[b]+=1
        all_genes.add(a); all_genes.add(b)
        uni_edges.append((a,b))
N = len(all_genes); M = len(uni_edges)
avg_deg = 2*M/N
print(f"宇宙：基因={N:,}  边={M:,}  平均度={avg_deg:.1f}  中位度={np.median(list(deg.values())):.0f}")
# 全宇宙里"随机一条边碰到 KEGG 类 hub"的基线率（用度占比）
all_deg_sum = sum(deg.values())

# --- 载入候选集(1289边) ---
cand_edges=[]
with open(STEP09, newline='', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        a,b=row['source'].strip(),row['target'].strip()
        if a and b: cand_edges.append((a,b))
P=len(cand_edges)
cand_genes=set(g for a,b in cand_edges for g in (a,b))
cand_deg=[deg[g] for g in cand_genes]
print(f"候选：边={P:,}  端点基因={len(cand_genes):,}  候选基因平均度={np.mean(cand_deg):.1f}  "
      f"(全宇宙平均={avg_deg:.1f})  => 候选基因更偏{'hub' if np.mean(cand_deg)>avg_deg else '边缘/低度'}")

# --- 参考集 ---
wb=openpyxl.load_workbook(XLSX, read_only=True); ws=wb['Table S13']; JANSEN=set()
for i,row in enumerate(ws.iter_rows(values_only=True)):
    if i<4: continue
    g=row[1]
    if g and str(g).strip(): JANSEN.add(str(g).strip().upper())
DEG=set("DCAF12 PLPP1 IGF1R WDR1 HADH MED1 SPECC1L RSU1 DCAF1 ZMPSTE24 UBAP1 DDX58 SIK2 FANCE MCMBP CBX5 LRRC39 CCDC102B DMAC1 MRPS25 TAF1D CHCHD7 ZNF23 PDCD6 ITPA LETMD1 AMY2B SMIM10L1 PARL ELP2 AZIN2 CNPY2 MDP1 ANAPC4 SFPQ TUBGCP2 RBM45 CDK5RAP1 SNRNP40 RNF34 GTF2H5".split())
KEGG=set("AKT3 FRAT1 CASP12 PPIF ADAM10 CDK5 PSMD14 APC2 RTN3 TUBA1B TUBB3 TUBB4A TUBB4B ATP5PD CHRM1 CHRM3 CHRM5 TUBA3E CHRNA7 CHUK CSNK1A1L COX6B2 NDUFA11 COX4I1 COX5B COX6A1 COX6A2 COX6B1 COX6C COX7A1 COX7A2 COX7B COX7C COX8A PSMA8 CSF1 CSNK1A1 CSNK2A1 CSNK2A2 CSNK2B KLC3 CTNNB1 CYBB CYC1 CALML6 DDIT3 COX7B2 AGER DVL1 DVL2 DVL3 EIF2S1 SLC39A11 TUBB AKT1 AKT2 ERN1 SLC39A12 ATG14 ATF6 DKK1 ATG2A PLCB1 NCSTN FRAT2 SLC39A14 BACE1 MTOR FZD2 SLC39A6 BACE2 GAPDH TUBB8B WIPI2 NOX1 UQCRQ DKK4 DKK2 SLC39A1 GNAQ CSNK2A3 SLC39A5 GRIN1 GRIN2A GRIN2B GRIN2C GRIN2D SLC25A4 GRM5 SLC25A5 SLC25A6 GSK3B UQCR10 NRBF2 SLC39A3 SLC39A2 HSD17B10 PIK3R4 APAF1 APBB1 APC HRAS IDE COX8C TUBB8 TUBB2B APOE APP FAS IKBKB IL1A IL1B IL6 INS INSR IRS1 ARAF ITPR1 ITPR2 ITPR3 NDUFS7 KIF5A KIF5B KIF5C KLC1 KRAS LPL LRP1 LRP6 LRP5 MAPT MAP3K5 MME UQCRHL BECN2 ATP6 ATP8 COX1 COX2 COX3 CYTB ND1 ND2 ND3 ND4 ND4L ND5 ND6 ATF4 NDUFA1 NDUFA2 NDUFA3 COXFA4 NDUFA5 NDUFA6 NDUFA7 NDUFA8 NDUFA9 NDUFA10 NDUFAB1 NDUFB1 NDUFB2 NDUFB3 NDUFB4 NDUFB5 NDUFB6 NDUFB7 NDUFB8 NDUFB9 NDUFB10 NDUFC1 NDUFS1 NDUFS2 NDUFS3 NDUFV1 NDUFS4 NDUFS5 NDUFS6 NDUFS8 NDUFV2 NDUFV3 NFKB1 NOS1 NOS2 ATP2A1 ATP2A2 ATP2A3 SLC11A2 NRAS ATP5F1A NOX4 ATP5F1B ATP5F1C NDUFA13 APH1A ATP5F1D WNT16 ATP5PB ATP5MC1 ATP5MC2 ATP5MC3 CALML5 TUBA8 ATP5PF PIK3C3 PIK3CA PIK3CB PIK3CD PIK3R1 PIK3R2 PLCB2 PLCB3 PLCB4 ATP5PO CYCS WNT4 NDUFB11 PPID WIPI1 ATG2B PPP3CA PPP3CB PPP3CC SLC39A9 PPP3R1 PPP3R2 AMBRA1 SLC39A4 PSENEN MAPK1 MAPK3 NDUFA12 MAPK8 MAPK9 MAPK10 MAP2K1 MAP2K2 MAP2K7 EIF2AK2 PSEN1 PSEN2 PSMA1 PSMA2 PSMA3 PSMA4 PSMA5 PSMA6 PSMA7 PSMB1 PSMB2 PSMB3 PSMB4 PSMB5 PSMB6 PSMB7 PSMC1 PSMC2 PSMC3 PSMC4 PSMC5 PSMC6 PSMD1 PSMD2 PSMD3 PSMD4 PSMD7 PSMD8 RTN4 PSMD9 PSMD11 PSMD12 SLC39A10 PSMD13 BAD PTGS2 RAF1 RELA ATG101 RYR3 BID SDHA SDHB SDHC SDHD SLC39A8 KLC2 SNCA BRAF ADAM17 TNF TNFRSF1A TRAF2 TUBA4A TUBA3C TUBB2A UQCRB UQCRC1 UQCRC2 UQCRFS1 UQCRH VDAC1 VDAC2 VDAC3 WNT1 WNT2 WNT3 WNT5A WNT6 WNT7A WNT7B WNT8A WNT8B WNT10B WNT11 WNT2B WNT9A WNT9B XBP1 CACNA1C CACNA1D CACNA1F CACNA1S TUBA1A FZD5 SLC39A7 FZD3 SEM1 TUBAL3 TUBA4B CALM1 WNT10A CALM2 CALM3 CALML3 TUBB1 WNT5B CAPN1 CAPN2 AXIN1 AXIN2 FZD1 FZD4 FZD6 FZD7 FZD8 FZD9 SLC25A31 APH1B CASP3 ULK1 CASP8 CASP9 TUBB6 COX4I2 IRS4 TUBA1C PIK3R3 IKBKG IRS2 BECN1 FADD CDK5R1 NAE1 WNT3A CHRFAM7A KLC4 MCU SLC39A13 COX7A2L CALML4 COX5A EIF2AK3 ULK2 ATG13 RB1CC1 PSMD6".split())

refs={"Jansen GWAS":JANSEN,"RNA-seq DEG":DEG,"KEGG AD":KEGG}
print()
print(f"{'参考集':14}{'in-univ':>8}{'平均度':>9}{'基因级期望':>12}{'边级度匹配期望(近似)':>22}")
for name,gs in refs.items():
    gset=gs & all_genes
    ad=np.mean([deg[g] for g in gset])
    gene_exp = len(cand_genes)*len(gset)/N            # 超几何/基因级
    edge_exp = P * sum(deg[g] for g in gset)/M        # 度匹配/边级近似
    print(f"{name:14}{len(gset):>8}{ad:>9.1f}{gene_exp:>12.1f}{edge_exp:>22.1f}")
print()
print("对照：候选集端点基因平均度 =", round(np.mean(cand_deg),1),
      " | 全宇宙平均度 =", round(avg_deg,1))
print("=> 若候选基因平均度 < 全宇宙，则'耗竭'可能是方法产物(显著边偏向低度基因)，而非生物学正交。")
