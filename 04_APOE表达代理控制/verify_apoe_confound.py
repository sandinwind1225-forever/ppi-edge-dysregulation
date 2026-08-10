# -*- coding: utf-8 -*-
"""
验证用户假设：1289 候选边在"排除 APOE 效应"后，是否把 AD 核心基因刷掉了，
导致 §4.7 与 AD 数据集交集显示 depletion（耗竭）——即 cross-validation 本身自相矛盾。

对比两套候选集：
  post-APOE (post) = step09 discovery_bonferroni_full.csv（APOE 受控后选法，survives_apoe_flag=True）
  pre-APOE  (pre)  = step06 unctrl 文件里 |Z| 最大的 1289 条边（未排除 APOE 时会选出的边）

不修改论文，只输出结论。放在 整改step/ 主目录。
"""
import csv, os
from collections import defaultdict
import numpy as np
import openpyxl

BASE = r"G:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
STEP03 = os.path.join(BASE, "step03_PPI边宇宙构建", "discovery_edge_list.csv")
STEP09 = os.path.join(BASE, "step09_综合排名与候选筛选", "discovery_bonferroni_full.csv")
UNCTRL  = os.path.join(BASE, "step06_全量PPI边Fisherz扫描", "hbtrc_pfc_all_edges_unctrl.csv")
XLSX   = os.path.join(BASE, "整改step", "02_interpretability_gwas", "Jansen2019_SuppTable.xlsx")

OUT = []
def log(s=""):
    OUT.append(str(s)); print(s)

# ---------------------------------------------------------------------------
# 边宇宙（与 verify_review2 完全一致）
# ---------------------------------------------------------------------------
log("=" * 72)
log("APOE 混杂验证：排除 APOE 是否刷掉了 AD 核心基因（导致 §4.7 depletion）")
log("=" * 72)
adj = defaultdict(set); all_genes = set(); uni_edges = []
with open(STEP03, newline='', encoding='utf-8-sig') as f:
    r = csv.reader(f); next(r)
    for row in r:
        a, b = row[0].strip(), row[1].strip()
        if not a or not b: continue
        adj[a].add(b); adj[b].add(a); all_genes.add(a); all_genes.add(b)
        uni_edges.append((a, b))
gene_list = sorted(all_genes); g2i = {g: i for i, g in enumerate(gene_list)}
N = len(gene_list); M = len(uni_edges)
log(f"宇宙基因={N:,}  宇宙边={M:,}")

# ---------------------------------------------------------------------------
# post-APOE 候选集（1289，APOE 受控后）
# ---------------------------------------------------------------------------
post_edges = []
with open(STEP09, newline='', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        a, b = row['source'].strip(), row['target'].strip()
        if a and b: post_edges.append((a, b))
post_genes = set(g for a, b in post_edges for g in (a, b))
P = len(post_edges)
log(f"\n[post-APOE] 候选边={P:,}  端点基因={len(post_genes):,}")

# ---------------------------------------------------------------------------
# pre-APOE 候选集（unctrl 文件 |Z| 最大 1289 条）
# ---------------------------------------------------------------------------
rows = []
with open(UNCTRL, newline='', encoding='utf-8-sig') as f:
    r = csv.DictReader(f)
    for row in r:
        a, b = row['source'].strip(), row['target'].strip()
        try: z = abs(float(row['Z']))
        except: continue
        rows.append((z, a, b))
rows.sort(key=lambda x: x[0], reverse=True)
pre_edges = [(a, b) for _, a, b in rows[:P]]
pre_genes = set(g for a, b in pre_edges for g in (a, b))
log(f"[pre-APOE ] 候选边={len(pre_edges):,}  端点基因={len(pre_genes):,}")

# 两套候选集的边级重合（稳定性）
post_set = set(post_edges); pre_set = set(pre_edges)
edge_overlap = len(post_set & pre_set)
log(f"两套候选集的边级重合：{edge_overlap}/{P} = {100*edge_overlap/P:.1f}%")

# 基因级分解：APOE 驱动 vs 非APOE
common_genes = post_genes & pre_genes
apoe_driven  = pre_genes - post_genes     # 仅 pre（未控APOE）才出现的基因 = APOE 驱动
non_apoe     = post_genes - pre_genes     # 仅 post（控APOE后）才出现的基因 = 非APOE 扰动
log(f"共同基因={len(common_genes):,}  | APOE驱动独有基因(pre-only)={len(apoe_driven):,}  | 非APOE独有基因(post-only)={len(non_apoe):,}")

# ---------------------------------------------------------------------------
# 参考基因集（与 verify_review2 一致）
# ---------------------------------------------------------------------------
def load_jansen(xlsx):
    wb = openpyxl.load_workbook(xlsx, read_only=True)
    ws = wb['Table S13']; genes = set()
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i < 4: continue
        g = row[1]
        if g and str(g).strip(): genes.add(str(g).strip().upper())
    return genes
JANSEN = load_jansen(XLSX)
DEG = set("""DCAF12 PLPP1 IGF1R WDR1 HADH MED1 SPECC1L RSU1 DCAF1 ZMPSTE24 UBAP1 DDX58
SIK2 FANCE MCMBP CBX5 LRRC39 CCDC102B DMAC1 MRPS25 TAF1D CHCHD7 ZNF23 PDCD6 ITPA LETMD1
AMY2B SMIM10L1 PARL ELP2 AZIN2 CNPY2 MDP1 ANAPC4 SFPQ TUBGCP2 RBM45 CDK5RAP1 SNRNP40 RNF34 GTF2H5""".split())
KEGG = set("""AKT3 FRAT1 CASP12 PPIF ADAM10 CDK5 PSMD14 APC2 RTN3 TUBA1B TUBB3 TUBB4A TUBB4B
ATP5PD CHRM1 CHRM3 CHRM5 TUBA3E CHRNA7 CHUK CSNK1A1L COX6B2 NDUFA11 COX4I1 COX5B COX6A1 COX6A2
COX6B1 COX6C COX7A1 COX7A2 COX7B COX7C COX8A PSMA8 CSF1 CSNK1A1 CSNK2A1 CSNK2A2 CSNK2B KLC3
CTNNB1 CYBB CYC1 CALML6 DDIT3 COX7B2 AGER DVL1 DVL2 DVL3 EIF2S1 SLC39A11 TUBB AKT1 AKT2 ERN1
SLC39A12 ATG14 ATF6 DKK1 ATG2A PLCB1 NCSTN FRAT2 SLC39A14 BACE1 MTOR FZD2 SLC39A6 BACE2 GAPDH
TUBB8B WIPI2 NOX1 UQCRQ DKK4 DKK2 SLC39A1 GNAQ CSNK2A3 SLC39A5 GRIN1 GRIN2A GRIN2B GRIN2C GRIN2D
SLC25A4 GRM5 SLC25A5 SLC25A6 GSK3B UQCR10 NRBF2 SLC39A3 SLC39A2 HSD17B10 PIK3R4 APAF1 APBB1 APC
HRAS IDE COX8C TUBB8 TUBB2B APOE APP FAS IKBKB IL1A IL1B IL6 INS INSR IRS1 ARAF ITPR1 ITPR2 ITPR3
NDUFS7 KIF5A KIF5B KIF5C KLC1 KRAS LPL LRP1 LRP6 LRP5 MAPT MAP3K5 MME UQCRHL BECN2 ATP6 ATP8 COX1
COX2 COX3 CYTB ND1 ND2 ND3 ND4 ND4L ND5 ND6 ATF4 NDUFA1 NDUFA2 NDUFA3 COXFA4 NDUFA5 NDUFA6 NDUFA7
NDUFA8 NDUFA9 NDUFA10 NDUFAB1 NDUFB1 NDUFB2 NDUFB3 NDUFB4 NDUFB5 NDUFB6 NDUFB7 NDUFB8 NDUFB9
NDUFB10 NDUFC1 NDUFS1 NDUFS2 NDUFS3 NDUFV1 NDUFS4 NDUFS5 NDUFS6 NDUFS8 NDUFV2 NDUFV3 NFKB1 NOS1
NOS2 ATP2A1 ATP2A2 ATP2A3 SLC11A2 NRAS ATP5F1A NOX4 ATP5F1B ATP5F1C NDUFA13 APH1A ATP5F1D WNT16
ATP5F1E ATP5PB ATP5MC1 ATP5MC2 ATP5MC3 CALML5 TUBA8 ATP5PF PIK3C3 PIK3CA PIK3CB PIK3CD PIK3R1
PIK3R2 PLCB2 PLCB3 PLCB4 ATP5PO CYCS WNT4 NDUFB11 PPID WIPI1 ATG2B PPP3CA PPP3CB PPP3CC SLC39A9
PPP3R1 PPP3R2 AMBRA1 SLC39A4 PSENEN MAPK1 MAPK3 NDUFA12 MAPK8 MAPK9 MAPK10 MAP2K1 MAP2K7
EIF2AK2 PSEN1 PSEN2 PSMA1 PSMA2 PSMA3 PSMA4 PSMA5 PSMA6 PSMA7 PSMB1 PSMB2 PSMB3 PSMB4 PSMB5
PSMB6 PSMB7 PSMC1 PSMC2 PSMC3 PSMC4 PSMC5 PSMC6 PSMD1 PSMD2 PSMD3 PSMD4 PSMD7 PSMD8 RTN4 PSMD9
PSMD11 PSMD12 SLC39A10 PSMD13 BAD PTGS2 RAF1 RELA ATG101 RYR3 BID SDHA SDHB SDHC SDHD SLC39A8
KLC2 SNCA BRAF ADAM17 TNF TNFRSF1A TRAF2 TUBA4A TUBA3C TUBB2A UQCRB UQCRC1 UQCRC2 UQCRFS1 UQCRH
VDAC1 VDAC2 VDAC3 WNT1 WNT2 WNT3 WNT5A WNT6 WNT7A WNT7B WNT8A WNT8B WNT10B WNT11 WNT2B WNT9A
WNT9B XBP1 CACNA1C CACNA1D CACNA1F CACNA1S TUBA1A FZD5 SLC39A7 FZD3 SEM1 TUBAL3 TUBA4B CALM1
WNT10A CALM2 CALM3 CALML3 TUBB1 WNT5B CAPN1 CAPN2 AXIN1 AXIN2 FZD1 FZD4 FZD6 FZD7 FZD8 FZD9
SLC25A31 APH1B CASP3 ULK1 CASP8 CASP9 TUBB6 COX4I2 IRS4 TUBA1C PIK3R3 IKBKG IRS2 BECN1 FADD
CDK5R1 NAE1 WNT3A CHRFAM7A KLC4 MCU SLC39A13 COX7A2L CALML4 COX5A EIF2AK3 ULK2 ATG13 RB1CC1 PSMD6""".split())
refs = {
    "Jansen GWAS (germline)": JANSEN & all_genes,
    "RNA-seq DEG (expression)": DEG & all_genes,
    "KEGG AD pathway": KEGG & all_genes,
}

# 度匹配期望（与 verify_review2 同口径，RNG 固定）
uni_arr = np.array([[g2i[a], g2i[b]] for a, b in uni_edges], dtype=np.int32)
rng = np.random.default_rng(20260731)
n_perm = 5000
ref_bool = {name: np.zeros(N, dtype=bool) for name in refs}
for name, gset in refs.items():
    for g in gset: ref_bool[name][g2i[g]] = True
perm = {name: np.empty(n_perm, dtype=np.int64) for name in refs}
for it in range(n_perm):
    idx = rng.choice(M, size=P, replace=False)
    genes = np.unique(uni_arr[idx].ravel())
    for name in refs:
        perm[name][it] = int(ref_bool[name][genes].sum())
deg_exp = {name: float(perm[name].mean()) for name in refs}

log()
log("=" * 72)
log("结果：post-APOE(实际候选) vs pre-APOE(未控APOE) vs 度匹配期望")
log("=" * 72)
log(f"{'参考集':26}{'pre重叠':>8}{'post重叠':>9}{'度匹配期望':>11}  判定(pre vs post)")
for name in refs:
    pre_o = len(pre_genes & refs[name])
    post_o = len(post_genes & refs[name])
    de = deg_exp[name]
    arrow = "pre>post (APOE控制刷掉AD基因)" if pre_o > post_o else "post>=pre"
    log(f"{name:26}{pre_o:>8}{post_o:>9}{de:>11.1f}  {arrow}")

log()
log("=" * 72)
log("基因级分解：APOE驱动独有基因(pre-only) vs 非APOE独有基因(post-only)")
log("=" * 72)
log(f"{'参考集':26}{'APOE驱动独有':>13}{'非APOE独有':>12}{'共同':>7}")
for name in refs:
    a = len(apoe_driven & refs[name]); b = len(non_apoe & refs[name]); c = len(common_genes & refs[name])
    log(f"{name:26}{a:>13}{b:>12}{c:>7}")
log()
log(f"APOE驱动独有基因总数={len(apoe_driven)}  其中命中任一AD参考集的基因数="
    f"{len(apoe_driven & (refs['Jansen GWAS (germline)']|refs['RNA-seq DEG (expression)']|refs['KEGG AD pathway']))}")
log(f"非APOE独有基因总数={len(non_apoe)}    其中命中任一AD参考集的基因数="
    f"{len(non_apoe & (refs['Jansen GWAS (germline)']|refs['RNA-seq DEG (expression)']|refs['KEGG AD pathway']))}")

# 写报告
report = os.path.join(BASE, "整改step", "verify_apoe_confound_report.txt")
with open(report, 'w', encoding='utf-8') as f:
    f.write("\n".join(OUT))
log()
log(f"[完成] 报告已写入：{report}")
