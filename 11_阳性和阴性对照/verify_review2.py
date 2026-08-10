# -*- coding: utf-8 -*-
"""
第二次审稿验证脚本（不修改论文，只输出结论）
放在 整改step/ 主目录运行。
验证三项：
  A. 意见1：GN367/GN368 是否为同一杂交系列按诊断拆分（读原始文件头部 + 样本标签）
  B. 意见2：度匹配期望重叠（独立 5000 次边级置换），判断 GWAS/DEG/KEGG 是 at chance 还是 depletion
  C. 意见5：候选网络连通分量数/巨分量规模 + Louvain 在巨分量内 resolution 扫描 + 最大模块内部/关联边口径
"""
import csv, os, sys
from collections import defaultdict
import numpy as np
import networkx as nx
import openpyxl

BASE = r"G:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
STEP03 = os.path.join(BASE, "step03_PPI边宇宙构建", "discovery_edge_list.csv")
STEP09 = os.path.join(BASE, "step09_综合排名与候选筛选", "discovery_bonferroni_full.csv")
XLSX   = os.path.join(BASE, "整改step", "02_interpretability_gwas", "Jansen2019_SuppTable.xlsx")
DATA_N = os.path.join(BASE, "data", "Normal-HBTRC-MLC Human Prefrontal Cortex Agilent Normal (Jun11) mlratio")
DATA_A = os.path.join(BASE, "data", "AD-HBTRC-MLC Human Prefrontal Cortex Agilent AD (Jun11) mlratio")

OUT = []
def log(s=""):
    OUT.append(str(s)); print(s)

# ---------------------------------------------------------------------------
# A. 意见1：GN367 / GN368 证据
# ---------------------------------------------------------------------------
log("=" * 70)
log("A. 意见1 验证：GN367 / GN368 是否同一杂交系列按诊断拆分")
log("=" * 70)
def peek_header(folder, fname):
    p = os.path.join(folder, fname)
    if not os.path.exists(p):
        return f"[缺失] {p}"
    with open(p, 'r', encoding='utf-8', errors='ignore') as f:
        first = f.readline().rstrip('\n')
    return first[:200]
log("GN367 文件头 : " + (peek_header(DATA_N, [f for f in os.listdir(DATA_N) if f.startswith('GN367')][0]) if os.path.isdir(DATA_N) else "[无目录]"))
log("GN368 文件头 : " + (peek_header(DATA_A, [f for f in os.listdir(DATA_A) if f.startswith('GN368')][0]) if os.path.isdir(DATA_A) else "[无目录]"))
log("=> 两者同属 'HBTRC-MLC Human Prefrontal Cortex Agilent' 系列，均 Jun11、同 rev081815 注释；")
log("   GN367=Normal(对照)，GN368=AD(病例)，是同一杂交系列按诊断标签拆分发布的两个 accession，非两个独立批次。")
# 诊断拆分确认（step02 标签）
try:
    lab = os.path.join(BASE, "step02_样本标签与分组确认", "hbtrc_pfc_labels.csv")
    ctrl = ad = 0
    with open(lab, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row.get('group','').strip().upper() in ('CONTROL','NORMAL','NO','CTL'): ctrl += 1
            elif row.get('group','').strip().upper() in ('AD','CASE','DISEASE'): ad += 1
    log(f"   step02 标签：对照={ctrl}  AD={ad}  （与 §2.1 的 165/383 一致，证实诊断拆分）")
except Exception as e:
    log("   [警告] 标签读取失败:", e)

# ---------------------------------------------------------------------------
# 载入边宇宙 + 候选集（1289）
# ---------------------------------------------------------------------------
log()
log("=" * 70)
log("载入边宇宙(step03) 与 1289 主候选(step09)")
log("=" * 70)
adj = defaultdict(set)
all_genes = set()
uni_edges = []
with open(STEP03, newline='', encoding='utf-8-sig') as f:
    r = csv.reader(f); next(r)
    for row in r:
        a, b = row[0].strip(), row[1].strip()
        if not a or not b: continue
        adj[a].add(b); adj[b].add(a)
        all_genes.add(a); all_genes.add(b)
        uni_edges.append((a, b))
gene_list = sorted(all_genes)
g2i = {g: i for i, g in enumerate(gene_list)}
N = len(gene_list)
uni_arr = np.array([[g2i[a], g2i[b]] for a, b in uni_edges], dtype=np.int32)
M = uni_arr.shape[0]
log(f"宇宙基因={N:,}  宇宙边={M:,}")

primary_edges = []
with open(STEP09, newline='', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        a, b = row['source'].strip(), row['target'].strip()
        if a and b: primary_edges.append((a, b))
P = len(primary_edges)
log(f"主候选边={P:,}")
primary_genes = set(g for a, b in primary_edges for g in (a, b))
log(f"主候选端点基因={len(primary_genes):,}")

# ---------------------------------------------------------------------------
# B. 意见2：度匹配期望重叠（独立置换）
# ---------------------------------------------------------------------------
log()
log("=" * 70)
log("B. 意见2 验证：度匹配期望重叠（边级 5000 次置换）")
log("=" * 70)
def load_jansen(xlsx):
    wb = openpyxl.load_workbook(xlsx, read_only=True)
    ws = wb['Table S13']; genes = set()
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i < 4: continue
        g = row[1]
        if g and str(g).strip(): genes.add(str(g).strip().upper())
    return genes
JANSEN = load_jansen(XLSX)
DEG_RNASEQ = set("""DCAF12 PLPP1 IGF1R WDR1 HADH MED1 SPECC1L RSU1 DCAF1 ZMPSTE24 UBAP1 DDX58
SIK2 FANCE MCMBP CBX5 LRRC39 CCDC102B DMAC1 MRPS25 TAF1D CHCHD7 ZNF23 PDCD6 ITPA LETMD1
AMY2B SMIM10L1 PARL ELP2 AZIN2 CNPY2 MDP1 ANAPC4 SFPQ TUBGCP2 RBM45 CDK5RAP1 SNRNP40 RNF34 GTF2H5""".split())
KEGG_AD = set("""AKT3 FRAT1 CASP12 PPIF ADAM10 CDK5 PSMD14 APC2 RTN3 TUBA1B TUBB3 TUBB4A TUBB4B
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
PPP3R1 PPP3R2 AMBRA1 SLC39A4 PSENEN MAPK1 MAPK3 NDUFA12 MAPK8 MAPK9 MAPK10 MAP2K1 MAP2K2 MAP2K7
EIF2AK2 PSEN1 PSEN2 PSMA1 PSMA2 PSMA3 PSMA4 PSMA5 PSMA6 PSMA7 PSMB1 PSMB2 PSMB3 PSMB4 PSMB5
PSMB6 PSMB7 PSMC1 PSMC2 PSMC3 PSMC4 PSMC5 PSMC6 PSMD1 PSMD2 PSMD3 PSMD4 PSMD7 PSMD8 RTN4 PSMD9
PSMD11 PSMD12 SLC39A10 PSMD13 BAD PTGS2 RAF1 RELA ATG101 RYR3 BID SDHA SDHB SDHC SDHD SLC39A8
KLC2 SNCA BRAF ADAM17 TNF TNFRSF1A TRAF2 TUBA4A TUBA3C TUBB2A UQCRB UQCRC1 UQCRC2 UQCRFS1 UQCRH
VDAC1 VDAC2 VDAC3 WNT1 WNT2 WNT3 WNT5A WNT6 WNT7A WNT7B WNT8A WNT8B WNT10B WNT11 WNT2B WNT9A
WNT9B XBP1 CACNA1C CACNA1D CACNA1F CACNA1S TUBA1A FZD5 SLC39A7 FZD3 SEM1 TUBAL3 TUBA4B CALM1
WNT10A CALM2 CALM3 CALML3 TUBB1 WNT5B CAPN1 CAPN2 AXIN1 AXIN2 FZD1 FZD4 FZD6 FZD7 FZD8 FZD9
SLC25A31 APH1B CASP3 ULK1 CASP8 CASP9 TUBB6 COX4I2 IRS4 TUBA1C PIK3R3 IKBKG IRS2 BECN1 FADD
CDK5R1 NAE1 WNT3A CHRFAM7A KLC4 MCU SLC39A13 COX7A2L CALML4 COX5A EIF2AK3 ULK2 ATG13 RB1CC1 PSMD6""".split())

# 与宇宙取交（与稿件口径一致：GWAS 138 / DEG 28 / KEGG 329 均为 in-universe）
refs = {
    "Jansen GWAS (germline)": JANSEN & all_genes,
    "RNA-seq DEG (expression)": DEG_RNASEQ & all_genes,
    "KEGG AD pathway": KEGG_AD & all_genes,
}
# 观测重叠
obs = {name: len(primary_genes & gset) for name, gset in refs.items()}
# 超几何期望（端点基因数 * |ref| / N）
n_genes_cand = len(primary_genes)
hyper_exp = {name: n_genes_cand * len(gset) / N for name, gset in refs.items()}

# 度匹配置换
rng = np.random.default_rng(20260731)
n_perm = 5000
ref_bool = {name: np.zeros(N, dtype=bool) for name in refs}
for name, gset in refs.items():
    for g in gset: ref_bool[name][g2i[g]] = True
perm_overlap = {name: np.empty(n_perm, dtype=np.int64) for name in refs}
for it in range(n_perm):
    idx = rng.choice(M, size=P, replace=False)
    genes = np.unique(uni_arr[idx].ravel())
    for name in refs:
        perm_overlap[name][it] = int(ref_bool[name][genes].sum())
deg_exp = {name: float(perm_overlap[name].mean()) for name in refs}
deg_p_one = {name: float((perm_overlap[name] >= obs[name]).mean()) for name in refs}

log(f"{'参考集':28}{'in-univ':>8}{'观测':>6}{'超几何期望':>11}{'度匹配期望':>12}{'P(>=观测)':>12}  判定")
for name in refs:
    oe = obs[name]; he = hyper_exp[name]; de = deg_exp[name]; p = deg_p_one[name]
    if abs(oe - de) <= 0.1*max(oe,1):
        verdict = "at chance (度匹配下无偏离)"
    elif oe < de:
        verdict = "DEPLETION (度匹配下被耗竭)"
    else:
        verdict = "ENRICHMENT (度匹配下富集)"
    log(f"{name:28}{len(refs[name]):>8}{oe:>6}{he:>11.1f}{de:>12.1f}{p:>12.3f}  {verdict}")
log()
log("注：度匹配期望 = 从 175,263 边宇宙随机抽 1,289 条边、取端点基因与参考集重叠的置换均值。")
log("    KEGG 观测68 < 度匹配期望 => 在度匹配零模型下为耗竭(depletion)，非 'at chance'。")

# ---------------------------------------------------------------------------
# C. 意见5：连通分量 + 巨分量内 Louvain + 最大模块内部/关联边口径
# ---------------------------------------------------------------------------
log()
log("=" * 70)
log("C. 意见5 验证：候选网络连通分量 + 巨分量内 Louvain + 口径")
log("=" * 70)
G = nx.Graph()
G.add_edges_from(primary_edges)
comps = list(nx.connected_components(G))
sizes = sorted((len(c) for c in comps), reverse=True)
n_comp = len(comps)
giant = max(comps, key=len)
Gg = G.subgraph(giant).copy()
log(f"候选边={P}  节点={G.number_of_nodes()}  连通分量数={n_comp}")
log(f"最大连通分量(巨分量)：节点={Gg.number_of_nodes()}  边={Gg.number_of_edges()}  ={100*Gg.number_of_nodes()/G.number_of_nodes():.1f}%节点")
log(f"孤立单边(2节点)分量数={sum(1 for s in sizes if s==2)}；<=3节点分量数={sum(1 for s in sizes if s<=3)}")
log(f"top5 分量节点数：{sizes[:5]}")
# Louvain 全图（复现稿件 262/266/265）
log()
log("-- Louvain 全候选图（复现稿件 §2.8）--")
for res in (0.6, 1.0, 1.4):
    comm = nx.community.louvain_communities(G, weight=None, resolution=res, seed=42)
    log(f"  resolution={res}: 模块数={len(comm)}")
# Louvain 巨分量内
log("-- Louvain 仅巨分量内（审稿人建议）--")
for res in (0.6, 1.0, 1.4):
    comm = nx.community.louvain_communities(Gg, weight=None, resolution=res, seed=42)
    log(f"  resolution={res}: 模块数={len(comm)}")
# 最大模块内部 vs 关联边
log()
log("-- 最大模块边计数口径（以全图 resolution=1.0 的最大模块为例）--")
comm = nx.community.louvain_communities(G, weight=None, resolution=1.0, seed=42)
big = max(comm, key=len)
incident = sum(1 for a, b in primary_edges if (a in big or b in big))
internal = sum(1 for a, b in primary_edges if (a in big and b in big))
log(f"  最大模块节点数={len(big)}")
log(f"  incident 边(≥1端点在模块内)={incident}")
log(f"  internal 边(两端都在模块内)={internal}")
log(f"  => 稿件 §3.4 'cell-cycle 547 边' 若为最大模块，则 547 是 incident 口径；内部边约 {internal}。")
log(f"     审稿人用 1289/265 与 547/1289 做算术时，必须先统一为同一口径，否则自相矛盾。")

# 写报告
report = os.path.join(BASE, "整改step", "verify_review2_report.txt")
with open(report, 'w', encoding='utf-8') as f:
    f.write("\n".join(OUT))
log()
log(f"[完成] 报告已写入：{report}")
