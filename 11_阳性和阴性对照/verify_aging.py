# -*- coding: utf-8 -*-
"""
衰老阳性对照（评论3 的阳性对照实验），放在 整改step/ 主目录。
思路：用与 AD 发现完全相同的方法（同 175,263 条 PPI 边宇宙、同 Fisher-z Δr），
      在 GSE48350 脑衰老数据上做 old vs young 比较，证明方法能测到真实共表达重连。

数据：step10 已备 GSE48350 表达矩阵；年龄信息在原始 series matrix 的 age(yrs) 行（step10 未存，这里重新解析）。
脑区处理：剔除年轻偏斜的 EC，限定 SFG+PCG+HIP（young/old 脑区构成平衡），避免脑区混淆。
附加：GSE48350 内部 AD(AA) vs Normal(C) 复现（独立队列复现阳性对照）。

指标：
  (a) 分布右移：mean|Z| vs 零模型 N(0,1) mean|Z|=0.798（SE=0.798/sqrt(M)）；frac|Z|>2(=4.55%)与>3(=0.27%)
  (b) 基因集富集：衰老显著边(|Z|>2)端点基因与 KEGG/GWAS 重叠，度匹配置换(5000)判富集/耗竭
      与 AD 发现里"KEGG 耗竭(68 vs 120)"形成对称反差 → 方法在真重连处点亮、在稳定核心处不亮
不修改论文，只输出结论。
"""
import csv, os, re
import numpy as np
import pandas as pd
import openpyxl

BASE = r"G:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
STEP03 = os.path.join(BASE, "step03_PPI边宇宙构建", "discovery_edge_list.csv")
EXPR = os.path.join(BASE, "step10_验证集数据准备", "validation_gse48350_all_expr_gene.csv")
LAB = os.path.join(BASE, "step10_验证集数据准备", "validation_gse48350_all_labels.csv")
RAW = os.path.join(BASE, "data", "GSE48350", "GSE48350_series_matrix.txt")
XLSX = os.path.join(BASE, "整改step", "02_interpretability_gwas", "Jansen2019_SuppTable.xlsx")

OUT = []
def log(s=""):
    OUT.append(str(s)); print(s)

# ---------------------------------------------------------------------------
log("=" * 72)
log("衰老阳性对照：GSE48350 old vs young 的 Fisher-z Δr（同 AD 发现方法）")
log("=" * 72)

# 1. 表达式矩阵
expr = pd.read_csv(EXPR, index_col=0)          # rows=samples, cols=genes
lab = pd.read_csv(LAB, index_col=0)            # rows=samples
samples = list(expr.index)
genes = list(expr.columns)
E = np.ascontiguousarray(expr.values, dtype=np.float64)   # samples x genes
gene_idx = {g: i for i, g in enumerate(genes)}
log(f"表达矩阵: {E.shape[0]} 样本 x {E.shape[1]} 基因")

# 2. 重新解析年龄（step10 未存）
lines = open(RAW, encoding='utf-8').read().splitlines()
for i, l in enumerate(lines):
    if l.startswith('ID_REF') or l.startswith('"ID_REF"'):
        hdr = i; break
sids = re.findall(r'"(GSM\d+)"', lines[hdr])
char = [l for l in lines if l.startswith('!Sample_characteristics_ch1')]
ageline = [l for l in char if l.split('\t')[1].strip('"').startswith('age (yrs)')][0]
age = [p.strip('"').strip() for p in ageline.split('\t')[1:]]
ages = np.array([int(re.search(r'(\d+)', age[k]).group(1)) for k in range(len(samples))])
log(f"年龄解析: n={len(ages)}, 范围 {ages.min()}-{ages.max()}, 中位 {int(np.median(ages))}")

# 3. 边宇宙（仅保留表达矩阵中存在的基因）
edges = []
with open(STEP03, newline='', encoding='utf-8-sig') as f:
    r = csv.reader(f); next(r)
    for row in r:
        a, b = row[0].strip(), row[1].strip()
        if a in gene_idx and b in gene_idx:
            edges.append((a, b))
M = len(edges)
ei = np.array([gene_idx[a] for a, b in edges])
ej = np.array([gene_idx[b] for a, b in edges])
log(f"边宇宙(表达矩阵内): M={M:,}")

# 4. 分组（皮层/边缘区 SFG+PCG+HIP；young<=50, old>=75）
reg = lab['region'].tolist()
reg_arr = np.array(reg)
cort = np.isin(reg_arr, ['SFG', 'PCG', 'HIP'])
young = cort & (ages <= 50)
old = cort & (ages >= 75)
mask_y = young; mask_o = old
ny, no = int(mask_y.sum()), int(mask_o.sum())
log(f"衰老分组(皮层SFG+PCG+HIP): young(n={ny}, 年龄 {ages[mask_y].min()}-{ages[mask_y].max()}) "
    f"vs old(n={no}, 年龄 {ages[mask_o].min()}-{ages[mask_o].max()})；丢弃过渡区(51-74)与EC")

# 5. 计算每条边的 Fisher-z Δr (old - young)
def edge_z(E, maskA, maskB):
    A = E[maskA]; B = E[maskB]
    nA, nB = A.shape[0], B.shape[0]
    cA = A - A.mean(0); cB = B - B.mean(0)
    sA = np.sqrt((cA**2).sum(0) / (nA - 1)); sB = np.sqrt((cB**2).sum(0) / (nB - 1))
    numA = (cA[:, ei] * cA[:, ej]).sum(0)
    numB = (cB[:, ei] * cB[:, ej]).sum(0)
    rA = numA / ((nA - 1) * sA[ei] * sA[ej])
    rB = numB / ((nB - 1) * sB[ei] * sB[ej])
    rA = np.clip(rA, -0.9999, 0.9999); rB = np.clip(rB, -0.9999, 0.9999)
    zA = np.arctanh(rA); zB = np.arctanh(rB)
    dz = zB - zA
    var = 1.0 / (nA - 3) + 1.0 / (nB - 3)
    return dz / np.sqrt(var)

Z_age = edge_z(E, mask_y, mask_o)
absZ = np.abs(Z_age)
mean_absZ = float(absZ.mean())
frac2 = float((absZ > 2).mean())
frac3 = float((absZ > 3).mean())
null_mu = np.sqrt(2.0 / np.pi)            # N(0,1) 下 mean|Z|
null_se = null_mu / np.sqrt(M)
zscore = (mean_absZ - null_mu) / null_se
log()
log("--- (a) 分布右移 vs 零模型 N(0,1) ---")
log(f"  mean|Z| = {mean_absZ:.4f}  (零模型期望 {null_mu:.4f}, SE={null_se:.5f})")
log(f"  Z-score vs 零模型 = {zscore:.1f}  => {'显著右移' if zscore>5 else '未右移'}")
log(f"  frac|Z|>2 = {frac2*100:.2f}%  (零模型 4.55%)")
log(f"  frac|Z|>3 = {frac3*100:.2f}%  (零模型 0.27%)")
log(f"  [参照] AD 发现 mean|Z|=1.748, frac|Z|>2≈35% (n大、功效高)")
log(f"  [补算] genomic-control λ = {np.median(Z_age**2)/0.4549:.3f}  (median(Z^2)/0.4549)")
log(f"  [补算] sample sizes: n_young={ny}, n_old={no}  (edge_z 内用 n-3)")

# 6. 基因集富集（衰老显著边 |Z|>2 的端点基因 vs KEGG/GWAS，度匹配置换）
log()
log("--- (b) 基因集富集（衰老显著边 |Z|>2）vs 度匹配零模型 ---")
def load_jansen(xlsx):
    wb = openpyxl.load_workbook(xlsx, read_only=True)
    ws = wb['Table S13']; gs = set()
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i < 4: continue
        g = row[1]
        if g and str(g).strip(): gs.add(str(g).strip().upper())
    return gs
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

all_genes = set(gene_idx.keys())
refs = {
    "Jansen GWAS (germline)": JANSEN & all_genes,
    "KEGG AD pathway": KEGG & all_genes,
}
# 衰老显著边
hit = absZ > 2
hit_edges = [(ei[k], ej[k]) for k in np.where(hit)[0]]
n_hit = len(hit_edges)
hit_genes = set()
for a, b in hit_edges:
    hit_genes.add(genes[a]); hit_genes.add(genes[b])
log(f"  衰老显著边(|Z|>2): {n_hit:,} / {M:,} = {100*n_hit/M:.2f}%")
# 度匹配置换
rng = np.random.default_rng(20260731)
n_perm = 5000
perm_overlap = {name: np.empty(n_perm, dtype=np.int64) for name in refs}
for it in range(n_perm):
    idx = rng.choice(M, size=n_hit, replace=False)
    g = set()
    for k in idx:
        g.add(genes[ei[k]]); g.add(genes[ej[k]])
    for name in refs:
        perm_overlap[name][it] = len(g & refs[name])
for name in refs:
    obs = len(hit_genes & refs[name])
    exp = float(perm_overlap[name].mean())
    p = float((perm_overlap[name] >= obs).mean())
    verdict = "ENRICHMENT" if obs > exp * 1.1 else ("DEPLETION" if obs < exp * 0.9 else "at chance")
    log(f"  {name:26} 观测={obs:>4}  度匹配期望={exp:>7.1f}  P(>=观测)={p:.3f}  -> {verdict}")
log(f"  [对称反差] AD 发现里 KEGG 是 DEPLETION(68 vs 120)；若衰老里 KEGG 转 ENRICHMENT，")
log(f"  则说明方法在'真发生重连'处点亮、在'稳定核心'处不亮 —— 即方法有效，AD 的 depletion 是生物学事实而非方法缺陷。")

# 7. 附加：GSE48350 内部 AD(AA) vs Normal(C) 复现（独立队列复现阳性对照）
log()
log("--- (c) 附加：GSE48350 内部 AD(AA) vs Normal(C) 独立复现 ---")
grp = lab['group'].tolist()
grp_arr = np.array(grp)
ad_mask = cort & (grp_arr == 'AD')
no_mask = cort & (grp_arr == 'Normal')
nad, nno = int(ad_mask.sum()), int(no_mask.sum())
if nad >= 5 and nno >= 5:
    Z_ad = edge_z(E, no_mask, ad_mask)   # AD - Normal
    # 我们的 1289 候选边在 GSE48350 AD-vs-Normal 里的 |Z|
    cand = pd.read_csv(os.path.join(BASE, "step09_综合排名与候选筛选", "discovery_bonferroni_full.csv"))
    cand_set = set((r['source'].strip(), r['target'].strip()) for _, r in cand.iterrows()
                  if r['source'].strip() in gene_idx and r['target'].strip() in gene_idx)
    cand_pos = [k for k in range(M) if (genes[ei[k]], genes[ej[k]]) in cand_set]
    if cand_pos:
        cand_absZ = np.abs(Z_ad[cand_pos])
        log(f"  AD组 n={nad}, Normal组 n={nno}")
        log(f"  我们1289候选边在 GSE48350 AD-vs-Normal 的 mean|Z| = {cand_absZ.mean():.3f} "
            f"(全宇宙均值 {np.abs(Z_ad).mean():.3f}) -> {'同向复现信号' if cand_absZ.mean()>np.abs(Z_ad).mean() else '无复现'}")
        log(f"  1289候选中 |Z|>2 的边 = {int((cand_absZ>2).sum())} / {len(cand_pos)}")
    # GSE48350 AD显著边 与 1289候选 的重叠
    ad_sig = set((genes[ei[k]], genes[ej[k]]) for k in np.where(np.abs(Z_ad) > 2)[0])
    overlap = len(ad_sig & cand_set)
    log(f"  GSE48350 AD显著边(|Z|>2, 皮层) = {len(ad_sig)}；与1289候选重叠 = {overlap} "
        f"(超几何期望≈{len(cand_set)*len(ad_sig)/M:.1f})")
else:
    log(f"  AD组样本不足(nAD={nad})，跳过复现分析")

# 写报告
report = os.path.join(BASE, "整改step", "verify_aging_report.txt")
with open(report, 'w', encoding='utf-8') as f:
    f.write("\n".join(OUT))
log()
log(f"[完成] 报告已写入：{report}")
