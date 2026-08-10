# -*- coding: utf-8 -*-
"""
专家意见 2/4 条 —— 汇总图：1,289 主候选基因 × 4 个参考数据库的交叉验证。
包含两层 P 值：超几何（经典） + 度匹配 edge-level 置换（稳健，控制 PPI hub 偏倚）。
图：两组 (1,289 + Tier1) 各 4 交集的 Cleveland dot + 点缀棒图。
"""

import csv, os
from collections import defaultdict
import openpyxl
import numpy as np

BASE = r"G:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
PPI_EDGE_LIST = os.path.join(BASE, "step03_PPI边宇宙构建", "discovery_edge_list.csv")
BONF_FILE     = os.path.join(BASE, "step09_综合排名与候选筛选", "discovery_bonferroni_full.csv")
TIER1_FILE    = os.path.join(BASE, "论文写作", "Table1_TierS_19_edges.csv")
XLSX          = os.path.join(BASE, "整改step", "02_interpretability_gwas", "Jansen2019_SuppTable.xlsx")

def norm(g): return str(g).strip().upper().replace('*','').strip()

def load_jansen(xlsx):
    wb = openpyxl.load_workbook(xlsx, read_only=True)
    ws = wb['Table S13']
    s = set()
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i < 4:
            continue
        g = row[1]
        if g and str(g).strip():
            s.add(norm(g))
    return s

def load_twas(xlsx, thr=0.05):
    wb = openpyxl.load_workbook(xlsx, read_only=True)
    ws = wb['Table S13']
    s = set()
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i < 4:
            continue
        g = row[1]
        tp = row[19]
        try:
            if 0 < float(tp) < thr:
                s.add(norm(g))
        except (TypeError, ValueError):
            pass
    return s

JANSEN = load_jansen(XLSX); TWAS = load_twas(XLSX)
DEG_RAW = set("""DCAF12 PLPP1 IGF1R WDR1 HADH MED1 SPECC1L RSU1 DCAF1 ZMPSTE24 UBAP1 DDX58
SIK2 FANCE MCMBP CBX5 LRRC39 CCDC102B DMAC1 MRPS25 TAF1D CHCHD7 ZNF23 PDCD6 ITPA LETMD1
AMY2B SMIM10L1 PARL ELP2 AZIN2 CNPY2 MDP1 ANAPC4 SFPQ TUBGCP2 RBM45 CDK5RAP1 SNRNP40 RNF34 GTF2H5""".split())
DEG_RNASEQ = {norm(g) for g in DEG_RAW} | set()

KEGG_RAW = set("""AKT3 FRAT1 CASP12 PPIF ADAM10 CDK5 PSMD14 APC2 RTN3 TUBA1B TUBB3 TUBB4A TUBB4B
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
KEGG_AD = set(g for g in KEGG_RAW if g)
# ---- load PPI universe + adj ----
adj = defaultdict(set)
all_genes = set()
uni_edges = []
with open(PPI_EDGE_LIST, newline='', encoding='utf-8-sig') as f:
    r = csv.reader(f); next(r)
    for row in r:
        a, b = row[0].strip(), row[1].strip()
        if not a or not b: continue
        adj[a].add(b); adj[b].add(a)
        all_genes.add(a); all_genes.add(b)
        uni_edges.append((a, b))
gene_list = sorted(all_genes)
g2i = {g: i for i, g in enumerate(gene_list)}
N_UNIV = len(gene_list)
uni_arr = np.array([[g2i[a], g2i[b]] for a, b in uni_edges], dtype=np.int32)
M_UNIV = uni_arr.shape[0]

# ---- candidate sets ----
def parse_edge(s):
    for sep in ('–','-','—'):
        if sep in s:
            a,b=s.split(sep,1); return a.strip(),b.strip()
    return s.strip(),None

primary_genes = set()
primary_edges = []
with open(BONF_FILE, newline='', encoding='utf-8-sig') as f:
    r = csv.DictReader(f)
    for row in r:
        a, b = row['source'].strip(), row['target'].strip()
        primary_genes.add(a); primary_genes.add(b)
        primary_edges.append((a, b))
N_PRIM = len(primary_edges)

tier1_genes = set()
tier1_edges = []
with open(TIER1_FILE, newline='', encoding='utf-8-sig') as f:
    r = csv.reader(f); next(r)
    for row in r:
        if not row or not row[1].strip(): continue
        a, b = parse_edge(row[1])
        if a and b:
            tier1_genes.add(a); tier1_genes.add(b)
            tier1_edges.append((a, b))
N_T1 = len(tier1_edges)

# ---- reference sets ---- (TWAS removed per user request)
refs = [
    ('Jansen GWAS\n(germline)',  'genetic',     JANSEN),
    ('RNA-seq DEG\n(expr. diff)','expression',  DEG_RNASEQ),
    ('KEGG AD\npathway',        'pathway',     KEGG_AD),
]
ref_info = []
for name, layer, s in refs:
    sin = s & all_genes
    ref_info.append((name, layer, sin))

# ---- edge-level degree-matched permutation P ----
rng = np.random.default_rng(20260731)

def edge_perm_p(eidx, gene_bool, n_perm=5000):
    """Edge-level degree-matched permutation: sample edges from PPI universe,
    get union of endpoint genes, count overlap with reference gene_bool."""
    n_edges = eidx.shape[0]
    obs_genes = np.unique(eidx.ravel())
    obs = int(gene_bool[obs_genes].sum())
    null = np.empty(n_perm, dtype=np.int32)
    for t in range(n_perm):
        samp_idx = rng.choice(M_UNIV, n_edges, replace=False)
        samp_genes = np.unique(uni_arr[samp_idx].ravel())
        null[t] = int(gene_bool[samp_genes].sum())
    P = (np.sum(null >= obs) + 1) / (n_perm + 1)
    return obs, P, null

def hypergeom_p(obs, n_target, n_cand, n_univ, n_perm=5000):
    draws = rng.hypergeometric(n_target, n_univ - n_target, n_cand, size=n_perm)
    P = (np.sum(draws >= obs) + 1) / (n_perm + 1)
    return P

# Pre-compute bool arrays for reference genes
ref_bools = []
for name, layer, s in ref_info:
    b = np.zeros(N_UNIV, bool)
    for g in s:
        if g in g2i: b[g2i[g]] = True
    ref_bools.append(b)

# Compute edge indices
prim_eidx = np.array([[g2i[a], g2i[b]] for a, b in primary_edges if a in g2i and b in g2i], dtype=np.int32)
t1_eidx   = np.array([[g2i[a], g2i[b]] for a, b in tier1_edges   if a in g2i and b in g2i], dtype=np.int32)

# Compute overlaps and P values for 1,289
rows_prim = []
for (name, layer, s), rb in zip(ref_info, ref_bools):
    sin = len(s)
    ov = len(primary_genes & s)
    rate = 100 * ov / len(primary_genes)
    expect_hyper = sin / N_UNIV * len(primary_genes)
    P_hyper = hypergeom_p(ov, sin, len(primary_genes), N_UNIV)
    obs_edge, P_edge, _ = edge_perm_p(prim_eidx, rb)
    rows_prim.append(dict(name=name.replace('\n',' '), layer=layer, set_size=sin,
                           overlap=ov, rate=round(rate,3), expect=round(expect_hyper,2),
                           p_hyper=round(float(P_hyper),4),
                           obs_edge=int(obs_edge), p_edge=round(float(P_edge),4),
                           cand_genes=len(primary_genes)))

# Tier 1
rows_t1 = []
for (name, layer, s), rb in zip(ref_info, ref_bools):
    sin, ov = len(s), len(tier1_genes & s)
    rate = 100 * ov / len(tier1_genes) if tier1_genes else 0
    obs_edge, P_edge, _ = edge_perm_p(t1_eidx, rb)
    rows_t1.append(dict(name=name.replace('\n',' '), layer=layer, set_size=sin,
                         overlap=ov, rate=round(rate,2),
                         obs_edge=int(obs_edge), p_edge=round(float(P_edge),4),
                         cand_genes=len(tier1_genes)))

# ---- print summary ----
print("="*80)
print("1,289 主候选集 × 4 参考数据库")
print(f"  宇宙: {N_UNIV:,} 基因 / {M_UNIV:,} 边  |  候选: {N_PRIM:,} 边 / {len(primary_genes):,} 基因  |  Tier1: {N_T1} 边 / {len(tier1_genes)} 基因")
print("="*80)
print(f"{'database':<24}{'|size':>5}{'|overlap':>8}{'|rate%':>7}{'|expect':>7}{'|P_hyper':>9}{'|P_edge':>9}")
for r in rows_prim:
    print(f"{r['name']:<24}|{r['set_size']:>5}|{r['overlap']:>8}|{r['rate']:>7.2f}|{r['expect']:>7.1f}|{r['p_hyper']:>9.1e}|{r['p_edge']:>9.3g}")
print("\nTier 1:")
for r in rows_t1:
    print(f"{r['name']:<24}|{r['set_size']:>5}|{r['overlap']:>8}|{r['rate']:>7.2f}|{'':>7}|{'':>9}|{r['p_edge']:>9.3g}")

# ---- Save CSVs ----
out_dir = os.path.join(BASE, "整改step", "02_interpretability_gwas")
with open(os.path.join(out_dir, "consolidated_bothp.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["name","layer","set_size","overlap","rate","expect","p_hyper","obs_edge","p_edge","cand_genes"])
    w.writeheader(); w.writerows(rows_prim)
print("\n[OK] CSVs written.")

# ============================================================
# FIGURE GENERATION — single panel, 3 databases (no TWAS), 1,289 candidate only
# ============================================================
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as ticker

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.15,
})

# Colors per layer
layer_color = {'genetic': '#3A7CA5', 'expression': '#D96A3E', 'pathway': '#7EBD42'}
layer_light = {'genetic': '#C5E0F0', 'expression': '#F5D6C4', 'pathway': '#D6F0C7'}

fig, ax = plt.subplots(1, 1, figsize=(7, 3.8))

# ---- Single panel: 1,289 candidate ----
names_short = ['Jansen GWAS\n(germline)', 'RNA-seq DEG\n(expression)', 'KEGG AD\npathway']
n_refs = len(rows_prim)
y_pos = [(n_refs - i - 0.5) for i in range(n_refs)]
colors = [layer_color[r['layer']] for r in rows_prim]

for i, r in enumerate(rows_prim):
    y = y_pos[i]
    c = colors[i]
    obs, exp = r['overlap'], r['expect']
    max_val = max(obs, exp) + 5
    # expected bar (light outline)
    ax.barh(y, exp, height=0.45, color='none', edgecolor=c, linewidth=1.5, linestyle='--', alpha=0.6, zorder=1)
    # observed bar (filled)
    ax.barh(y, obs, height=0.35, color=c, alpha=0.85, zorder=2)
    # P annotation
    p_edge = r['p_edge']
    if p_edge < 0.001: ps = f"P={p_edge:.1e}"
    elif p_edge < 0.05: ps = f"P={p_edge:.3f}*"
    else: ps = f"P={p_edge:.2f}"
    ax.text(max_val * 0.95, y, ps, ha='right', va='center', fontsize=8, fontstyle='italic', color='#555555')

ax.set_yticks(y_pos)
ax.set_yticklabels(names_short, fontsize=9)
ax.set_xlabel('Gene overlap count', fontsize=10)
ax.set_title('Candidate genes (n=1,291) vs. independent AD gene sets', fontsize=11, fontweight='bold')
ax.legend([plt.Rectangle((0,0),1,1,fc=colors[0],alpha=0.85),
            plt.Rectangle((0,0),1,1,fc='none',ec='gray',ls='--',lw=1.5)],
           ['Observed', 'Expected (hypergeom.)'], loc='lower right', fontsize=8,
           framealpha=0.9, edgecolor='#cccccc')
ax.set_xlim(0, max(max(r['overlap'], r['expect'])+5 for r in rows_prim) * 1.15)
ax.spines[['top','right']].set_visible(False)
ax.grid(axis='x', alpha=0.25, lw=0.5)

# ---- footnote ----
fig.text(0.5, -0.03,
    'Solid bars = observed gene overlap; dashed outline = hypergeometric expected.\n'
    'P values from edge-level degree-matched permutation (5,000 iterations), controlling for PPI hub bias.\n'
    'Reference sets: Jansen 2019 (Nature Genetics) FUMA-mapped AD risk genes; '
    'RNA-seq DEG from PMC11881636 temporal lobe meta-analysis (Table 4);\nKEGG hsa05010 Alzheimer\'s disease pathway. '
    'Note: KEGG hypergeometric P=2e-4 (apparent enrichment), but degree-matched P=1.0 -- enrichment driven by shared PPI hubs.',
    ha='center', fontsize=6.5, color='#666666', linespacing=1.4, transform=fig.transFigure)

plt.tight_layout(rect=[0, 0.08, 1, 0.98])
fig_path = os.path.join(out_dir, "fig_genetic_interpretability.png")
pdf_path = os.path.join(out_dir, "fig_genetic_interpretability.pdf")
fig.savefig(fig_path, dpi=300)
fig.savefig(pdf_path, dpi=300)
print(f"\n[OK] Figure saved: {fig_path}")
print(f"[OK] Figure saved: {pdf_path}")
plt.close(fig)
