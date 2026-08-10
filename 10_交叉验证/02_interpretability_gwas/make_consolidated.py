# -*- coding: utf-8 -*-
"""专家意见 2/4 条 —— 汇总图数据：1,289 主候选基因 × 4 个参考数据库（遗传/表达层）的交叉。
输出 consolidated_results.csv 供画图；同时打印干净汇总表。
口径与 rerun_twas.py / rerun_1289.py 完全一致（同源文件、同参考集定义）。"""
import csv, os, json
from collections import defaultdict
import openpyxl
import numpy as np

BASE = r"G:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
PPI_EDGE_LIST = os.path.join(BASE, "step03_PPI边宇宙构建", "discovery_edge_list.csv")
BONF_FILE     = os.path.join(BASE, "step09_综合排名与候选筛选", "discovery_bonferroni_full.csv")
TIER1_FILE    = os.path.join(BASE, "论文写作", "Table1_TierS_19_edges.csv")
XLSX          = os.path.join(BASE, "整改step", "02_interpretability_gwas", "Jansen2019_SuppTable.xlsx")

AD_GWAS44 = {
    'APOE','BIN1','CLU','CR1','PICALM','MS4A6A','ABCA7','CD33','PTK2B','SORL1',
    'SLC24A4','INPP5D','MEF2C','NME8','ZCWPW1','CELF1','FERMT2','CASS4','HLA-DRB1',
    'TREM2','PLD3','RIN3','DSG2','ADAM10','ACE','SCARB2','APH1B','CD2AP','AKAP9',
    'APP','PSEN1','PSEN2','MAPT','TOMM40','GRIN2B','SORCS1','EPHA1','ABI3',
    'PLCG2','TMEM106B','USHBP1','WNT3','TSPAN14','LRP1'
}
def norm(g): return str(g).strip().upper().replace('*','').strip()

def load_jansen(xlsx):
    wb = openpyxl.load_workbook(xlsx, read_only=True); ws = wb['Table S13']
    s=set()
    for i,row in enumerate(ws.iter_rows(values_only=True)):
        if i<4: continue
        g=row[1]
        if g and str(g).strip(): s.add(norm(g))
    return s
def load_twas(xlsx, thr=0.05):
    wb = openpyxl.load_workbook(xlsx, read_only=True); ws = wb['Table S13']
    s=set()
    for i,row in enumerate(ws.iter_rows(values_only=True)):
        if i<4: continue
        g=row[1]; tp=row[19]
        try:
            if 0<float(tp)<thr: s.add(norm(g))
        except (TypeError,ValueError): pass
    return s

JANSEN = load_jansen(XLSX); TWAS = load_twas(XLSX)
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
KEGG_AD = set(g for g in KEGG_AD if g)

# candidate genes
def parse_edge(s):
    for sep in ('–','-','—'):
        if sep in s:
            a,b=s.split(sep,1); return a.strip(),b.strip()
    return s.strip(),None
primary_genes=set(); tier1_genes=set()
with open(BONF_FILE,newline='',encoding='utf-8-sig') as f:
    r=csv.DictReader(f)
    for row in r:
        a,b=row['source'].strip(),row['target'].strip()
        primary_genes.add(a); primary_genes.add(b)
with open(TIER1_FILE,newline='',encoding='utf-8-sig') as f:
    r=csv.reader(f); next(r)
    for row in r:
        if not row or not row[1].strip(): continue
        a,b=parse_edge(row[1])
        if a and b: tier1_genes.add(a); tier1_genes.add(b)

# universe
all_genes=set()
with open(PPI_EDGE_LIST,newline='',encoding='utf-8-sig') as f:
    r=csv.reader(f); next(r)
    for row in r:
        a,b=row[0].strip(),row[1].strip()
        if a and b: all_genes.add(a); all_genes.add(b)
N=len(all_genes)

refs = [
    ('Jansen GWAS\n(germline SNP)', 'genetic', JANSEN),
    ('TWAS\n(expression causal)',  'expression', TWAS),
    ('RNA-seq DEG\n(expression diff)', 'expression', DEG_RNASEQ),
    ('KEGG AD pathway\n(external)', 'pathway', KEGG_AD),
]
refs_in = [(name, layer, s & all_genes) for name, layer, s in refs]

# permutation null for P
np.random.seed(20260731)
def perm_p(obs, n_target, n_cand, n_universe, n_perm=20000):
    # hypergeometric: draw n_cand genes from universe, count overlap with target set (size n_target)
    draws = np.random.hypergeometric(n_target, n_universe-n_target, n_cand, size=n_perm)
    return (np.sum(draws>=obs)+1)/(n_perm+1)

rows=[]
print(f"{'reference (universe)':<28}{'set':>6}{'overlap':>9}{'rate%':>8}{'expect':>8}{'permP':>9}")
for name, layer, s in refs_in:
    sin = len(s)
    ov = len(primary_genes & s)
    rate = 100*ov/len(primary_genes)
    expect = sin/N*len(primary_genes)
    P = perm_p(ov, sin, len(primary_genes), N)
    print(f"{name.replace(chr(10),' '):<28}{sin:>6}{ov:>9}{rate:>8.2f}{expect:>8.1f}{P:>9.3g}")
    rows.append(dict(reference=name.replace('\n',' '), layer=layer, set_size=sin,
                     candidate_overlap=ov, cand_rate=round(rate,3),
                     expected=round(expect,2), perm_p=round(float(P),4)))

# Tier1 overlaps too (for the figure annotation)
print("\nTier1 (32 genes) overlaps:")
t1rows=[]
for name, layer, s in refs_in:
    sin=len(s); ov=len(tier1_genes & s)
    print(f"  {name.replace(chr(10),' '):<26} overlap={ov}  rate={100*ov/len(tier1_genes):.1f}%")
    t1rows.append(dict(reference=name.replace('\n',' '), overlap=ov, rate=round(100*ov/len(tier1_genes),2)))

out_dir = os.path.join(BASE,"整改step","02_interpretability_gwas")
with open(os.path.join(out_dir,"consolidated_results.csv"),"w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f, fieldnames=["reference","layer","set_size","candidate_overlap","cand_rate","expected","perm_p"])
    w.writeheader(); w.writerows(rows)
with open(os.path.join(out_dir,"consolidated_tier1.csv"),"w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f, fieldnames=["reference","overlap","rate"]); w.writeheader(); w.writerows(t1rows)
print(f"\n[OK] wrote consolidated_results.csv ({len(rows)} refs), universe N={N:,}, candidate genes={len(primary_genes):,}")
print(json.dumps(rows, ensure_ascii=False, indent=1))
