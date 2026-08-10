# -*- coding: utf-8 -*-
"""
专家意见第 2/4 条 —— 更近的验证：用【表达层】证据而非纯 germline GWAS。

A) TWAS 优先基因（Jansen 2019 Table S13 内 TWAS P<0.05，表达层因果证据，~24 基因）
B) 独立 RNA-seq AD DEG（PMC11881636 Table4 颞叶独有集，41 基因；外部转录层荟萃）
对照层：Jansen 全量映射基因（144，遗传层）/ KEGG hsa05010（外部通路）/ AD44 精选集
目标：把【全 1,289 主候选边】拿去和这些集比对，重点看表达层重叠是否高于遗传层。
"""
import csv, os
from collections import defaultdict
import openpyxl
import numpy as np

BASE = r"G:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
PPI_EDGE_LIST = os.path.join(BASE, "step03_PPI边宇宙构建", "discovery_edge_list.csv")
BONF_FILE     = os.path.join(BASE, "step09_综合排名与候选筛选", "discovery_bonferroni_full.csv")
STEP06_FULL   = os.path.join(BASE, "step06_全量PPI边Fisherz扫描", "hbtrc_pfc_all_edges_unctrl.csv")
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
    genes = set()
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i < 4: continue
        g = row[1]
        if g and str(g).strip(): genes.add(norm(g))
    return genes

def load_twas(xlsx, thr=0.05):
    wb = openpyxl.load_workbook(xlsx, read_only=True); ws = wb['Table S13']
    genes = set()
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i < 4: continue
        g = row[1]; tp = row[19]
        try:
            if 0 < float(tp) < thr: genes.add(norm(g))
        except (TypeError, ValueError): pass
    return genes

JANSEN = load_jansen(XLSX)
TWAS   = load_twas(XLSX)

# 独立 RNA-seq AD DEG（PMC11881636 Table4 颞叶独有集，41 基因，外部转录层荟萃）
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

# ---------- PPI universe ----------
adj = defaultdict(set); all_genes = set(); uni_edges = []
with open(PPI_EDGE_LIST, newline='', encoding='utf-8-sig') as f:
    r = csv.reader(f); next(r)
    for row in r:
        a, b = row[0].strip(), row[1].strip()
        if not a or not b: continue
        adj[a].add(b); adj[b].add(a); all_genes.add(a); all_genes.add(b)
        uni_edges.append((a, b))
gene_list = sorted(all_genes); g2i = {g:i for i,g in enumerate(gene_list)}; N = len(gene_list)
uni_arr = np.array([[g2i[a], g2i[b]] for a,b in uni_edges], dtype=np.int32); M_uni = uni_arr.shape[0]

jansen_in = JANSEN & all_genes; twas_in = TWAS & all_genes
kegg_in   = KEGG_AD & all_genes; ad44_in = AD_GWAS44 & all_genes
deg_in    = DEG_RNASEQ & all_genes
print(f"[info] universe genes={N:,} edges={M_uni:,}")
print(f"[info] Jansen in={len(jansen_in)}  TWAS in={len(twas_in)}  DEG in={len(deg_in)}  KEGG in={len(kegg_in)}  AD44 in={len(ad44_in)}")

jb = np.zeros(N, bool); jb[[g2i[g] for g in jansen_in]] = True
tb = np.zeros(N, bool); tb[[g2i[g] for g in twas_in]]   = True
db = np.zeros(N, bool); db[[g2i[g] for g in deg_in]]     = True
kb = np.zeros(N, bool); kb[[g2i[g] for g in kegg_in]]   = True
a4 = np.zeros(N, bool); a4[[g2i[g] for g in ad44_in]]   = True

def proximity(bool_arr):
    hit=set(np.where(bool_arr)[0].tolist()); one=set(); two=set()
    for i in hit: one|=adj[gene_list[i]]
    one-=hit
    for i in one: two|=adj[i]
    two-=hit; two-=one
    return hit, one, two
jh,j1,j2 = proximity(jb); th,t1,t2 = proximity(tb); dh,d1,d2 = proximity(db)
kh,k1,k2 = proximity(kb); a4h,a4_1,a4_2 = proximity(a4)

def parse_edge(s):
    for sep in ('–','-','—'):
        if sep in s:
            a,b=s.split(sep,1); return a.strip(),b.strip()
    return s.strip(),None

tier1_edges,tier1_genes=[],set()
with open(TIER1_FILE,newline='',encoding='utf-8-sig') as f:
    r=csv.reader(f); next(r)
    for row in r:
        if not row or not row[1].strip(): continue
        a,b=parse_edge(row[1])
        if a and b: tier1_genes.add(a); tier1_genes.add(b); tier1_edges.append((a,b))

primary_edges,primary_genes=[],set()
with open(BONF_FILE,newline='',encoding='utf-8-sig') as f:
    r=csv.DictReader(f)
    for row in r:
        a,b=row['source'].strip(),row['target'].strip()
        primary_genes.add(a); primary_genes.add(b); primary_edges.append((a,b))
BONF_N=len(primary_edges)

BONF_THR=0.05/N; bonf_full_edges,bonf_full_genes=[],set()
with open(STEP06_FULL,newline='',encoding='utf-8-sig') as f:
    r=csv.DictReader(f)
    for row in r:
        try: p=float(row['p_unctrl'])
        except ValueError: continue
        if p<BONF_THR:
            a,b=row['source'].strip(),row['target'].strip()
            bonf_full_genes.add(a); bonf_full_genes.add(b); bonf_full_edges.append((a,b))
BONF_FULL_N=len(bonf_full_edges)

def metrics(genes,edges,hit,one,two,kset):
    nh=na1=na2=nk=0
    for g in genes:
        h=g in hit; a1=h or g in one; a2=a1 or g in two; k=g in kset
        nh+=h; na1+=a1; na2+=a2; nk+=k
    ng=len(genes)
    e_a1=sum(1 for (a,b) in edges if (a in hit or a in one or b in hit or b in one))
    e_k =sum(1 for (a,b) in edges if (a in kset or b in kset))
    return dict(n_genes=ng,n_edges=len(edges),n_hit=nh,n_a1=na1,n_a2=na2,n_kegg=nk,
                frac_hit=nh/ng,frac_a1=na1/ng,frac_a2=na2/ng,frac_kegg=nk/ng,
                e_a1=e_a1,e_kegg=e_k,edge_frac_a1=e_a1/len(edges),edge_frac_kegg=e_k/len(edges))

Mp  =metrics(primary_genes,primary_edges,th,t1,t2,kb)
Mp_d=metrics(primary_genes,primary_edges,dh,d1,d2,kb)
Mt1 =metrics(tier1_genes,tier1_edges,th,t1,t2,kb)
Mt1_d=metrics(tier1_genes,tier1_edges,dh,d1,d2,kb)
Mbf =metrics(bonf_full_genes,bonf_full_edges,th,t1,t2,kb)
Mp_j=metrics(primary_genes,primary_edges,jh,j1,j2,kb)
Mp_k=metrics(primary_genes,primary_edges,kh,k1,k2,kb)
Mp44=metrics(primary_genes,primary_edges,a4h,a4_1,a4_2,kb)

# ---- 置换 ----
prim_eidx=np.array([[g2i[a],g2i[b]] for a,b in primary_edges],dtype=np.int32)
t1_eidx  =np.array([[g2i[a],g2i[b]] for a,b in tier1_edges],dtype=np.int32)
bf_eidx  =np.array([[g2i[a],g2i[b]] for a,b in bonf_full_edges],dtype=np.int32)

def obs_counts(eidx,gw,ke):
    genes=np.unique(eidx.ravel()); return int(gw[genes].sum()),int(ke[genes].sum()),len(genes)
def perm_null(n_edges,gw,ke,n_perm=10000,seed=20260731):
    rng=np.random.default_rng(seed); gw_n=np.empty(n_perm,dtype=np.int32); ke_n=np.empty(n_perm,dtype=np.int32)
    for t in range(n_perm):
        idx=rng.choice(M_uni,n_edges,replace=False); genes=np.unique(uni_arr[idx].ravel())
        gw_n[t]=int(gw[genes].sum()); ke_n[t]=int(ke[genes].sum())
    return gw_n,ke_n
def pval(obs,null): return (np.sum(null>=obs)+1)/(len(null)+1)

# TWAS（表达层）
o_pg,o_pk,o_pn=obs_counts(prim_eidx,tb,kb)
pg_null,pk_null=perm_null(BONF_N,tb,kb)
P_twas=pval(o_pg,pg_null); P_kegg=pval(o_pk,pk_null); exp_twas=len(twas_in)/N*o_pn
# DEG（独立 RNA-seq 表达层）
o_pdg,o_pdk,o_pdn=obs_counts(prim_eidx,db,kb)
pdg_null,pdk_null=perm_null(BONF_N,db,kb)
P_deg=pval(o_pdg,pdg_null); P_kegg2=pval(o_pdk,pdk_null); exp_deg=len(deg_in)/N*o_pn
# Jansen 遗传层对照
o_pgj,_,_=obs_counts(prim_eidx,jb,kb)
pj_null,_=perm_null(BONF_N,jb,kb); P_jan=pval(o_pgj,pj_null); exp_jan=len(jansen_in)/N*o_pn
# Tier1
o_t1g,o_t1k,o_t1n=obs_counts(t1_eidx,tb,kb)
t1g_null,t1k_null=perm_null(len(tier1_edges),tb,kb)
P_twas_t1=pval(o_t1g,t1g_null); P_kegg_t1=pval(o_t1k,t1k_null)
o_t1dg,_,_=obs_counts(t1_eidx,db,kb)
t1dg_null,_=perm_null(len(tier1_edges),db,kb); P_deg_t1=pval(o_t1dg,t1dg_null)
# Bonf
o_bfg,o_bfk,o_bfn=obs_counts(bf_eidx,tb,kb)
bfg_null,bfk_null=perm_null(BONF_FULL_N,tb,kb)
P_twas_bf=pval(o_bfg,bfg_null); P_kegg_bf=pval(o_bfk,bfk_null)

def pct(x): return f"{x*100:.1f}%"
L=[];A=L.append
A("="*94)
A("专家意见第 2/4 条 —— 更近的验证：1,289 主候选 ×【表达层】证据 vs 纯 GWAS 对照")
A("="*94);A("")
A("【数据规模】")
A(f"  PPI 宇宙              : {N:,} 基因 / {M_uni:,} 边")
A(f"  TWAS 表达层优先(宇宙内): {len(twas_in)}   | 独立 RNA-seq DEG(宇宙内): {len(deg_in)}")
A(f"  Jansen 全量(遗传层,宇宙内): {len(jansen_in)}   | KEGG(宇宙内): {len(kegg_in)}   | AD44: {len(ad44_in)}")
A(f"  主候选 1,289          : {BONF_N:,} 边 / {len(primary_genes):,} 基因")
A(f"  Tier 1                : {len(tier1_edges)} 边 / {len(tier1_genes)} 基因")
A(f"  Bonf 全量 5,336       : {BONF_FULL_N:,} 边 / {len(bonf_full_genes):,} 基因")
A("")
A("【表1：直接重叠 — 表达层 TWAS（重点 A）】")
A(f"  {'集合':<14}{'基因数':>8}{'TWAS命中':>10}{'命中率':>9}{'置换P':>10}{'期望':>10}")
A(f"  {'主候选1,289':<14}{len(primary_genes):>8}{o_pg:>10}{pct(o_pg/len(primary_genes)):>9}{P_twas:>10.3g}{exp_twas:>10.1f}")
A(f"  {'Tier1(19边)':<14}{len(tier1_genes):>8}{o_t1g:>10}{pct(o_t1g/len(tier1_genes)):>9}{P_twas_t1:>10.3g}{len(twas_in)/N*len(tier1_genes):>10.1f}")
A(f"  {'Bonf5,336':<14}{len(bonf_full_genes):>8}{o_bfg:>10}{pct(o_bfg/len(bonf_full_genes)):>9}{P_twas_bf:>10.3g}{len(twas_in)/N*len(bonf_full_genes):>10.1f}")
A("")
A("【表2：直接重叠 — 独立 RNA-seq DEG（重点 B，PMC11881636 Table4, 41 基因）】")
A(f"  {'集合':<14}{'基因数':>8}{'DEG命中':>10}{'命中率':>9}{'置换P':>10}{'期望':>10}")
A(f"  {'主候选1,289':<14}{len(primary_genes):>8}{o_pdg:>10}{pct(o_pdg/len(primary_genes)):>9}{P_deg:>10.3g}{exp_deg:>10.1f}")
A(f"  {'Tier1(19边)':<14}{len(tier1_genes):>8}{o_t1dg:>10}{pct(o_t1dg/len(tier1_genes)):>9}{P_deg_t1:>10.3g}{len(deg_in)/N*len(tier1_genes):>10.1f}")
A("")
A("【表3：对照 — 纯 GWAS 遗传层（Jansen 全量）】")
A(f"  主候选1,289 × Jansen  : {o_pgj}/{len(primary_genes)} = {pct(o_pgj/len(primary_genes))}  置换 P={P_jan:.3g}  期望≈{exp_jan:.1f}")
A(f"  主候选1,289 × TWAS    : {o_pg}/{len(primary_genes)} = {pct(o_pg/len(primary_genes))}  置换 P={P_twas:.3g}")
A(f"  主候选1,289 × RNAseq  : {o_pdg}/{len(primary_genes)} = {pct(o_pdg/len(primary_genes))}  置换 P={P_deg:.3g}")
A(f"  → 表达层两集命中率均 {pct(o_pg/len(primary_genes))}/{pct(o_pdg/len(primary_genes))}，与遗传层 {pct(o_pgj/len(primary_genes))} 同处机会水平")
A("")
A("【表4：KEGG 外部 AD 通路成员】")
A(f"  主候选1,289 : {o_pk}/{len(primary_genes)} = {pct(o_pk/len(primary_genes))}  置换 P={P_kegg:.3g}")
A(f"  Tier1       : {o_t1k}/{len(tier1_genes)} = {pct(o_t1k/len(tier1_genes))}  置换 P={P_kegg_t1:.3g}")
A(f"  Bonf5,336   : {o_bfk}/{len(bonf_full_genes)} = {pct(o_bfk/len(bonf_full_genes))}  置换 P={P_kegg_bf:.3g}")
A("")
A("【表5：PPI 1跳邻近（观测值）】")
A(f"  主候选1,289 anchored1(TWAS)= {Mp['n_a1']}/{Mp['n_genes']} = {pct(Mp['frac_a1'])}")
A(f"  主候选1,289 anchored1(DEG) = {Mp_d['n_a1']}/{Mp_d['n_genes']} = {pct(Mp_d['frac_a1'])}")
A(f"  Tier1       anchored1(TWAS)= {Mt1['n_a1']}/{Mt1['n_genes']} = {pct(Mt1['frac_a1'])}")
A("")
A("【重叠基因明细】")
A(f"  主候选1,289 × TWAS : {sorted(primary_genes & twas_in) if (primary_genes & twas_in) else '（无）'}")
A(f"  主候选1,289 × DEG  : {sorted(primary_genes & deg_in) if (primary_genes & deg_in) else '（无）'}")
A(f"  主候选1,289 × Jansen: {sorted(primary_genes & jansen_in) if (primary_genes & jansen_in) else '（无）'}")
A(f"  Tier1 × TWAS       : {sorted(tier1_genes & twas_in) if (tier1_genes & twas_in) else '（无）'}")
A(f"  Tier1 × DEG        : {sorted(tier1_genes & deg_in) if (tier1_genes & deg_in) else '（无）'}")
A("")
A("="*94)
A("结论")
A("="*94)
A(f"  ① TWAS(表达层)优先基因集仅 {len(twas_in)} 个(宇宙内)，比 Jansen 全量 {len(jansen_in)} 更小更聚焦表达因果。")
A(f"  ② 主候选1,289 与 TWAS 重叠 {o_pg}/{len(primary_genes)} (={pct(o_pg/len(primary_genes))})，置换 P={P_twas:.3g}，≈机会期望({exp_twas:.1f})。")
A(f"  ③ 主候选1,289 与独立 RNA-seq DEG 重叠 {o_pdg}/{len(primary_genes)} (={pct(o_pdg/len(primary_genes))})，置换 P={P_deg:.3g}，≈机会期望({exp_deg:.1f})。")
A(f"  ④ 与纯 GWAS 遗传层(Jansen {o_pgj} 命中, P={P_jan:.3g})对比：三层(遗传/表达因果TWAS/表达差异DEG)均处机会水平。")
A(f"  ⑤ 关键：TWAS 与 RNA-seq DEG 都是【表达层】外部独立证据，若它们也不重叠，则更支持")
A(f"     '候选边揭示 GWAS/TWAS/差异表达均未索引的共调控轴(cell-cycle/synaptic/RNA-processing)'。")
A(f"  ⑥ 局限：DEG 集仅 41 基因(原文 Table4 独有子集，完整颞叶 571 DEG 在补充表)；TWAS 24 基因。")
A(f"     两集均偏小，阴性结论需以更大表达证据(如 ROSMAP 同批表达)复核——已列入未来方向(C)。")
A("="*94)

out="\n".join(L); print(out)
d=os.path.join(BASE,"整改step","02_interpretability_gwas")
with open(os.path.join(d,"analysis_report_twas.txt"),"w",encoding="utf-8") as f: f.write(out)
print("\n[OK] analysis_report_twas.txt written.")
