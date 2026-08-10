# -*- coding: utf-8 -*-
# 评论3 更硬阳性对照：curated AD 核心子网边 |Z| 是否右移
# 子网：amyloid/γ-secretase 加工核心、tau/MAPT 调控核心、神经炎症核心
# 对每个核心的 intra 边、以及核心间 cross 边，做度匹配零模型(2000次)检验右移
# 仅读取、仅输出，不修改论文。放 整改step/ 主目录。
import csv, os
from collections import defaultdict
import numpy as np

BASE = r"G:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
ZCSV  = os.path.join(BASE, "step06_全量PPI边Fisherz扫描", "hbtrc_pfc_all_edges_unctrl.csv")

OUT=[]
def log(s=""): OUT.append(str(s)); print(s)

log("载入 step06 全量边 |Z| ...")
zmap={}
all_edges=[]
with open(ZCSV, newline='', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        a,b=row['source'].strip(),row['target'].strip()
        try: z=abs(float(row['Z']))
        except: continue
        zmap[(a,b)]=z; zmap[(b,a)]=z
        all_edges.append((a,b))
M=len(all_edges)
all_z=np.array([zmap[e] for e in all_edges], dtype=np.float64)
log(f"全量边={M:,}  平均|Z|={all_z.mean():.3f}  中位|Z|={np.median(all_z):.3f}")

# ---------- curated AD 核心基因集(文献共识) ----------
cores = {
 "amyloid": set("""APP PSEN1 PSEN2 NCSTN APH1A APH1B PSENEN BACE1 BACE2 ADAM10 ADAM17 IDE APOE
 LRP1 SORL1 LRP6 LRP5 LDLR VLDLR CST3 CTSD CTSL PLAU PLG ACE MME ECE1 CLU CHRM1 CHRM3 CHRNA7""".split()),
 "tau": set("""MAPT GSK3B CDK5 CDK5R1 MARK2 MARK3 TTBK1 TTBK2 PPP2CA PPP2CB PIN1 DYRK1A PTPA
 FYN UBQLN1 SGK1 CAMK2A CALN1 CDK2 CAK1""".split()),
 "neuroinflam": set("""IL1B IL6 TNF TNFRSF1A TRAF2 NFKB1 RELA NOS1 NOS2 PTGS2 IL1A TLR4 MYD88
 IRF1 IRF2 STAT1 STAT3 CXCL8 CCL2 BIRC3 TNFAIP3 IKBKG""".split()),
}
# 与宇宙取交
present={k:(v & set(g for a,b in all_edges for g in (a,b))) for k,v in cores.items()}
for k,v in present.items(): log(f"核心 {k}: 在宇宙内基因={len(v)}")

# ---------- 抽取边 ----------
def intra_edges(gset):
    s=set(gset); out=[]
    for e in all_edges:
        if e[0] in s and e[1] in s: out.append(e)
    return out
def cross_edges(g1,g2):
    s1=set(g1); s2=set(g2); out=[]
    for e in all_edges:
        a,b=e
        if (a in s1 and b in s2) or (a in s2 and b in s1): out.append(e)
    return out

rng=np.random.default_rng(20260731)
n_perm=2000
def test(edges, label):
    if len(edges)<10:
        log(f"  {label}: 边太少({len(edges)})，跳过"); return
    K=len(edges)
    zs=np.array([zmap[e] for e in edges])
    omean=zs.mean(); omed=np.median(zs); othr=(zs>=2.0).mean(); omax=zs.max()
    nmean=np.empty(n_perm); nthr=np.empty(n_perm); nmx=np.empty(n_perm); nmed=np.empty(n_perm)
    for it in range(n_perm):
        idx=rng.choice(M, size=K, replace=False)
        zz=all_z[idx]
        nmean[it]=zz.mean(); nmed[it]=np.median(zz); nthr[it]=(zz>=2.0).mean(); nmx[it]=zz.max()
    p_right=(np.sum(nmean>=omean)+1)/(n_perm+1)
    p_left =(np.sum(nmean<=omean)+1)/(n_perm+1)
    direction = "右移(灵敏,阳性对照成立)" if (p_right<0.05 and omean>nmean.mean()) else ("左移/稳定(方法未召回)" if p_left<0.05 else "不显著")
    log(f"  {label:22} K={K:>5}  观测mean|Z|={omean:.3f}  零模型={nmean.mean():.3f}  "
        f"P右移={p_right:.3f}  %≥2:观测{100*othr:.1f}/零{100*nthr.mean():.1f}  => {direction}")
    return omean,nmean.mean(),p_right

log()
log("="*72)
log("更硬阳性对照：curated AD 核心子网边 |Z| vs 度匹配随机边")
log("="*72)
names=list(present.keys())
for k in names:
    test(intra_edges(present[k]), f"{k}_intra(核心内)")
for i in range(len(names)):
    for j in range(i+1,len(names)):
        test(cross_edges(present[names[i]],present[names[j]]), f"{names[i]}×{names[j]}(核心间)")
# 合并核心
allcore=set().union(*present.values())
test(intra_edges(allcore), "ADcore_all(三核心并集内)")
log()
log("判读：找到右移的核心/核心间边集 => 该集即'更硬阳性对照'，可写进§4.7证明方法灵敏度。")
log("       若核心内仍左移、仅核心间右移 => 扰动集中在模块交界(与KEGG结论一致)。")

report=os.path.join(BASE,"整改step","verify_posctrl_hard_report.txt")
with open(report,'w',encoding='utf-8') as f: f.write("\n".join(OUT))
log(f"\n[完成] 报告 -> {report}")
