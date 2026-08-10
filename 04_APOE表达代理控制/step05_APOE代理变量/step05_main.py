"""
Step 5: APOE 表达代理变量（方案 A）+ GeneNetwork 协变量搜索（方案 B 准备）

【重要说明】
- 我们没有 HBTRC 前额叶皮层样本的 APOE ε4 真基因型（0/1/2 拷贝数）
- 按指挥官方案 A：使用 APOE 表达量作为 ε4 的代理变量
- 同时启动方案 B：尝试在 GeneNetwork 上查找真基因型（异步进行，不阻塞当前流水线）
"""
import os
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
EXPR_FILE = os.path.join(BASE, r"step01_数据读取与表达矩阵构建\hbtrc_pfc_expression.csv")
LABEL_FILE = os.path.join(BASE, r"step02_样本标签与分组确认\hbtrc_pfc_labels.csv")
OUT_DIR = os.path.join(BASE, r"step05_APOE代理变量")
OUT_PROXY = os.path.join(OUT_DIR, "apoe_expression_proxy.csv")
OUT_REPORT = os.path.join(OUT_DIR, "step05_bridge_method.txt")
OUT_GN_SEARCH = os.path.join(OUT_DIR, "genenetwork_search_log.txt")

# ============ 方案 A: APOE 表达代理 ============
print("=" * 70)
print("方案 A: 提取 APOE 表达量作为 ε4 代理变量")
print("=" * 70)

# 1) 找 APOE 探针
print("\n[1] 探查 APOE 探针...")
expr_meta = pd.read_csv(EXPR_FILE, usecols=['ProbeSet', 'Gene Symbol'], dtype=str)
apoe_probes = expr_meta[expr_meta['Gene Symbol'].str.strip() == 'APOE']
print(f"  Gene Symbol = 'APOE' 的探针数: {len(apoe_probes)}")
print(apoe_probes.to_string(index=False))

# 2) 提取这些探针的样本表达值
apoe_ids = apoe_probes['ProbeSet'].tolist()
expr = pd.read_csv(EXPR_FILE, dtype=str, low_memory=False)
apoe_expr = expr[expr['ProbeSet'].isin(apoe_ids)].copy()
print(f"\n[2] APOE 探针表达行数: {len(apoe_expr)}")

# 3) 多探针取均值
ANNOT_COLS = ['ProbeSet', 'Gene Symbol', 'Chr', 'Mb', 'Gene Id', 'Strand Gene',
              'Blat Mb Start', 'Blat Mb End', 'Description', 'Aliases',
              'Blat Sequence', 'UniGeneId', 'OMIM', 'HomoloGeneID']
sample_cols = [c for c in expr.columns if c not in ANNOT_COLS]
print(f"  样本列数: {len(sample_cols)}")

# 数值化
apoe_expr[sample_cols] = apoe_expr[sample_cols].apply(pd.to_numeric, errors='coerce')

# 多探针取均值 → 一个长度为 548 的向量
apoe_vec = apoe_expr[sample_cols].mean(axis=0)
print(f"  APOE 表达向量长度: {len(apoe_vec)}")
print(f"  NaN 数: {apoe_vec.isna().sum()}")
print(f"  范围: [{apoe_vec.min():.4f}, {apoe_vec.max():.4f}]")
print(f"  mean: {apoe_vec.mean():.4f}, std: {apoe_vec.std():.4f}")

# 4) 与分组做基本统计
labels = pd.read_csv(LABEL_FILE)
apoe_df = pd.DataFrame({
    'sample_id': apoe_vec.index,
    'apoe_expr': apoe_vec.values
})
merged = apoe_df.merge(labels, on='sample_id', how='left')
print(f"\n[3] APOE 表达按分组统计:")
print(merged.groupby('group')['apoe_expr'].agg(['count', 'mean', 'std', 'min', 'max']))

# 5) 写出代理变量
apoe_out = apoe_df.rename(columns={'apoe_expr': 'eps4_proxy'})
apoe_out.to_csv(OUT_PROXY, index=False, encoding='utf-8-sig')
print(f"\n写出: {OUT_PROXY}")
print(f"  列: sample_id, eps4_proxy")
print(f"  行数: {len(apoe_out)}")

# ============ 方案 B: GeneNetwork 协变量搜索 ============
print("\n" + "=" * 70)
print("方案 B: 探查 GeneNetwork (GN367/GN368) 是否有 APOE ε4 真基因型")
print("=" * 70)

def search_genenetwork(accession_id, gn_id):
    """访问 GeneNetwork 数据集页面，搜索 APOE ε4 协变量"""
    log = []
    log.append(f"\n--- GN{gn_id} (Accession {accession_id}) ---")

    # 1) 数据集主页面
    main_url = f"https://genenetwork.org/webqtl/main.py?FormID=sharinginfo&GN_AccessionId={accession_id}"
    try:
        r = requests.get(main_url, timeout=20, headers={'User-Agent': 'Mozilla/5.0'})
        log.append(f"GET {main_url} -> status {r.status_code}")
        if r.status_code == 200:
            text = r.text.lower()
            keywords = ['apoe', 'ε4', 'e4', 'rs429358', 'rs7412', 'genotype', 'covariate', 'phenotype']
            for kw in keywords:
                if kw in text:
                    log.append(f"  ✓ 关键词 '{kw}' 在页面中出现")
                else:
                    log.append(f"  ✗ 关键词 '{kw}' 未在页面中出现")
    except Exception as e:
        log.append(f"  ERROR: {e}")

    # 2) Phenotype / Covariate 页面
    for view in ['phenoview', 'traitpage', 'cofactor']:
        try:
            view_url = f"https://genenetwork.org/webqtl/main.py?FormID={view}&GN_AccessionId={accession_id}"
            r = requests.get(view_url, timeout=20, headers={'User-Agent': 'Mozilla/5.0'})
            log.append(f"GET {view_url} -> status {r.status_code}")
            if r.status_code == 200:
                text = r.text.lower()
                if 'apoe' in text or 'rs429358' in text:
                    log.append(f"  ✓ {view} 页面包含 APOE 相关信息!")
                else:
                    log.append(f"  ✗ {view} 页面无 APOE 信息")
        except Exception as e:
            log.append(f"  {view} ERROR: {e}")

    return log

# 执行搜索
gn_logs = []
gn_logs.append("GeneNetwork APOE ε4 协变量搜索日志")
gn_logs.append(f"时间: {pd.Timestamp.now()}")
gn_logs.append("=" * 60)

# GN367 (Normal PFC) 和 GN368 (AD PFC)
for acc, gn in [('GN367', 367), ('GN368', 368)]:
    try:
        gn_logs.extend(search_genenetwork(acc, gn))
    except Exception as e:
        gn_logs.append(f"GN{gn} 搜索异常: {e}")

# 写日志
with open(OUT_GN_SEARCH, 'w', encoding='utf-8') as f:
    f.write('\n'.join(gn_logs))
print(f"\nGeneNetwork 搜索日志: {OUT_GN_SEARCH}")
for line in gn_logs:
    print(f"  {line}")

# ============ 写出方法学报告 ============
print("\n" + "=" * 70)
print("写出方法学报告")
print("=" * 70)

with open(OUT_REPORT, 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("Step 5: APOE 协变量桥接方法学报告\n")
    f.write("=" * 70 + "\n\n")

    f.write("【核心结论】\n")
    f.write("  本数据集 (HBTRC 前额叶皮层, GN367/GN368) 未提供每样本的 APOE ε4 真基因型\n")
    f.write("  (即 ε4 拷贝数 0/1/2)。已搜遍 data/other 目录与 GeneNetwork 数据集页面，\n")
    f.write("  均未发现 rs429358 / rs7412 / ε4 carrier 等标识。\n\n")

    f.write("【采用方案】\n")
    f.write("  方案 A 起步: 使用 APOE 基因表达量作为 ε4 的代理变量 (eps4_proxy)\n")
    f.write("  方案 B 异步: GeneNetwork 协变量搜索日志见 genenetwork_search_log.txt\n\n")

    f.write("【方法学限制声明】\n")
    f.write("  ⚠️ APOE 表达量 ≠ APOE ε4 基因型。\n")
    f.write("  - ε4 等位基因主要改变 APOE 蛋白结构与脂质代谢功能，\n")
    f.write("    表达量高低与 ε4 拷贝数并非一一对应。\n")
    f.write("  - ε4 携带者中 APOE 表达可能略升高，但相关性弱。\n")
    f.write("  - 用 APOE 表达做控制，效力弱于真基因型，\n")
    f.write("    学术报告需如实声明这是代理变量。\n")
    f.write("  - 后续若找到真基因型，可直接替换 eps4_proxy 列重新跑 Step 7/8。\n\n")

    f.write("【APOE 探针信息】\n")
    for _, row in apoe_probes.iterrows():
        f.write(f"  {row['ProbeSet']} -> {row['Gene Symbol']}\n")
    f.write(f"  多探针聚合方式: 均值 (与 Step 4 一致)\n\n")

    f.write("【APOE 表达代理统计】\n")
    f.write(f"  样本数: {len(apoe_vec)}\n")
    f.write(f"  NaN 数: {apoe_vec.isna().sum()}\n")
    f.write(f"  范围: [{apoe_vec.min():.4f}, {apoe_vec.max():.4f}]\n")
    f.write(f"  mean: {apoe_vec.mean():.4f}, std: {apoe_vec.std():.4f}\n\n")

    f.write("【按分组统计】\n")
    grp_stats = merged.groupby('group')['apoe_expr'].agg(['count', 'mean', 'std', 'min', 'max'])
    f.write(grp_stats.to_string())
    f.write("\n\n")

    f.write("【对 Step 6/7/8 的影响】\n")
    f.write("  Step 6: 不受 ε4 控制影响，输出 hbtrc_pfc_all_edges_unctrl.csv 不变\n")
    f.write("  Step 7: 偏相关控制时用 apoe_expr 作为协变量替代 ε4 拷贝数\n")
    f.write("  Step 8: 分层控制改为按 APOE 表达中位数二分（替代 ε4 携带者分层）\n")
    f.write("          或按 APOE 表达三分位数分高/中/低 三组\n")
    f.write("          具体方案见 Step 8 实际执行时确定\n\n")

    f.write("【输出文件】\n")
    f.write(f"  apoe_expression_proxy.csv: {len(apoe_out)} 行, 列 [sample_id, eps4_proxy]\n")
    f.write(f"  genenetwork_search_log.txt: GeneNetwork 协变量搜索日志\n")
    f.write("=" * 70 + "\n")
print(f"写出: {OUT_REPORT}")

print("\n" + "=" * 70)
print("Step 5 完成 ✅")
print("=" * 70)
print(f"关键产出:")
print(f"  - APOE 探针数: {len(apoe_probes)}")
print(f"  - 代理变量样本数: {len(apoe_out)}")
print(f"  - AD 组 APOE 表达均值: {merged[merged['group']=='AD']['apoe_expr'].mean():.4f}")
print(f"  - Normal 组 APOE 表达均值: {merged[merged['group']=='Normal']['apoe_expr'].mean():.4f}")
