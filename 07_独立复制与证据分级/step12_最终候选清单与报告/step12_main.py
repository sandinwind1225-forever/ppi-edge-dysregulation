"""
Step 12 (v3.0): 最终候选清单与报告

整合 Step 9（发现集）、Step 11（相关扰动复制）、Step 11.1（诊断 AUC 迁移）
三层证据，产出跨队列一致、独立于 APOE ε4 的分子共表达状态扰动边清单.

输出:
  - 交互区/final_candidate_list.txt
  - 交互区/final_report_draft.md
  - step12_最终候选清单与报告/step12_runtime_report.txt
"""
import os
import time
import numpy as np
import pandas as pd
from scipy import stats

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
STEP_DIR = os.path.join(BASE, "step12_最终候选清单与报告")
INTER_DIR = os.path.join(BASE, "指挥者和执行者交互区")
STEP09_DIR = os.path.join(BASE, "step09_综合排名与候选筛选")
STEP11_DIR = os.path.join(BASE, "step11_验证集聚焦验证")
STEP111_DIR = os.path.join(BASE, "step11_1_验证集诊断AUC评价")

os.makedirs(STEP_DIR, exist_ok=True)
os.makedirs(INTER_DIR, exist_ok=True)

DISC_CSV = os.path.join(STEP09_DIR, "discovery_top_candidates.csv")
VAL_CSV = os.path.join(INTER_DIR, "validation_candidate_results.csv")
AUC_CSV = os.path.join(STEP111_DIR, "step11_1_auc_per_edge.csv")

OUT_LIST = os.path.join(INTER_DIR, "final_candidate_list.txt")
OUT_REPORT = os.path.join(INTER_DIR, "final_report_draft.md")
OUT_RUNTIME = os.path.join(STEP_DIR, "step12_runtime_report.txt")

ALPHA = 0.05
START_TIME = time.time()


def log(msg):
    elapsed = time.time() - START_TIME
    line = f"[{elapsed:7.1f}s] {msg}"
    print(line, flush=True)
    with open(OUT_RUNTIME, 'a', encoding='utf-8') as f:
        f.write(line + "\n")


def holm_adjust(pvals):
    """Holm 逐步校正, 返回与输入等长的 adjusted p 值."""
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    sorted_p = pvals[order]
    adj = np.empty(n)
    prev = 0.0
    for i in range(n):
        # 从最小 p 开始: adj = p_i * (n - i), 并单调不减
        adj_i = sorted_p[i] * (n - i)
        adj_i = max(adj_i, prev)
        adj_i = min(adj_i, 1.0)
        adj[order[i]] = adj_i
        prev = adj_i
    return adj


def classify_direction(disc_r_ad, disc_r_no, val_r_ad, val_r_no):
    """扰动方向分类."""
    disc_delta = disc_r_ad - disc_r_no
    val_delta = val_r_ad - val_r_no
    if np.sign(disc_delta) == np.sign(val_delta):
        if abs(val_r_ad) > abs(val_r_no):
            return "AD 增强"
        else:
            return "AD 减弱"
    else:
        return "符号翻转"


def main():
    with open(OUT_RUNTIME, 'w', encoding='utf-8') as f:
        f.write("Step 12 runtime report\n")
        f.write("=" * 70 + "\n")

    log("Step 12: 最终候选清单与报告")
    log("=" * 70)

    # ---- 加载数据 ----
    log("[1/4] 加载发现集、验证集、AUC 结果...")
    disc = pd.read_csv(DISC_CSV)
    val = pd.read_csv(VAL_CSV)
    auc = pd.read_csv(AUC_CSV)

    log(f"  发现集候选边: {len(disc)}")
    log(f"  验证集结果行: {len(val)}")
    log(f"  AUC 结果行: {len(auc)}")

    # ---- Holm 校正 GSE5281_all p_unctrl ----
    log("\n[2/4] 对 GSE5281_all 做 Holm 校正 (主独立验证)...")
    gse5281 = val[val['dataset'] == 'GSE5281_all'].copy()
    valid_edges = gse5281[gse5281['p_unctrl'].notna()].copy()
    valid_edges['holm_p_unctrl'] = holm_adjust(valid_edges['p_unctrl'].values)
    log(f"  GSE5281_all 有效边: {len(valid_edges)}")
    log(f"  Holm p<0.05 边数: {(valid_edges['holm_p_unctrl'] < ALPHA).sum()}")

    # 将 Holm 结果合并回发现集
    disc = disc.merge(
        valid_edges[['source', 'target', 'p_unctrl', 'holm_p_unctrl',
                     'direction_consistent', 'r_ad', 'r_no']].rename(columns={
            'p_unctrl': 'gse5281_p_unctrl',
            'holm_p_unctrl': 'gse5281_holm_p_unctrl',
            'direction_consistent': 'gse5281_dir_consistent',
            'r_ad': 'gse5281_r_ad',
            'r_no': 'gse5281_r_no',
        }),
        on=['source', 'target'],
        how='left'
    )

    # 合并其他验证集信息
    for ds_name, col_prefix in [
        ('HBTRC_Cerebellum', 'hbtrc_cb'),
        ('HBTRC_VisualCortex', 'hbtrc_vc'),
        ('GSE48350_all', 'gse48350_all'),
        ('GSE5281_EC', 'gse5281_ec'),
        ('GSE48350_EC', 'gse48350_ec'),
    ]:
        sub = val[val['dataset'] == ds_name].copy()
        disc = disc.merge(
            sub[['source', 'target', 'p_unctrl', 'direction_consistent']].rename(columns={
                'p_unctrl': f'{col_prefix}_p_unctrl',
                'direction_consistent': f'{col_prefix}_dir_consistent',
            }),
            on=['source', 'target'],
            how='left'
        )

    # 合并 AUC 信息
    auc_gse5281 = auc[auc['dataset'] == 'GSE5281_all'][['source', 'target', 'auc_individual']].rename(
        columns={'auc_individual': 'gse5281_auc'})
    disc = disc.merge(auc_gse5281, on=['source', 'target'], how='left')

    # ---- 候选边层级分类 ----
    log("\n[3/4] 划分候选边层级...")

    def get_tier(row):
        g5281_valid = not pd.isna(row['gse5281_holm_p_unctrl'])
        # Tier S: GSE5281_all Holm 显著 + 方向一致
        if g5281_valid and row['gse5281_holm_p_unctrl'] < ALPHA and row['gse5281_dir_consistent']:
            return 'S'
        # Tier N: GSE5281_all nominal 显著 + 方向一致
        if g5281_valid and row['gse5281_p_unctrl'] < ALPHA and row['gse5281_dir_consistent']:
            return 'N'
        # Tier R: HBTRC CB 或 VC nominal 显著 + 方向一致 (稳健性)
        hbtrc_ok = (
            (row['hbtrc_cb_p_unctrl'] < ALPHA and row['hbtrc_cb_dir_consistent']) or
            (row['hbtrc_vc_p_unctrl'] < ALPHA and row['hbtrc_vc_dir_consistent'])
        )
        if hbtrc_ok:
            return 'R'
        # Tier E: 探索队列 (GSE48350/GSE EC) nominal 显著 + 方向一致
        exploratory_ok = (
            (row['gse48350_all_p_unctrl'] < ALPHA and row['gse48350_all_dir_consistent']) or
            (row['gse5281_ec_p_unctrl'] < ALPHA and row['gse5281_ec_dir_consistent']) or
            (row['gse48350_ec_p_unctrl'] < ALPHA and row['gse48350_ec_dir_consistent'])
        )
        if exploratory_ok:
            return 'E'
        # Tier D: 仅发现集显著
        return 'D'

    disc['tier'] = disc.apply(get_tier, axis=1)
    disc['tier_label'] = disc['tier'].map({
        'S': 'S: 独立队列严格复制 (GSE5281_all Holm+方向一致)',
        'N': 'N: 独立队列名义复制 (GSE5281_all p<0.05+方向一致)',
        'R': 'R: 跨脑区稳健性 (HBTRC CB/VC p<0.05+方向一致)',
        'E': 'E: 探索性支持 (GSE48350/EC p<0.05+方向一致)',
        'D': 'D: 仅发现集显著',
    })

    tier_counts = disc['tier'].value_counts().to_dict()
    log(f"  层级分布: {tier_counts}")

    # ---- 生成分层候选列表 ----
    log("\n[4/4] 写出 final_candidate_list.txt 与 final_report_draft.md...")

    lines = []
    lines.append("=" * 80)
    lines.append("final_candidate_list.txt")
    lines.append("Step 12: 跨队列一致、独立于 APOE ε4 的共表达状态扰动边清单")
    lines.append("=" * 80)
    lines.append("")
    lines.append("层级定义:")
    lines.append("  S: 独立队列严格复制 (GSE5281_all Holm 校正 p_unctrl < 0.05 + 方向一致)")
    lines.append("  N: 独立队列名义复制 (GSE5281_all p_unctrl < 0.05 + 方向一致, 未过 Holm)")
    lines.append("  R: 跨脑区稳健性 (HBTRC CB 或 VC p_unctrl < 0.05 + 方向一致)")
    lines.append("  E: 探索性支持 (GSE48350 或 EC 子集 p_unctrl < 0.05 + 方向一致)")
    lines.append("  D: 仅发现集显著 (未在任何验证集获得支持)")
    lines.append("")
    lines.append(f"总计: {len(disc)} 条候选边 (来自 discovery_top_candidates.csv top100)")
    lines.append("")

    for tier in ['S', 'N', 'R', 'E', 'D']:
        sub = disc[disc['tier'] == tier].sort_values('rank_combined')
        lines.append(f"【{tier}: {len(sub)} 条】")
        if len(sub) == 0:
            lines.append("  (无)")
            lines.append("")
            continue
        for _, r in sub.iterrows():
            direction = classify_direction(r['r_AD'], r['r_NO'], r.get('gse5281_r_ad', np.nan), r.get('gse5281_r_no', np.nan))
            extra = []
            if not pd.isna(r.get('gse5281_holm_p_unctrl')):
                extra.append(f"G5281_holm_p={r['gse5281_holm_p_unctrl']:.3e}")
            if not pd.isna(r.get('gse5281_auc')):
                extra.append(f"G5281_AUC={r['gse5281_auc']:.3f}")
            extra_str = ", ".join(extra)
            lines.append(
                f"  rank={int(r['rank_combined']):3d} | {r['source']} - {r['target']} | "
                f"disc_delta_r={r['r_AD']-r['r_NO']:+.3f} | "
                f"direction={direction} | "
                f"{extra_str}"
            )
        lines.append("")

    list_text = "\n".join(lines)
    with open(OUT_LIST, 'w', encoding='utf-8') as f:
        f.write(list_text + "\n")
    log(f"  {OUT_LIST}")

    # ---- 生成 Markdown 报告 ----
    md = []
    md.append("# 最终候选清单与报告草案")
    md.append("")
    md.append("## 1. 方法学总述")
    md.append("")
    md.append("本项目旨在识别在阿尔茨海默病(AD)中独立于 APOE ε4 的蛋白质-蛋白质相互作用(PPI)锚定边上的分子共表达状态扰动。")
    md.append("整体分析流程包括:")
    md.append("- **Step 1-5**: 数据读取、样本标签确认、PPI 边宇宙构建、探针-基因映射、APOE 表达代理变量构建;")
    md.append("- **Step 6**: 全量 PPI 边 Fisher-z 扫描 (AD vs Normal 共表达差异);")
    md.append("- **Step 7**: APOE 代理偏相关控制扫描 (控制 APOE 后重新评估);")
    md.append("- **Step 8**: APOE 代理分层控制扫描 (按 APOE 表达高低分层);")
    md.append("- **Step 9**: 综合排名与候选筛选 (严格 Bonferroni + 三闸门策略);")
    md.append("- **Step 10**: 验证集数据准备 (HBTRC CB/VC, GSE5281, GSE48350);")
    md.append("- **Step 11**: 验证集相关扰动复制 (Fisher-z / 偏相关 / 分层);")
    md.append("- **Step 11.1**: 验证集诊断 AUC 迁移评价 (z(a)*z(b) 个体/累积 AUC);")
    md.append("- **Step 12**: 整合三层证据, 产出最终候选清单与本报告。")
    md.append("")
    md.append("### 复制判据 (Step 12 强制口径)")
    md.append("- **主独立验证队列**: GSE5281_all (n_AD=87, n_NO=74, 与发现集无样本重叠);")
    md.append("- **严格复制 (Tier S)**: GSE5281_all 中 Holm 校正后 p_unctrl < 0.05 且方向一致;")
    md.append("- **名义复制 (Tier N)**: GSE5281_all 中 nominal p_unctrl < 0.05 且方向一致, 但未过 Holm;")
    md.append("- **跨脑区稳健性 (Tier R)**: HBTRC Cerebellum 或 Visual Cortex 中 nominal p_unctrl < 0.05 且方向一致;")
    md.append("- **探索性支持 (Tier E)**: GSE48350 或 EC 子集中 nominal p_unctrl < 0.05 且方向一致;")
    md.append("- **仅发现集显著 (Tier D)**: 未获得上述任何验证支持。")
    md.append("- GSE48350_all 因对照含 young+aged 年龄混杂, 仅作探索; HBTRC 为同供体跨脑区稳健性, 不计入独立验证。")
    md.append("")

    md.append("## 2. 发现集全量 PPI 扫描概况")
    md.append("")
    md.append(f"- 发现集: HBTRC PFC, 候选边总数来自 `discovery_top_candidates.csv`: **{len(disc)} 条**;")
    md.append(f"- 筛选策略: Step 9 严格 Bonferroni + 三闸门通过 (gate1_unctrl, gate2_strat, gate3_ctrl);")
    md.append(f"- 候选边排名依据: `rank_combined` (综合 Step 6/7/8 排名);")
    md.append(f"- 涉及 APOE 的边: 0 条 (主候选集本身已排除 APOE 边)。")
    md.append("")

    md.append("## 3. 验证集复制情况")
    md.append("")
    md.append("### 3.1 Step 11 相关扰动复制 ( Fisher-z )")
    md.append("")
    md.append("| 数据集 | 复制率(方向一致&任一p<0.05) | 机会基线 | Holm(p_unctrl)显著边数 | 方向一致率 |")
    md.append("|---|---|---|---|---|")
    # 重算 Step 11 数字
    for ds_name, prefix in [
        ('HBTRC_Cerebellum', 'hbtrc_cerebellum'),
        ('HBTRC_VisualCortex', 'hbtrc_visualcortex'),
        ('GSE5281_all', 'gse5281_all'),
        ('GSE5281_EC', 'gse5281_ec'),
        ('GSE48350_all', 'gse48350_all'),
        ('GSE48350_EC', 'gse48350_ec'),
    ]:
        sub = val[val['dataset'] == ds_name].copy()
        n_total = len(sub)
        if n_total == 0:
            continue
        # 严格: Holm p_unctrl < 0.05
        sub['holm_p_unctrl'] = holm_adjust(sub['p_unctrl'].dropna().values)
        # 仅对有效 p 值填充
        valid_idx = sub['p_unctrl'].notna()
        sub.loc[valid_idx, 'holm_p_unctrl'] = holm_adjust(sub.loc[valid_idx, 'p_unctrl'].values)
        n_holm = (sub['holm_p_unctrl'] < ALPHA).sum()
        n_dir = sub['direction_consistent'].sum()
        dir_rate = 100 * n_dir / n_total
        # 宽松复制率
        n_loose = ((sub['direction_consistent']) &
                   ((sub['p_unctrl'] < 0.05) | (sub['p_ctrl'] < 0.05) | (sub['p_strat_low'] < 0.05))).sum()
        loose_rate = 100 * n_loose / n_total
        md.append(f"| {ds_name} | {loose_rate:.1f}% | ~7%(含方向) | {int(n_holm)} | {dir_rate:.1f}% |")
    md.append("")
    md.append("**结论**: 仅 GSE5281_all 达成'独立 + 超机会基线'复制; HBTRC CB/VC 高复制率为同供体稳健性; GSE48350 因年龄混杂/样本量小未复制。")
    md.append("")

    md.append("### 3.2 Step 11.1 诊断 AUC 迁移")
    md.append("")
    md.append("| 数据集 | n_valid | mean AUC_val | max AUC_val | AUC>0.6 | Spearman ρ | p |")
    md.append("|---|---|---|---|---|---|---|")
    auc_summary = auc.groupby('dataset').agg(
        n_valid=('auc_individual', lambda x: x.notna().sum()),
        mean_auc=('auc_individual', 'mean'),
        max_auc=('auc_individual', 'max'),
        n_gt_06=('auc_individual', lambda x: (x > 0.6).sum()),
    ).reset_index()
    for _, r in auc_summary.iterrows():
        # Spearman from discovery_vs_validation
        dv = pd.read_csv(os.path.join(STEP111_DIR, 'step11_1_discovery_vs_validation.csv'))
        dv_row = dv[dv['dataset'] == r['dataset']].iloc[0]
        md.append(f"| {r['dataset']} | {int(r['n_valid'])} | {r['mean_auc']:.3f} | {r['max_auc']:.3f} | {int(r['n_gt_06'])} | {dv_row['spearman_rho']:.3f} | {dv_row['spearman_p']:.2e} |")
    md.append("")
    md.append("**结论**: HBTRC_VC 显示显著 AUC 排序迁移 (ρ=0.515); GSE5281_all 单条边 AUC>0.6 数量偏多 (14/97) 但排序未显著迁移 (ρ=0.062); GSE48350/EC 受混杂/小样本影响, 仅探索。")
    md.append("")

    md.append("## 4. 最终候选边层级与详细列表")
    md.append("")
    md.append(f"总计 **{len(disc)}** 条候选边, 层级分布:")
    md.append("")
    md.append("| 层级 | 数量 | 定义 |")
    md.append("|---|---|---|")
    for tier, label in [
        ('S', '独立队列严格复制 (Holm p<0.05 + 方向一致)'),
        ('N', '独立队列名义复制 (p<0.05 + 方向一致)'),
        ('R', '跨脑区稳健性 (HBTRC p<0.05 + 方向一致)'),
        ('E', '探索性支持 (GSE48350/EC p<0.05 + 方向一致)'),
        ('D', '仅发现集显著'),
    ]:
        count = tier_counts.get(tier, 0)
        md.append(f"| **{tier}** | {count} | {label} |")
    md.append("")

    # 列出各层级边
    for tier in ['S', 'N', 'R', 'E', 'D']:
        sub = disc[disc['tier'] == tier].sort_values('rank_combined')
        md.append(f"### 层级 {tier} ({len(sub)} 条)")
        md.append("")
        if len(sub) == 0:
            md.append("(无)")
            md.append("")
            continue
        md.append("| rank | source | target | disc_r_AD | disc_r_NO | disc_delta | G5281_p | G5281_holm_p | G5281_AUC | direction |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for _, r in sub.iterrows():
            direction = classify_direction(r['r_AD'], r['r_NO'], r.get('gse5281_r_ad', np.nan), r.get('gse5281_r_no', np.nan))
            p5281 = r.get('gse5281_p_unctrl', np.nan)
            p5281_str = f"{p5281:.3e}" if not pd.isna(p5281) else "NA"
            p5281_holm = r.get('gse5281_holm_p_unctrl', np.nan)
            p5281_holm_str = f"{p5281_holm:.3e}" if not pd.isna(p5281_holm) else "NA"
            auc5281 = r.get('gse5281_auc', np.nan)
            auc5281_str = f"{auc5281:.3f}" if not pd.isna(auc5281) else "NA"
            md.append(
                f"| {int(r['rank_combined'])} | {r['source']} | {r['target']} | "
                f"{r['r_AD']:.3f} | {r['r_NO']:.3f} | {r['r_AD']-r['r_NO']:+.3f} | "
                f"{p5281_str} | {p5281_holm_str} | {auc5281_str} | {direction} |"
            )
        md.append("")

    md.append("## 5. 扰动方向分类")
    md.append("")
    md.append("方向分类基于发现集与 GSE5281_all 的 `(r_AD - r_NO)` 符号与幅度:")
    md.append("- **AD 增强**: AD 中相关性绝对值高于 Normal, 且方向一致;")
    md.append("- **AD 减弱**: AD 中相关性绝对值低于 Normal, 且方向一致;")
    md.append("- **符号翻转**: 发现集与验证集方向不一致 (本清单中尽量通过方向一致判据避免)。")
    md.append("")

    md.append("## 6. 网络/通路富集分析")
    md.append("")
    md.append("> 本版本未执行正式富集分析; 若 Tier S/N 候选边数量足够 (建议 ≥20), 可后续补充 STRING 通路/GO 富集。")
    md.append("")

    md.append("## 7. 主要结论与论文写作建议")
    md.append("")
    md.append(f"1. 发现集经严格 Bonferroni 筛选获得 {len(disc)} 条 Top 候选边, 均不涉及 APOE, 与项目立论一致。")
    md.append(f"2. 独立验证队列 GSE5281_all 中, Tier S 严格复制边 **{tier_counts.get('S', 0)} 条**, Tier N 名义复制边 **{tier_counts.get('N', 0)} 条**。")
    md.append(f"3. HBTRC 跨脑区稳健性边 **{tier_counts.get('R', 0)} 条**, 反映同供体脑区间信号稳定, 但不可称为独立验证。")
    md.append(f"4. GSE48350 因年龄混杂/样本量小未复制; EC 子集仅探索。")
    md.append(f"5. 诊断 AUC 迁移分析显示: GSE5281_all 单条边存在判别信号 (14 条 AUC>0.6), 但判别力排序未显著迁移。")
    md.append("6. 报告应严格区分 '发现'、'独立复制'、'稳健性'、'探索' 四层证据, 避免夸大跨队列一致性。")
    md.append("")

    md_text = "\n".join(md)
    with open(OUT_REPORT, 'w', encoding='utf-8') as f:
        f.write(md_text + "\n")
    log(f"  {OUT_REPORT}")

    log("\n" + "=" * 70)
    log("Step 12 done.")


if __name__ == '__main__':
    main()
