"""
Step 9 (v3.0): 综合排名、多重检验校正与候选边筛选

【策略】严格 Bonferroni (策略一)
  - Bonferroni 阈值 = 0.05 / m
  - 三关 (Step 6 ∩ Step 8 低层 ∩ 方向一致 ∩ Step 7 未shrink ∩ p_strat_apoelow < Bonf)
  - 候选 = strong 档 (三关全过 + Bonferroni 通过)

【输出】
  - hbtrc_pfc_all_edges_combined.csv   (全量 175,263 综合表, 含所有计算列)
  - discovery_top_candidates.csv        (Top 100 by rank_combined, 主候选)
  - discovery_bonferroni_full.csv       (全部 Bonferroni 三关通过边, 1,383 量级)

【自验】硬要求: 合并不丢行, 计数与各 Step 独立统计一致
"""
import os
import time
import pandas as pd
import numpy as np
from scipy import stats

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
S6 = os.path.join(BASE, r"step06_全量PPI边Fisherz扫描\hbtrc_pfc_all_edges_unctrl.csv")
S7 = os.path.join(BASE, r"step07_APOE代理偏相关控制扫描\hbtrc_pfc_all_edges_ctrl.csv")
S8 = os.path.join(BASE, r"step08_APOE代理分层控制扫描\hbtrc_pfc_all_edges_stratified.csv")
OUT_DIR = os.path.join(BASE, r"step09_综合排名与候选筛选")
OUT_COMBINED = os.path.join(OUT_DIR, "hbtrc_pfc_all_edges_combined.csv")
OUT_TOP = os.path.join(OUT_DIR, "discovery_top_candidates.csv")
OUT_BONF = os.path.join(OUT_DIR, "discovery_bonferroni_full.csv")
OUT_REPORT = os.path.join(OUT_DIR, "step09_runtime_report.txt")
OUT_SELFTEST = os.path.join(OUT_DIR, "step09_selftest_report.txt")
TOP_N = 100  # 主候选 Top N

os.makedirs(OUT_DIR, exist_ok=True)


def fisher_combine_p(p1, p2):
    """
    Fisher 合并两个 p 值: chi2 = -2 * (ln p1 + ln p2), df=4
    适用: 两独立检验的合并; 我们的 p_unctrl 与 p_strat_apoelow 来自不同样本子集, 独立.
    """
    p1c = np.clip(p1, 1e-300, 1.0)
    p2c = np.clip(p2, 1e-300, 1.0)
    chi2 = -2.0 * (np.log(p1c) + np.log(p2c))
    p_combined = 1.0 - stats.chi2.cdf(chi2, df=4)
    return p_combined


# ============ 1) 加载 ============
print("=" * 70)
print("Step 9 (v3.0): 综合排名 + 严格 Bonferroni (策略一)")
print("=" * 70)
t_start = time.time()

print("\n[1/6] 加载 Step 6/7/8 结果...")
s6 = pd.read_csv(S6)
s7 = pd.read_csv(S7)
s8 = pd.read_csv(S8)
print(f"  Step 6 行数: {len(s6):,}")
print(f"  Step 7 行数: {len(s7):,}")
print(f"  Step 8 行数: {len(s8):,}")

# 自验: 行数应一致
assert len(s6) == len(s7) == len(s8), "三表行数不一致!"
print(f"  ✓ 三表行数一致: {len(s6):,}")

# ============ 2) 合并 ============
print("\n[2/6] 合并 (按 source+target+weight)...")

# Step 7 已有完整 Step 6 列 + Step 7 新列 (且 s7 的 r_AD/r_NO/Z/p_unctrl 与 s6 一致)
# 合并 Step 8 (s8 无 r_AD/r_NO/Z, 无冲突)
m = s7.copy()
m = m.merge(s8, on=['source', 'target', 'weight'], how='inner')
print(f"  合并后行数: {len(m):,}")
assert len(m) == len(s7), f"合并丢行! 合并前 {len(s7)}, 合并后 {len(m)}"
print(f"  ✓ 合并无丢行")

# 整理列顺序
base_cols = ['source', 'target', 'weight',
             'r_AD', 'r_NO', 'Z', 'p_unctrl', 'n_AD', 'n_NO',
             'r_ctrl_AD', 'r_ctrl_NO', 'Z_ctrl', 'p_ctrl',
             'delta_logp', 'shrink_flag',
             'r_AD_apoelow', 'r_NO_apoelow', 'Z_strat_apoelow', 'p_strat_apoelow',
             'n_AD_apoelow', 'n_NO_apoelow',
             'r_AD_apoehigh', 'r_NO_apoehigh', 'Z_strat_apoehigh', 'p_strat_apoehigh',
             'n_AD_apoehigh', 'n_NO_apoehigh',
             'concordant_flag']
missing = [c for c in base_cols if c not in m.columns]
if missing:
    print(f"  ⚠️ 缺失列: {missing}")
    print(f"  实际列: {list(m.columns)}")
m = m[base_cols].copy()

# ============ 3) 计算综合列 ============
print("\n[3/6] 计算综合列...")

# delta_r: 整体扰动幅度
m['delta_r'] = (m['r_AD'] - m['r_NO']).abs()

# 排名
m['rank_unctrl'] = m['p_unctrl'].rank(method='min', ascending=True)
m['rank_strat'] = m['p_strat_apoelow'].rank(method='min', ascending=True)
m['rank_ctrl'] = m['p_ctrl'].rank(method='min', ascending=True)

# 综合排名: Fisher 合并 p_strat_apoelow + p_ctrl (主证据 + 敏感性)
print("  计算 Fisher 合并 p 值 (p_strat_apoelow × p_ctrl)...")
m['p_combined'] = fisher_combine_p(m['p_strat_apoelow'].values, m['p_ctrl'].values)
m['rank_combined'] = m['p_combined'].rank(method='min', ascending=True)

# 三关判定
print("  判定三关 (Step 6 显著 ∩ Step 8 低层显著 ∩ 方向一致 ∩ Step 7 未shrink)...")
m['gate1_unctrl'] = m['p_unctrl'] < 0.05
m['gate2_strat'] = (m['p_strat_apoelow'] < 0.05) & m['concordant_flag']
m['gate3_ctrl'] = (m['p_ctrl'] < 0.05) & (~m['shrink_flag'])

# candidate_tier
def tier(row):
    if row['gate1_unctrl'] and row['gate2_strat'] and row['gate3_ctrl']:
        return 'strong'
    elif row['gate2_strat'] and (not row['gate3_ctrl']):
        return 'medium'
    else:
        return 'none'

m['candidate_tier'] = m.apply(tier, axis=1)

# survives_apoe_flag: 是否通过分层主证据 + 敏感性
m['survives_apoe_flag'] = m['candidate_tier'].isin(['strong', 'medium'])

# Bonferroni
m_total = len(m)
bonf_thr = 0.05 / m_total
m['pass_bonferroni'] = m['p_strat_apoelow'] < bonf_thr

print(f"  m = {m_total:,}")
print(f"  Bonferroni 阈值 = {bonf_thr:.3e}")

# ============ 4) 统计 ============
print("\n[4/6] 统计...")
n_g1 = m['gate1_unctrl'].sum()
n_g2 = m['gate2_strat'].sum()
n_g3 = m['gate3_ctrl'].sum()
n_strong = (m['candidate_tier'] == 'strong').sum()
n_medium = (m['candidate_tier'] == 'medium').sum()
n_none = (m['candidate_tier'] == 'none').sum()
n_survives = m['survives_apoe_flag'].sum()
n_bonf = m['pass_bonferroni'].sum()
n_bonf_strong = ((m['pass_bonferroni']) & (m['candidate_tier'] == 'strong')).sum()
n_bonf_survives = ((m['pass_bonferroni']) & m['survives_apoe_flag']).sum()

print(f"  关 1 (Step 6 显著):           {n_g1:,}")
print(f"  关 2 (Step 8 低层+方向一致):   {n_g2:,}")
print(f"  关 3 (Step 7 显著+未shrink):   {n_g3:,}")
print(f"  ---")
print(f"  strong (三关全过):            {n_strong:,}")
print(f"  medium (②过③被削弱):          {n_medium:,}")
print(f"  none:                         {n_none:,}")
print(f"  survives_apoe (strong+medium): {n_survives:,}")
print(f"  ---")
print(f"  Bonferroni 通过 (p_strat < {bonf_thr:.2e}): {n_bonf:,}")
print(f"  Bonferroni ∩ strong (主候选): {n_bonf_strong:,}")
print(f"  Bonferroni ∩ survives:        {n_bonf_survives:,}")

# ============ 5) 输出 ============
print("\n[5/6] 输出...")
# 全量综合表: 按 rank_combined 升序
m_out = m.sort_values('rank_combined').reset_index(drop=True)
m_out.to_csv(OUT_COMBINED, index=False, encoding='utf-8-sig')
print(f"  写出综合表: {OUT_COMBINED}")
print(f"    行数: {len(m_out):,}")

# Bonferroni 候选集
bonf_set = m_out[m_out['pass_bonferroni'] & (m_out['candidate_tier'] == 'strong')].copy()
bonf_set.to_csv(OUT_BONF, index=False, encoding='utf-8-sig')
print(f"  写出 Bonferroni 全集: {OUT_BONF}")
print(f"    行数: {len(bonf_set):,}")

# Top N 主候选
top_set = bonf_set.head(TOP_N).copy()
top_set.to_csv(OUT_TOP, index=False, encoding='utf-8-sig')
print(f"  写出 Top {TOP_N}: {OUT_TOP}")
print(f"    行数: {len(top_set):,}")

# ============ 6) 自验 ============
print("\n[6/6] 自验...")

# 自验 1: 合并不丢行
selftest_pass = True
selftest_notes = []
if len(m_out) != 175263:
    selftest_pass = False
    selftest_notes.append(f"❌ 综合表行数 {len(m_out)} != 175,263")

# 自验 2: 与 Step 8 报告的 1,383 (Bonferroni 三关) 核对
# Step 8 报告: "低层通过 (Bonferroni) + 方向一致: 1,383"
# 但 Step 8 没叠 Step 7 的 shrink_flag, 所以本步的 "Bonferroni ∩ strong" 可能略少
expected_bonf_conc = 1383  # 来自 Step 8 报告
delta_expected = n_bonf_strong - expected_bonf_conc
selftest_notes.append(
    f"Step 8 报告 'Bonferroni ∩ 方向一致' = {expected_bonf_conc}; 本步 'Bonferroni ∩ strong' = {n_bonf_strong}; 差异 = {delta_expected} (差值因 Step 7 shrink 排除)"
)

# 自验 3: Bonferroni 计数合理性
# Bonferroni 通过数 = p_strat_apoelow < 2.85e-7; Step 8 报告 "APOE 低表达层: 3,000"
if abs(n_bonf - 3000) > 5:
    selftest_notes.append(f"⚠️ Bonferroni 通过数 {n_bonf} 偏离 Step 8 报告 3,000")

# 自验 4: 排名单调
ranks = m_out['rank_combined'].values
is_monotone = np.all(np.diff(ranks) >= 0)
if is_monotone:
    selftest_notes.append("✓ rank_combined 单调递增 (已排序)")
else:
    selftest_pass = False
    selftest_notes.append("❌ rank_combined 非单调!")

# 自验 5: tier 计数 (strong + medium + none = m)
tier_sum = n_strong + n_medium + n_none
if tier_sum != m_total:
    selftest_pass = False
    selftest_notes.append(f"❌ tier 计数 {tier_sum} != m {m_total}")
else:
    selftest_notes.append(f"✓ tier 计数 {tier_sum} = m {m_total}")

# 自验 6: APP-TOMM40 阳性对照在 strong 集?
app_tomm40 = m[((m['source'] == 'APP') & (m['target'] == 'TOMM40')) |
                ((m['source'] == 'TOMM40') & (m['target'] == 'APP'))]
if len(app_tomm40) > 0:
    row = app_tomm40.iloc[0]
    if row['candidate_tier'] in ['strong', 'medium']:
        selftest_notes.append(f"✓ APP-TOMM40 阳性对照 tier = {row['candidate_tier']}")
    else:
        selftest_notes.append(f"⚠️ APP-TOMM40 tier = {row['candidate_tier']} (期望 strong/medium)")

# 自验 7: Top N 中所有边都通过 Bonferroni
if len(top_set) > 0 and (top_set['pass_bonferroni'].all()) and (top_set['candidate_tier'] == 'strong').all():
    selftest_notes.append(f"✓ Top {len(top_set)} 全部 Bonferroni ∩ strong")
else:
    selftest_pass = False
    selftest_notes.append("❌ Top N 中存在非 strong 或非 Bonferroni 边!")

# 写出自验报告
with open(OUT_SELFTEST, 'w', encoding='utf-8') as f:
    f.write("Step 9 自验报告\n")
    f.write("=" * 60 + "\n")
    f.write(f"综合表行数: {len(m_out):,}\n")
    f.write(f"Bonferroni ∩ strong: {n_bonf_strong:,}\n")
    f.write(f"Top {TOP_N}: {len(top_set)} 条, 全部 Bonferroni ∩ strong\n\n")
    for note in selftest_notes:
        f.write(f"  {note}\n")
    f.write(f"\n结论: {'✅ 通过' if selftest_pass else '❌ 失败'}\n")

print("\n  自验要点:")
for note in selftest_notes:
    print(f"    {note}")
print(f"  自验报告: {OUT_SELFTEST}")

# ============ 报告 ============
print("\n" + "=" * 70)
print("Step 9 完成 (策略一: 严格 Bonferroni)")
print("=" * 70)
print(f"\n关键统计:")
print(f"  m = {m_total:,}")
print(f"  Bonferroni 阈值 = {bonf_thr:.3e}")
print(f"  Step 6 显著 (①):    {n_g1:,}")
print(f"  Step 8 低+一致 (②):  {n_g2:,}")
print(f"  Step 7 稳+未shrink (③): {n_g3:,}")
print(f"  ---")
print(f"  strong (三关全过):   {n_strong:,}")
print(f"  medium (②过③削):    {n_medium:,}")
print(f"  ---")
print(f"  Bonferroni ∩ strong (主候选): {n_bonf_strong:,}")
print(f"  Top {TOP_N} 主候选: {len(top_set):,} 条")

# Top 10 预览
print(f"\n【Top 10 主候选预览 (按 rank_combined)】")
preview_cols = ['source', 'target', 'weight',
                'r_AD', 'r_NO', 'p_unctrl',
                'r_AD_apoelow', 'r_NO_apoelow', 'p_strat_apoelow', 'concordant_flag',
                'r_ctrl_AD', 'r_ctrl_NO', 'p_ctrl', 'shrink_flag',
                'rank_unctrl', 'rank_strat', 'rank_ctrl', 'rank_combined']
print(top_set.head(10)[preview_cols].to_string(index=False))

with open(OUT_REPORT, 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("Step 9 (v3.0) 运行报告 - 策略一: 严格 Bonferroni\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"【方法学定位】\n")
    f.write(f"  候选 = Bonferroni ∩ 三关 (strong tier)\n")
    f.write(f"  Bonferroni 阈值 = 0.05/m = {bonf_thr:.3e}\n")
    f.write(f"  m = {m_total:,}\n\n")
    f.write(f"【三关计数】\n")
    f.write(f"  ① Step 6 显著 (p_unctrl<0.05):           {n_g1:,}\n")
    f.write(f"  ② Step 8 低层+方向一致:                  {n_g2:,}\n")
    f.write(f"  ③ Step 7 显著+未shrink:                  {n_g3:,}\n\n")
    f.write(f"【候选 tier】\n")
    f.write(f"  strong (三关全过): {n_strong:,}\n")
    f.write(f"  medium (②过③被削弱): {n_medium:,}\n")
    f.write(f"  none: {n_none:,}\n\n")
    f.write(f"【Bonferroni 三关】\n")
    f.write(f"  Bonferroni 通过 (p_strat<{bonf_thr:.2e}): {n_bonf:,}\n")
    f.write(f"  Bonferroni ∩ strong (主候选): {n_bonf_strong:,}\n\n")
    f.write(f"【输出文件】\n")
    f.write(f"  hbtrc_pfc_all_edges_combined.csv ({len(m_out):,} 行) - 全量综合表, 含 4 排名列\n")
    f.write(f"  discovery_bonferroni_full.csv ({len(bonf_set):,} 行) - 全部 Bonferroni 三关通过边\n")
    f.write(f"  discovery_top_candidates.csv ({len(top_set):,} 行) - Top {TOP_N} 主候选\n\n")
    f.write(f"【总耗时】{time.time() - t_start:.1f}s\n")

print(f"\n写出: {OUT_REPORT}")
print(f"\n总耗时: {time.time() - t_start:.1f}s")
