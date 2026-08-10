"""
Step 3 质量检查脚本
====================
校验全量 PPI 边宇宙构建的完整性和正确性。
- discovery_edge_list.csv 行数 = m = 175,263
- 无向去重正确（A-B 与 B-A 合一，保留 max weight）
- source/target 均为有效 Gene Symbol
- 所有边基因在 Step1 表达矩阵中可测
结果写入 check_step03_report.txt
"""

import os, re, sys
import pandas as pd

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
PPI_RAW = os.path.join(BASE, r"data\other\ppi_edges.csv")
EDGE_LIST = os.path.join(BASE, r"step03_PPI边宇宙构建\discovery_edge_list.csv")
EXPR_FILE = os.path.join(BASE, r"指挥者和执行者交互区\step01_数据读取与表达矩阵构建\hbtrc_pfc_expression.csv")
REPORT_PATH = os.path.join(BASE, r"指挥者和执行者交互区\step03_PPI边宇宙构建\check_step03_report.txt")

report_lines = []
def log(msg=""):
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode('utf-8', errors='replace').decode('gbk', errors='replace'))
    report_lines.append(msg)

def log_sep(t):
    log(f"\n{'='*60}")
    log(f"  {t}")
    log(f"{'='*60}")

# 1. 文件存在性
log_sep("1. 文件存在性")
for p in [PPI_RAW, EDGE_LIST, EXPR_FILE]:
    if os.path.exists(p):
        log(f"  [OK] 存在: {os.path.basename(p)} ({os.path.getsize(p)/1024/1024:.2f} MB)")
    else:
        log(f"  [FAIL] 缺失: {p}")
        sys.exit(1)

# 2. 读取 discovery_edge_list
log_sep("2. discovery_edge_list.csv 基本检查")
el = pd.read_csv(EDGE_LIST)
n_rows = len(el)
log(f"  行数: {n_rows}")
log(f"  列名: {el.columns.tolist()}")
assert el.columns.tolist() == ['source', 'target', 'weight'], "列名错误"

# 行数应为 175,263
if n_rows == 175263:
    log(f"  [OK] 行数 = m = 175,263 与报告一致")
else:
    log(f"  [FAIL] 行数 {n_rows} != 175,263")

# 3. 无重复无向对检查
log_sep("3. 无向去重正确性")
pair_key = list(zip(el['source'], el['target']))
undirected = [tuple(sorted(p)) for p in pair_key]
n_undirected = len(set(undirected))
log(f"  唯一无向对数量: {n_undirected}")
if n_undirected == n_rows:
    log(f"  [OK] 无重复无向对（每条边唯一）")
else:
    log(f"  [FAIL] 存在重复无向对! 重复数 = {n_rows - n_undirected}")

# 4. weight 阈值检查
log_sep("4. weight 阈值检查")
min_w = el['weight'].min()
max_w = el['weight'].max()
log(f"  weight 范围: [{min_w}, {max_w}]")
if min_w >= 0.7:
    log(f"  [OK] 所有 weight >= 0.7")
else:
    log(f"  [FAIL] 存在 weight < 0.7 的边: 最小值 {min_w}")

# 5. source/target 有效性检查
log_sep("5. source/target 基因符号有效性")
valid_symbol_pat = re.compile(r'^AgHu44K_')
bad_src = el[el['source'].isna() | (el['source'].astype(str).str.startswith('AgHu44K_'))]
bad_tgt = el[el['target'].isna() | (el['target'].astype(str).str.startswith('AgHu44K_'))]
log(f"  source 无效数: {len(bad_src)}")
log(f"  target 无效数: {len(bad_tgt)}")
if len(bad_src) == 0 and len(bad_tgt) == 0:
    log(f"  [OK] 所有 source/target 均为有效 Gene Symbol")
else:
    log(f"  [FAIL] 存在无效基因符号")

unique_genes = pd.unique(el[['source', 'target']].values.ravel())
log(f"  涉及 unique 基因数: {len(unique_genes)}")
if len(unique_genes) == 12846:
    log(f"  [OK] unique 基因数 = 12,846 与报告一致")
else:
    log(f"  [WARN] unique 基因数 {len(unique_genes)} != 报告值 12,846")

# 6. 与原始 ppi_edges.csv 交叉验证去重逻辑
log_sep("6. 与原始 ppi_edges.csv 交叉验证")
raw = pd.read_csv(PPI_RAW)
log(f"  原始 ppi_edges.csv 行数: {len(raw)}")
log(f"  原始列名: {raw.columns.tolist()}")

# 构建原始无向对 -> 最大 weight 字典
raw['u'] = raw.apply(lambda r: tuple(sorted([r['source'], r['target']])), axis=1)
raw_max_w = raw.groupby('u')['weight'].max().to_dict()
log(f"  原始唯一无向对数: {len(raw_max_w)}")

# 构建 discovery 的无向对 -> weight 字典
el['u'] = el.apply(lambda r: tuple(sorted([r['source'], r['target']])), axis=1)
el_w = el.groupby('u')['weight'].max().to_dict()

# 6a. 无向对集合一致性
raw_keys = set(raw_max_w.keys())
el_keys = set(el_w.keys())
missing_in_el = raw_keys - el_keys
extra_in_el = el_keys - raw_keys
log(f"  原始无向对数: {len(raw_keys)}")
log(f"  discovery 无向对数: {len(el_keys)}")
if not missing_in_el and not extra_in_el:
    log(f"  [OK] 无向对集合完全一致（去重未丢失/多增边）")
else:
    log(f"  [FAIL] 无向对集合不一致! 缺失 {len(missing_in_el)}, 多余 {len(extra_in_el)}")
    if missing_in_el:
        log(f"    缺失示例: {list(missing_in_el)[:5]}")
    if extra_in_el:
        log(f"    多余示例: {list(extra_in_el)[:5]}")

# 6b. weight 取最大值验证
mismatch = 0
mismatch_examples = []
for k in el_keys:
    if k in raw_max_w:
        if abs(el_w[k] - raw_max_w[k]) > 1e-9:
            mismatch += 1
            if len(mismatch_examples) < 5:
                mismatch_examples.append((k, el_w[k], raw_max_w[k]))
if mismatch == 0:
    log(f"  [OK] 所有边 weight 均等于原始双向最大 weight（去重逻辑正确）")
else:
    log(f"  [FAIL] 有 {mismatch} 条边 weight 非最大值")
    log(f"    示例: {mismatch_examples}")

# 7. 与 Step1 表达矩阵交叉验证基因可测性
log_sep("7. 基因在 Step1 表达矩阵中可测性验证")
expr_gs = pd.read_csv(EXPR_FILE, usecols=['Gene Symbol'], dtype=str)['Gene Symbol']
valid_genes = set(expr_gs.dropna())
valid_genes = {g for g in valid_genes if not str(g).startswith('AgHu44K')}
log(f"  Step1 有效 Gene Symbol 数: {len(valid_genes)}")

untestable = [g for g in unique_genes if g not in valid_genes]
log(f"  边宇宙中不可测基因数: {len(untestable)}")
if len(untestable) == 0:
    log(f"  [OK] 所有边基因在表达矩阵中均可测")
else:
    log(f"  [WARN] 有 {len(untestable)} 个基因不可测（应在 Step3 被过滤）")
    log(f"    示例: {untestable[:10]}")

# 8. 完整性评分
log_sep("8. 完整性评分")
score = 0
max_score = 0
issues = []

max_score += 1
if n_rows == 175263:
    score += 1
else:
    issues.append("行数不等于 175,263")

max_score += 1
if n_undirected == n_rows:
    score += 1
else:
    issues.append("存在重复无向对")

max_score += 1
if min_w >= 0.7:
    score += 1
else:
    issues.append("存在 weight<0.7 边")

max_score += 1
if len(bad_src) == 0 and len(bad_tgt) == 0:
    score += 1
else:
    issues.append("存在无效基因符号")

max_score += 1
if not missing_in_el and not extra_in_el and mismatch == 0:
    score += 1
else:
    issues.append("与原始 ppi_edges 去重不一致")

max_score += 1
if len(untestable) == 0:
    score += 1
else:
    issues.append("存在不可测基因")

log(f"  得分: {score}/{max_score}")
if issues:
    log(f"  问题清单: {issues}")
else:
    log(f"  [OK] 全部检查通过")

# 9. Bonferroni 提示
log_sep("9. 多重检验提示")
bonf = 0.05 / 175263
log(f"  m = 175,263")
log(f"  Bonferroni 阈值 = 0.05/m = {bonf:.3e}")
log(f"  建议: Step 9 使用排名法（策略二），不依赖 Bonferroni 全通过")

log_sep("审核结论")
if score == max_score:
    log("  [PASS] Step 3 通过审核")
elif score >= max_score * 0.6:
    log("  [CONDITIONAL_PASS] Step 3 有条件通过")
else:
    log("  [FAIL] Step 3 未通过，需重新执行")

with open(REPORT_PATH, 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))
print(f"\n审核报告已写出: {REPORT_PATH}")
