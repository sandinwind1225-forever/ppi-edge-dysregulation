"""
Step 2 质量检查脚本
====================
校验样本标签与分组确认的完整性和一致性。
结果写入 check_step02_report.txt。
"""

import os, re, sys
import pandas as pd

BASE = r"g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动"
LABEL_FILE = os.path.join(BASE, r"data\other\sample_labels.csv")
EXPR_FILE = os.path.join(BASE, r"指挥者和执行者交互区\step01_数据读取与表达矩阵构建\hbtrc_pfc_expression.csv")
OUT_LABELS = os.path.join(BASE, r"指挥者和执行者交互区\step02_样本标签与分组确认\hbtrc_pfc_labels.csv")
REPORT_PATH = os.path.join(BASE, r"指挥者和执行者交互区\step02_样本标签与分组确认\check_step02_report.txt")

report_lines = []
def log(msg=""):
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode('utf-8', errors='replace').decode('gbk', errors='replace'))
    report_lines.append(msg)

def log_sep(title):
    log(f"\n{'='*60}")
    log(f"  {title}")
    log(f"{'='*60}")

# 1. 文件存在性
log_sep("1. 文件存在性")
for p in [LABEL_FILE, EXPR_FILE, OUT_LABELS]:
    if os.path.exists(p):
        log(f"  [OK] 存在: {os.path.basename(p)}")
    else:
        log(f"  [FAIL] 缺失: {p}")
        sys.exit(1)

# 2. 读取三个数据源
log_sep("2. 三源数据加载")
labels = pd.read_csv(LABEL_FILE)
expr_cols = pd.read_csv(EXPR_FILE, nrows=0).columns.tolist()
out = pd.read_csv(OUT_LABELS)
log(f"  sample_labels.csv: {labels.shape[0]} 行, {labels.shape[1]} 列, 列名={labels.columns.tolist()}")
log(f"  Step1 表达矩阵样本列数: {len([c for c in expr_cols if re.match(r'^HB_\\d+_(AD|N)$', c)])}")
log(f"  hbtrc_pfc_labels.csv: {out.shape[0]} 行, 列名={out.columns.tolist()}")

# 3. 三源一致性
log_sep("3. 三源一致性检查")
label_samples = set(labels['Sample'].tolist())
expr_samples = set(c for c in expr_cols if re.match(r'^HB_\d+_(AD|N)$', c))
out_samples = set(out['sample_id'].tolist())

log(f"  sample_labels 样本数: {len(label_samples)}")
log(f"  Step1 表达矩阵样本数: {len(expr_samples)}")
log(f"  Step2 输出样本数: {len(out_samples)}")

# 源1 vs 源2
if label_samples == expr_samples:
    log(f"  [OK] sample_labels.csv 与 Step1 表达矩阵样本完全一致")
else:
    only_labels = label_samples - expr_samples
    only_expr = expr_samples - label_samples
    log(f"  [FAIL] 不一致! sample_labels 独有: {len(only_labels)}, 表达矩阵独有: {len(only_expr)}")
    log(f"    样本_labels 独有示例: {sorted(only_labels)[:5]}")
    log(f"    表达矩阵独有示例: {sorted(only_expr)[:5]}")

# 源1 vs 源3 (输出)
if label_samples == out_samples:
    log(f"  [OK] sample_labels.csv 与 Step2 输出样本完全一致")
else:
    only_labels = label_samples - out_samples
    only_out = out_samples - label_samples
    log(f"  [FAIL] 不一致! sample_labels 独有: {len(only_labels)}, 输出独有: {len(only_out)}")

# 4. Label 编码检查
log_sep("4. Label 编码检查")
# 检查 1=AD, 0=Normal 是否严格成立
violations = out[(out['group'] == 'AD') & (out['label'] != 1)]
violations2 = out[(out['group'] == 'Normal') & (out['label'] != 0)]
if len(violations) == 0 and len(violations2) == 0:
    log(f"  [OK] group 与 label 严格一致 (AD=1, Normal=0)")
else:
    log(f"  [FAIL] 有不一致!")
    log(f"    异常 AD 行: {len(violations)}")
    log(f"    异常 Normal 行: {len(violations2)}")

# 检查 label 只有 0 和 1
unique_labels = sorted(out['label'].unique().tolist())
log(f"  label 取值: {unique_labels}")
if set(unique_labels) <= {0, 1}:
    log(f"  [OK] label 仅含 0/1")
else:
    log(f"  [FAIL] label 含非 0/1 值: {unique_labels}")

# 5. 分组统计核对
log_sep("5. 分组统计核对")
ad_count = (out['label'] == 1).sum()
no_count = (out['label'] == 0).sum()
ad_group = (out['group'] == 'AD').sum()
no_group = (out['group'] == 'Normal').sum()
log(f"  label=1 (AD): {ad_count}    group=AD: {ad_group}")
log(f"  label=0 (Normal): {no_count}    group=Normal: {no_group}")
if ad_count == ad_group and no_count == no_group:
    log(f"  [OK] label 与 group 计数一致")
else:
    log(f"  [FAIL] label 与 group 计数不一致")

# 与 Step 1 报告核对 (383 AD / 165 Normal)
if ad_count == 383 and no_count == 165:
    log(f"  [OK] 与 Step 1 审核结论一致 (383 AD / 165 Normal)")
else:
    log(f"  [WARN] 与 Step 1 审核结论不一致 (期望 383/165, 实际 {ad_count}/{no_count})")

# 6. 输出格式检查
log_sep("6. 输出格式检查")
# 列名检查
expected_cols = ['sample_id', 'group', 'label']
if out.columns.tolist() == expected_cols:
    log(f"  [OK] 列名正确: {out.columns.tolist()}")
else:
    log(f"  [FAIL] 列名错误: 期望 {expected_cols}, 实际 {out.columns.tolist()}")

# 唯一性检查
if out['sample_id'].is_unique:
    log(f"  [OK] sample_id 全部唯一")
else:
    dup = out['sample_id'].duplicated().sum()
    log(f"  [FAIL] 有 {dup} 个重复 sample_id")

# 排序检查（可选）
sorted_ok = out['sample_id'].is_monotonic_increasing
log(f"  sample_id 已排序: {sorted_ok}")

# 样本名格式检查
bad_fmt = out[~out['sample_id'].str.match(r'^HB_\d+_(AD|N)$')]
if len(bad_fmt) == 0:
    log(f"  [OK] 所有 sample_id 命名规范")
else:
    log(f"  [FAIL] 有 {len(bad_fmt)} 个样本命名不规范")

# 7. AD/Normal 样本 ID 后缀一致性检查
log_sep("7. 后缀一致性检查")
ad_samples = out[out['label'] == 1]['sample_id']
no_samples = out[out['label'] == 0]['sample_id']
ad_suffix_ok = ad_samples.str.endswith('_AD').all()
no_suffix_ok = no_samples.str.endswith('_N').all()
if ad_suffix_ok and no_suffix_ok:
    log(f"  [OK] AD 样本均以 _AD 结尾, Normal 样本均以 _N 结尾")
else:
    log(f"  [FAIL] 后缀不一致! AD 后缀错误: {ad_samples[~ad_samples.str.endswith('_AD')].tolist()[:5]}")

# 8. 完整性评分
log_sep("8. 完整性评分")
score = 0
max_score = 0
issues = []

max_score += 1
if label_samples == expr_samples:
    score += 1
else:
    issues.append("三源样本不一致")

max_score += 1
if len(violations) == 0 and len(violations2) == 0:
    score += 1
else:
    issues.append("Label 编码不严格")

max_score += 1
if ad_count == 383 and no_count == 165:
    score += 1
else:
    issues.append("分组计数与 Step1 不一致")

max_score += 1
if out['sample_id'].is_unique and out.columns.tolist() == expected_cols:
    score += 1
else:
    issues.append("输出格式问题")

max_score += 1
if ad_suffix_ok and no_suffix_ok:
    score += 1
else:
    issues.append("后缀不一致")

log(f"  得分: {score}/{max_score}")
if issues:
    log(f"  问题清单: {issues}")
else:
    log(f"  [OK] 全部检查通过")

log_sep("审核结论")
if score == max_score:
    log("  [PASS] Step 2 通过审核")
elif score >= max_score * 0.6:
    log("  [CONDITIONAL_PASS] Step 2 有条件通过")
else:
    log("  [FAIL] Step 2 未通过，需重新执行")

with open(REPORT_PATH, 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))
print(f"\n审核报告已写出: {REPORT_PATH}")
