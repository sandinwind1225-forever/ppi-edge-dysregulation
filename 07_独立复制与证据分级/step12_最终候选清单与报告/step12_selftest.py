"""
Step 12 self-test: 独立验证最终候选清单与报告的关键数字.

验证项目:
  1. 产物文件存在
  2. final_candidate_list.txt 与 final_report_draft.md 非空
  3. 候选边层级分布合理 (总和=100, S/N/R/E/D 分层)
  4. Tier S 边必须同时满足 GSE5281_all Holm p<0.05 且方向一致
  5. Tier D 边在 GSE5281_all 中不显著或方向不一致
  6. 报告中的层级数量与清单一致
  7. Holm 校正后 p 单调性: adjusted p >= raw p (per edge)
  8. 发现集 candidate 与验证集合并无重复/无丢失
"""
import os
import sys
import time
import re
import numpy as np
import pandas as pd

BASE = r'g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动'
STEP_DIR = os.path.join(BASE, 'step12_最终候选清单与报告')
INTER_DIR = os.path.join(BASE, '指挥者和执行者交互区')
STEP09_DIR = os.path.join(BASE, 'step09_综合排名与候选筛选')
STEP11_DIR = os.path.join(BASE, 'step11_验证集聚焦验证')

START_TIME = time.time()


def log(msg):
    elapsed = time.time() - START_TIME
    print(f'[{elapsed:7.1f}s] {msg}', flush=True)


def check(name, condition, details=''):
    status = 'PASS' if condition else 'FAIL'
    print(f'  [{status}] {name}: {details}', flush=True)
    return condition


def holm_adjust(pvals):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    sorted_p = pvals[order]
    adj = np.empty(n)
    prev = 0.0
    for i in range(n):
        adj_i = sorted_p[i] * (n - i)
        adj_i = max(adj_i, prev)
        adj_i = min(adj_i, 1.0)
        adj[order[i]] = adj_i
        prev = adj_i
    return adj


def main():
    log('Step 12 self-test starting')
    results = []

    list_path = os.path.join(INTER_DIR, 'final_candidate_list.txt')
    report_path = os.path.join(INTER_DIR, 'final_report_draft.md')

    # ---- Test 1: 文件存在 ----
    log('\n--- Test 1: Output files exist ---')
    results.append(check('final_candidate_list.txt exists', os.path.exists(list_path)))
    results.append(check('final_report_draft.md exists', os.path.exists(report_path)))

    # ---- Test 2: 文件非空 ----
    log('\n--- Test 2: Files are non-empty ---')
    results.append(check('final_candidate_list.txt non-empty', os.path.getsize(list_path) > 0))
    results.append(check('final_report_draft.md non-empty', os.path.getsize(report_path) > 0))

    # ---- Test 3: 层级分布 ----
    log('\n--- Test 3: Tier distribution ---')
    disc = pd.read_csv(os.path.join(STEP09_DIR, 'discovery_top_candidates.csv'))
    val = pd.read_csv(os.path.join(INTER_DIR, 'validation_candidate_results.csv'))

    gse5281 = val[val['dataset'] == 'GSE5281_all'].copy()
    valid_edges = gse5281[gse5281['p_unctrl'].notna()].copy()
    valid_edges['holm_p_unctrl'] = holm_adjust(valid_edges['p_unctrl'].values)

    disc = disc.merge(
        valid_edges[['source', 'target', 'p_unctrl', 'holm_p_unctrl',
                     'direction_consistent']].rename(columns={
            'p_unctrl': 'gse5281_p_unctrl',
            'holm_p_unctrl': 'gse5281_holm_p_unctrl',
            'direction_consistent': 'gse5281_dir_consistent',
        }),
        on=['source', 'target'],
        how='left'
    )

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

    def get_tier(row):
        g5281_valid = not pd.isna(row['gse5281_holm_p_unctrl'])
        if g5281_valid and row['gse5281_holm_p_unctrl'] < 0.05 and row['gse5281_dir_consistent']:
            return 'S'
        if g5281_valid and row['gse5281_p_unctrl'] < 0.05 and row['gse5281_dir_consistent']:
            return 'N'
        hbtrc_ok = (
            (row['hbtrc_cb_p_unctrl'] < 0.05 and row['hbtrc_cb_dir_consistent']) or
            (row['hbtrc_vc_p_unctrl'] < 0.05 and row['hbtrc_vc_dir_consistent'])
        )
        if hbtrc_ok:
            return 'R'
        exploratory_ok = (
            (row['gse48350_all_p_unctrl'] < 0.05 and row['gse48350_all_dir_consistent']) or
            (row['gse5281_ec_p_unctrl'] < 0.05 and row['gse5281_ec_dir_consistent']) or
            (row['gse48350_ec_p_unctrl'] < 0.05 and row['gse48350_ec_dir_consistent'])
        )
        if exploratory_ok:
            return 'E'
        return 'D'

    disc['tier'] = disc.apply(get_tier, axis=1)
    tier_counts = disc['tier'].value_counts().to_dict()
    total = sum(tier_counts.values())
    results.append(check('tier counts sum to 100', total == 100, f'total={total}'))
    results.append(check('tier counts include S/N/R/E/D',
                         all(t in tier_counts for t in ['S', 'N', 'R', 'E', 'D']),
                         f'counts={tier_counts}'))

    # ---- Test 4: Tier S 边满足条件 ----
    log('\n--- Test 4: Tier S validation ---')
    tier_s = disc[disc['tier'] == 'S']
    s_ok = (
        (tier_s['gse5281_holm_p_unctrl'] < 0.05).all() and
        tier_s['gse5281_dir_consistent'].all()
    )
    results.append(check('Tier S: Holm p<0.05 and direction consistent', s_ok,
                         f'n={len(tier_s)}'))

    # ---- Test 5: Tier D 边在 GSE5281_all 不显著或方向不一致 ----
    log('\n--- Test 5: Tier D validation ---')
    tier_d = disc[disc['tier'] == 'D']
    if len(tier_d) > 0:
        dir_inconsistent = tier_d['gse5281_dir_consistent'].fillna(False).astype(bool) == False
        not_sig_or_missing = (tier_d['gse5281_p_unctrl'].isna()) | (tier_d['gse5281_p_unctrl'] >= 0.05)
        d_ok = (dir_inconsistent | not_sig_or_missing).all()
        results.append(check('Tier D: not GSE5281 nominal sig + direction consistent', d_ok,
                             f'n={len(tier_d)}'))
    else:
        results.append(check('Tier D empty (skip)', True))

    # ---- Test 6: 报告中的层级数量与清单一致 ----
    log('\n--- Test 6: Report tier counts match data ---')
    with open(report_path, 'r', encoding='utf-8') as f:
        report_text = f.read()
    for tier in ['S', 'N', 'R', 'E', 'D']:
        pattern = rf"\*\*{tier}\*\* \| (\d+)"
        m = re.search(pattern, report_text)
        if m:
            report_count = int(m.group(1))
            actual_count = tier_counts.get(tier, 0)
            results.append(check(f'Report tier {tier} count', report_count == actual_count,
                                 f'report={report_count}, actual={actual_count}'))
        else:
            results.append(check(f'Report tier {tier} count found', False, 'pattern not found'))

    # ---- Test 7: Holm adjusted p >= raw p ----
    log('\n--- Test 7: Holm adjusted p >= raw p ---')
    results.append(check('Holm p >= raw p for all GSE5281 edges',
                         (valid_edges['holm_p_unctrl'] >= valid_edges['p_unctrl'] - 1e-12).all()))

    # ---- Test 8: 发现集 candidate 与验证集合并无丢失 ----
    log('\n--- Test 8: No candidate lost during merge ---')
    results.append(check('disc rows remain 100 after merges', len(disc) == 100))

    # ---- 总结 ----
    log('\n' + '='*60)
    n_pass = sum(results)
    n_total = len(results)
    log(f'Step 12 self-test: {n_pass}/{n_total} passed')
    log('='*60)

    if n_pass < n_total:
        sys.exit(1)
    sys.exit(0)


if __name__ == '__main__':
    main()
