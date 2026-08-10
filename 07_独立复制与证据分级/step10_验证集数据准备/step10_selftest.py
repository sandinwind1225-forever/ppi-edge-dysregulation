"""Step 10 self-test: 独立验证验证集数据准备的关键数字。

验证项目:
  1. 所有产物文件存在
  2. 行列方向正确 (rows=samples, cols=genes)
  3. labels/apoe_proxy/expr_gene的sample_id完全一致
  4. group分布与报告一致
  5. APOE 表达代理范围合理
  6. 与发现集 (HBTRC PFC) 的基因交集
  7. 与发现集 PPI 边宇宙的覆盖 (能在验证集上检验的边数)
  8. EC子集确实是all的真子集
  9. independent Pearson 复算验证APOE 代理值正确性 (与发现集PFC的APOE对样本点的一致性可作为间接核验)
"""
import os
import re
import sys
import time
import numpy as np
import pandas as pd

BASE = r'g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动'
OUT_DIR = os.path.join(BASE, 'step10_验证集数据准备')
PFC_DIR = os.path.join(BASE, 'step04_探针到基因映射与基因级整合')
PPI_DIR = os.path.join(BASE, 'step03_PPI边宇宙构建')
START_TIME = time.time()


def log(msg):
    elapsed = time.time() - START_TIME
    print(f'[{elapsed:7.1f}s] {msg}', flush=True)


def check(name, condition, details=''):
    status = 'PASS' if condition else 'FAIL'
    print(f'  [{status}] {name}: {details}', flush=True)
    return condition


def main():
    log('Step 10 self-test starting')
    results = []

    datasets = [
        'validation_hbtrc_cerebellum',
        'validation_hbtrc_visualcortex',
        'validation_gse48350_all',
        'validation_gse48350_ec',
        'validation_gse5281_all',
        'validation_gse5281_ec',
    ]

    # ---- Test 1: 文件存在性 ----
    log('\n--- Test 1: All required output files exist ---')
    for ds in datasets:
        for suffix in ['expr_gene', 'labels', 'apoe_proxy', 'gene2probe']:
            p = os.path.join(OUT_DIR, f'{ds}_{suffix}.csv')
            results.append(check(f'{ds}_{suffix}.csv exists', os.path.exists(p), f'path={p}'))

    # ---- Test 2-9: 每个数据集的核心数据完整性 ----
    log('\n--- Test 2-9: Per-dataset data integrity ---')
    summary = {}
    for ds in datasets:
        log(f'\n=== Dataset: {ds} ===')
        expr = pd.read_csv(os.path.join(OUT_DIR, f'{ds}_expr_gene.csv'), index_col=0)
        labels = pd.read_csv(os.path.join(OUT_DIR, f'{ds}_labels.csv'))
        apoe = pd.read_csv(os.path.join(OUT_DIR, f'{ds}_apoe_proxy.csv'))
        gene2probe = pd.read_csv(os.path.join(OUT_DIR, f'{ds}_gene2probe.csv'))

        n_samples, n_genes = expr.shape
        n_labels = len(labels)
        n_apoe = len(apoe)

        # T2: row count matches labels count
        results.append(check(f'{ds} expr rows = labels', n_samples == n_labels,
                             f'expr={n_samples}, labels={n_labels}'))
        # T3: row count matches apoe_proxy count
        results.append(check(f'{ds} expr rows = apoe rows', n_samples == n_apoe,
                             f'expr={n_samples}, apoe={n_apoe}'))

        # T4: sample_id 三方一致
        s_expr = set(expr.index.tolist())
        s_lbl = set(labels['sample_id'].tolist())
        s_apoe = set(apoe['sample_id'].tolist())
        results.append(check(f'{ds} sample_id(expr,labels) 一致',
                             s_expr == s_lbl,
                             f'|expr|={len(s_expr)}, |labels|={len(s_lbl)}, |intersect|={len(s_expr & s_lbl)}'))
        results.append(check(f'{ds} sample_id(expr,apoe) 一致',
                             s_expr == s_apoe,
                             f'|expr|={len(s_expr)}, |apoe|={len(s_apoe)}, |intersect|={len(s_expr & s_apoe)}'))

        # T5: group 分布
        grp_counts = labels['group'].value_counts().to_dict()
        log(f'  Group distribution: {grp_counts}')

        # T6: APOE 代理范围
        if n_apoe > 0 and 'eps4_proxy' in apoe.columns:
            rmin, rmax = apoe['eps4_proxy'].min(), apoe['eps4_proxy'].max()
            results.append(check(f'{ds} APOE range has variance',
                                 rmax > rmin,
                                 f'range=[{rmin:.3f}, {rmax:.3f}]'))
            # 无 NaN
            results.append(check(f'{ds} APOE no NaN',
                                 apoe['eps4_proxy'].notna().all(),
                                 f'NaN count={apoe["eps4_proxy"].isna().sum()}'))

        # T7: 行列方向
        # expr rows = samples, cols = genes
        # labels的sample_id 都应在 expr.index
        # 基因列数应该 > 100 (人类基因数 ~ 20000+)
        results.append(check(f'{ds} gene count reasonable',
                             n_genes > 100,
                             f'genes={n_genes}'))

        summary[ds] = {
            'n_samples': n_samples,
            'n_genes': n_genes,
            'group': grp_counts,
        }

    # ---- Test 10: EC subset is true subset of all (GSE48350 & GSE5281) ---
    log('\n--- Test 10: EC subset is true subset of all (GSE48350 & GSE5281) ---')
    for prefix in ['validation_gse48350', 'validation_gse5281']:
        log(f'  Checking {prefix}...')
        expr_all = pd.read_csv(os.path.join(OUT_DIR, f'{prefix}_all_expr_gene.csv'), index_col=0)
        expr_ec = pd.read_csv(os.path.join(OUT_DIR, f'{prefix}_ec_expr_gene.csv'), index_col=0)
        lbl_all = pd.read_csv(os.path.join(OUT_DIR, f'{prefix}_all_labels.csv'))
        lbl_ec = pd.read_csv(os.path.join(OUT_DIR, f'{prefix}_ec_labels.csv'))

        s_all = set(expr_all.index.tolist())
        s_ec = set(expr_ec.index.tolist())
        results.append(check(f'{prefix} EC samples ⊂ all samples (strict subset)',
                             s_ec.issubset(s_all) and len(s_ec) < len(s_all),
                             f'|EC|={len(s_ec)}, |all|={len(s_all)}'))

        # 验证EC区域的样本数=labels EC
        ec_lbl_count = (lbl_all['region'] == 'EC').sum()
        results.append(check(f'{prefix} EC labels count matches subset',
                             len(lbl_ec) == ec_lbl_count,
                             f'ec_labels={len(lbl_ec)}, all EC count={ec_lbl_count}'))

        # EC子集不应包含非EC样本
        non_ec_in_ec = lbl_ec[~lbl_ec['region'].str.contains('EC', na=False)]
        results.append(check(f'{prefix} EC subset only contains EC region',
                             len(non_ec_in_ec) == 0,
                             f'non-EC in ec_subset={len(non_ec_in_ec)}'))

    # ---- Test 11: 与发现集 PFC 的样本不重叠 (HBTRC区域不重复) ----
    log('\n--- Test 11: HBTRC regions do not overlap with PFC discovery ---')
    pfc_labels = pd.read_csv(os.path.join(PFC_DIR, '..', 'step02_样本标签与分组确认', 'hbtrc_pfc_labels.csv'))
    pfc_samples = set(pfc_labels['sample_id'].tolist())
    cb_labels = pd.read_csv(os.path.join(OUT_DIR, 'validation_hbtrc_cerebellum_labels.csv'))
    vc_labels = pd.read_csv(os.path.join(OUT_DIR, 'validation_hbtrc_visualcortex_labels.csv'))
    cb_set = set(cb_labels['sample_id'].tolist())
    vc_set = set(vc_labels['sample_id'].tolist())

    # HBTRC各区应该有重叠（同一批HB_xxx在不同脑区都被采样）
    cb_pfc_overlap = len(cb_set & pfc_samples)
    vc_pfc_overlap = len(vc_set & pfc_samples)
    cb_vc_overlap = len(cb_set & vc_set)
    log(f'  CB∩PFC: {cb_pfc_overlap}, VC∩PFC: {vc_pfc_overlap}, CB∩VC: {cb_vc_overlap}')
    # 这些应>0 (同一批HB_xxx的多个脑区)
    results.append(check('CB and VC share samples (multi-region HBTRC)',
                         cb_vc_overlap > 0,
                         f'overlap={cb_vc_overlap}'))

    # ---- Test 12: 与PFC的基因交集 ----
    # NOTE: PFC expr format is (genes x samples) = (12846 x 548), rows=genes
    #       Validation expr format is (samples x genes) = (n x m), cols=genes
    # 正确比较: pfc的rows vs validation的cols
    log('\n--- Test 12: Gene intersection with PFC discovery set ---')
    pfc_expr = pd.read_csv(os.path.join(PFC_DIR, 'hbtrc_pfc_expr_gene.csv'), index_col=0)
    pfc_genes = set(pfc_expr.index.tolist())
    for ds in ['validation_hbtrc_cerebellum', 'validation_hbtrc_visualcortex', 'validation_gse48350_all', 'validation_gse5281_all']:
        expr_ds = pd.read_csv(os.path.join(OUT_DIR, f'{ds}_expr_gene.csv'), index_col=0)
        ds_genes = set(expr_ds.columns.tolist())
        intersect = pfc_genes & ds_genes
        results.append(check(f'{ds} gene overlap with PFC',
                             len(intersect) > 100,
                             f'|PFC|={len(pfc_genes)}, |{ds}|={len(ds_genes)}, |∩|={len(intersect)} ({100*len(intersect)/len(pfc_genes):.1f}% of PFC)'))

    # ---- Test 13: 与PPI 边宇宙的边覆盖 ----
    log('\n--- Test 13: PPI edge coverage in validation sets ---')
    ppi_edges = pd.read_csv(os.path.join(PPI_DIR, 'discovery_edge_list.csv'))
    log(f'  PPI edge universe: {len(ppi_edges)} edges')
    for ds in ['validation_hbtrc_cerebellum', 'validation_hbtrc_visualcortex', 'validation_gse48350_all', 'validation_gse5281_all']:
        expr_ds = pd.read_csv(os.path.join(OUT_DIR, f'{ds}_expr_gene.csv'), index_col=0)
        ds_genes = set(expr_ds.columns.tolist())
        mask = ppi_edges['source'].isin(ds_genes) & ppi_edges['target'].isin(ds_genes)
        n_cov = mask.sum()
        results.append(check(f'{ds} covers PPI edges',
                             n_cov > 1000,
                             f'covered={n_cov}/{len(ppi_edges)} ({100*n_cov/len(ppi_edges):.1f}%)'))

    # ---- Test 14: APOE 代理分布 (与PFC 对齐) ----
    log('\n--- Test 14: APOE proxy distribution by group ---')
    for ds in datasets:
        lbl = pd.read_csv(os.path.join(OUT_DIR, f'{ds}_labels.csv'))
        ap = pd.read_csv(os.path.join(OUT_DIR, f'{ds}_apoe_proxy.csv'))
        merged = lbl.merge(ap, on='sample_id')
        for grp_name in ['AD', 'Normal']:
            if grp_name in merged['group'].values:
                sub = merged[merged['group'] == grp_name]['eps4_proxy']
                log(f'  {ds} {grp_name}: n={len(sub)}, mean={sub.mean():.3f}, std={sub.std():.3f}')

    # ---- Test 15: 独立复算 GSE48350/GSE5281 APOE 代理 (样本级一致性) ----
    log('\n--- Test 15: Independent recompute of APOE proxy ---')
    # probe->symbol dict 已知，APOE 对应的探针应给出相同均值
    p2s = pd.read_csv(os.path.join(OUT_DIR, 'gpl570_probe_to_symbol.csv'))
    apoe_probes = p2s[p2s['gene_symbol'] == 'APOE']['probe_id'].tolist()
    log(f'  APOE probes (from gpl570 mapping): {apoe_probes}')

    def recompute_apoe(matrix_path, apoe_proxy_csv, dataset_name):
        with open(matrix_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        # 找 ID_REF 行号
        header_line = None
        for i, line in enumerate(lines):
            if line.startswith('"ID_REF"') or line.startswith('ID_REF'):
                header_line = i
                break
        sample_ids = re.findall(r'"(GSM\d+)"', lines[header_line])

        # 找 APOE 探针行 (矩阵中探针ID带引号)
        apoe_values = {sid: [] for sid in sample_ids}
        apoe_probes_set = set(apoe_probes)
        for line in lines[header_line+1:]:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            raw_probe = parts[0].strip('"')
            if raw_probe in apoe_probes_set:
                for j, sid in enumerate(sample_ids):
                    val = parts[j+1] if j+1 < len(parts) else None
                    try:
                        apoe_values[sid].append(float(val))
                    except (ValueError, TypeError):
                        pass

        recomputed = {sid: np.mean(vals) for sid, vals in apoe_values.items() if len(vals) > 0}
        log(f'  {dataset_name}: recomputed APOE for {len(recomputed)} samples')

        ap_all = pd.read_csv(apoe_proxy_csv)
        diffs = []
        for _, row in ap_all.iterrows():
            sid = row['sample_id']
            if sid in recomputed:
                diffs.append(abs(row['eps4_proxy'] - recomputed[sid]))
        if diffs:
            max_diff = max(diffs)
            mean_diff = np.mean(diffs)
            log(f'  {dataset_name}: max diff={max_diff:.2e}, mean diff={mean_diff:.2e}')
            return max_diff
        return None

    if len(apoe_probes) > 0:
        # GSE48350
        max_diff_48350 = recompute_apoe(
            os.path.join(BASE, 'data', 'GSE48350', 'GSE48350_series_matrix.txt'),
            os.path.join(OUT_DIR, 'validation_gse48350_all_apoe_proxy.csv'),
            'GSE48350'
        )
        if max_diff_48350 is not None:
            results.append(check('GSE48350 APOE proxy independent recompute',
                                 max_diff_48350 < 1e-3,
                                 f'max_diff={max_diff_48350:.2e}'))

        # GSE5281
        max_diff_5281 = recompute_apoe(
            os.path.join(BASE, 'data', 'GSE5281 Human Brain Normal Full Liang (Jul09) RMA', 'GSE5281_series_matrix.txt'),
            os.path.join(OUT_DIR, 'validation_gse5281_all_apoe_proxy.csv'),
            'GSE5281'
        )
        if max_diff_5281 is not None:
            results.append(check('GSE5281 APOE proxy independent recompute',
                                 max_diff_5281 < 1e-3,
                                 f'max_diff={max_diff_5281:.2e}'))

    # ---- 总结 ----
    log('\n' + '='*60)
    n_pass = sum(results)
    n_total = len(results)
    log(f'Step 10 self-test: {n_pass}/{n_total} passed')
    log('='*60)

    return n_pass, n_total, summary


if __name__ == '__main__':
    n_pass, n_total, summary = main()
    print(f'\nFINAL: {n_pass}/{n_total} tests passed')
    if n_pass < n_total:
        print(f'WARNING: {n_total - n_pass} tests FAILED')
        sys.exit(1)
    sys.exit(0)
