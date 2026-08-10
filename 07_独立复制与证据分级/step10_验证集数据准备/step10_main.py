"""Step 10: 验证集数据准备

验证集 = HBTRC Cerebellum (CB) + HBTRC Visual Cortex (VC) + GSE5281

数据流:
  HBTRC (Agilent):
    - 探针级表达矩阵 -> Gene Symbol (已有 step04 流程)
    - 标签: HB_xxx 去掉 _AD/_N 后与 sample_labels.csv 对齐 (PFC 已有, CB/VC 共用同套标签)
    - APOE 代理: APOE 探针表达均值

  GSE5281 (Affymetrix HG-U133 Plus 2.0):
    - 探针级表达矩阵 -> Gene Symbol (gpl570_probe_to_symbol.csv)
    - 标签: 疾病状态 (normal/alzheimer) + 脑区
    - APOE 代理: APOE 探针表达均值

输出 (每个数据集独立):
  - validation_<NAME>_expr_gene.csv
  - validation_<NAME>_labels.csv
  - validation_<NAME>_apoe_proxy.csv
  - validation_<NAME>_gene2probe.csv (探针-基因映射记录)
"""
import os
import sys
import time
import re
import gzip
import json
import numpy as np
import pandas as pd

BASE = r'g:\My code\20260729 PPI 锚定边上的分子共表达状态扰动'
OUT_DIR = os.path.join(BASE, 'step10_验证集数据准备')
START_TIME = time.time()


def log(msg):
    elapsed = time.time() - START_TIME
    print(f'[{elapsed:7.1f}s] {msg}', flush=True)


# -------------------------------------------------------------
# 1. HBTRC datasets (Agilent, same platform as PFC)
# -------------------------------------------------------------
def load_hbtrc_region(name, ad_path, no_path, sample_labels_df):
    """Load HBTRC region (cerebellum/visual cortex), Agilent format.
    Returns (expr_gene_df, labels_df, apoe_proxy_df, gene2probe_record_df)
    """
    log(f'=== Loading HBTRC {name} ===')
    # Agilent files: skip 33 header lines, tab-separated
    log(f'  Reading AD file: {os.path.basename(ad_path)}')
    df_ad = pd.read_csv(ad_path, sep='\t', skiprows=33, low_memory=False)
    log(f'  AD shape: {df_ad.shape}, sample cols: {sum(c.startswith("HB_") for c in df_ad.columns)}')
    log(f'  Reading Normal file: {os.path.basename(no_path)}')
    df_no = pd.read_csv(no_path, sep='\t', skiprows=33, low_memory=False)
    log(f'  Normal shape: {df_no.shape}, sample cols: {sum(c.startswith("HB_") for c in df_no.columns)}')

    # Identify sample columns and metadata columns
    meta_cols = ['ProbeSet', 'Gene Symbol', 'Chr', 'Mb', 'Gene Id', 'Strand Gene',
                 'Blat Mb Start', 'Blat Mb End', 'Description', 'Aliases', 'Blat Sequence',
                 'UniGeneId', 'OMIM', 'HomoloGeneID']
    sample_cols_ad = [c for c in df_ad.columns if c.startswith('HB_') and c.endswith('_AD')]
    sample_cols_no = [c for c in df_no.columns if c.startswith('HB_') and c.endswith('_N')]
    log(f'  AD samples: {len(sample_cols_ad)}, Normal samples: {len(sample_cols_no)}')

    # Combine: stack by row (genes)
    df_ad_sub = df_ad[meta_cols + sample_cols_ad].copy()
    df_ad_sub = df_ad_sub.rename(columns={c: c for c in sample_cols_ad})
    df_no_sub = df_no[meta_cols + sample_cols_no].copy()
    df_no_sub = df_no_sub.rename(columns={c: c for c in sample_cols_no})

    # Need consistent column order
    common = [c for c in meta_cols if c in df_ad_sub.columns and c in df_no_sub.columns]
    df_all = pd.concat([
        df_ad_sub[common + sample_cols_ad],
        df_no_sub[common + sample_cols_no]
    ], ignore_index=True)
    log(f'  Combined probe-level matrix: {df_all.shape}')

    # Filter to probes with Gene Symbol
    df_all = df_all[df_all['Gene Symbol'].notna() & (df_all['Gene Symbol'] != '') & (df_all['Gene Symbol'] != 'None')]
    log(f'  After filter (gene symbol not empty): {df_all.shape}')

    # Aggregate probes to gene level (mean of multiple probes per gene)
    sample_cols = sample_cols_ad + sample_cols_no
    gene_expr = df_all.groupby('Gene Symbol')[sample_cols].mean()
    log(f'  Gene-level expression: {gene_expr.shape}')

    # Build labels
    label_map = dict(zip(sample_labels_df['Sample'], sample_labels_df['Label']))
    labels = []
    n_unknown = 0
    for s in sample_cols:
        # s is like 'HB_045_AD' or 'HB_023_N'
        if s in label_map:
            lbl = label_map[s]
            grp = 'AD' if lbl == 1 else 'Normal'
        else:
            # Infer from suffix if not in PFC labels (e.g. sample was used in CB/VC but not PFC)
            if s.endswith('_AD'):
                lbl = 1
                grp = 'AD'
            elif s.endswith('_N'):
                lbl = 0
                grp = 'Normal'
            else:
                lbl = -1
                grp = 'Unknown'
            n_unknown += 1
        labels.append({'sample_id': s, 'group': grp, 'label': lbl})
    if n_unknown > 0:
        log(f'  Note: {n_unknown} samples inferred from filename (not in PFC labels)')
    labels_df = pd.DataFrame(labels)
    log(f'  Labels: AD={sum(labels_df["label"]==1)}, Normal={sum(labels_df["label"]==0)}')

    # APOE proxy
    if 'APOE' in gene_expr.index:
        apoe_expr = gene_expr.loc['APOE']
        apoe_df = pd.DataFrame({
            'sample_id': apoe_expr.index,
            'eps4_proxy': apoe_expr.values
        })
        log(f'  APOE proxy: {len(apoe_df)} samples, range [{apoe_df["eps4_proxy"].min():.3f}, {apoe_df["eps4_proxy"].max():.3f}]')
    else:
        log(f'  WARNING: APOE not in gene_expr!')
        apoe_df = pd.DataFrame(columns=['sample_id', 'eps4_proxy'])

    # Probe mapping record
    gene2probe = df_all.groupby('Gene Symbol').size().reset_index(name='n_probes')

    return gene_expr.T, labels_df, apoe_df, gene2probe  # Transpose so rows=samples, cols=genes


# -------------------------------------------------------------
# 2. GSE5281 (Affymetrix HG-U133 Plus 2.0)
# -------------------------------------------------------------
def load_gse5281(matrix_path, probe2symbol_csv, regions_filter=None):
    """Load GSE5281 expression matrix, map probes to gene symbols, build labels.

    regions_filter: list of brain regions to include. If None, use all samples.
    """
    log(f'=== Loading GSE5281 ===')
    log(f'  Reading series matrix (74 MB)...')

    # Series matrix: skip lines starting with '!' until ID_REF
    # Format: tab-separated, ID_REF + 161 samples
    df = pd.read_csv(matrix_path, sep='\t', comment='!', header=0, skiprows=70, nrows=5)
    log(f'  Initial check shape: {df.shape}')
    log(f'  Columns preview: {list(df.columns[:5])}')

    # Actually read with proper settings
    # Find the line with ID_REF
    with open(matrix_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if line.startswith('"ID_REF"') or line.startswith('ID_REF'):
                header_line = i
                break

    df = pd.read_csv(matrix_path, sep='\t', skiprows=header_line)
    log(f'  Loaded: {df.shape}')

    # First column is ID_REF (probe ID)
    df = df.rename(columns={df.columns[0]: 'probe_id'})
    sample_cols = [c for c in df.columns if c.startswith('GSM')]
    log(f'  Samples: {len(sample_cols)}')

    # Probe-to-symbol mapping
    p2s = pd.read_csv(probe2symbol_csv)
    p2s_dict = dict(zip(p2s['probe_id'], p2s['gene_symbol']))
    log(f'  Probe->symbol dict: {len(p2s_dict)}')

    # Map probes
    df['gene_symbol'] = df['probe_id'].map(p2s_dict)
    n_mapped = df['gene_symbol'].notna().sum()
    log(f'  Probes mapped to gene: {n_mapped}/{len(df)}')

    # Aggregate multiple probes to gene (mean)
    df_mapped = df.dropna(subset=['gene_symbol'])
    gene_expr = df_mapped.groupby('gene_symbol')[sample_cols].mean()
    log(f'  Gene-level matrix: {gene_expr.shape}')

    # Build labels by parsing series matrix metadata
    log(f'  Reading metadata for labels...')
    with open(matrix_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    # Find disease state, source name, sample title
    ds_line = None
    region_line = None
    title_line = None
    for i, line in enumerate(lines):
        if 'Disease State' in line and ds_line is None:
            ds_line = i
        if 'Sample_source_name_ch1' in line and region_line is None:
            region_line = i
        if 'Sample_title' in line and title_line is None:
            title_line = i

    sample_ids = re.findall(r'"(GSM\d+)"', lines[header_line])
    log(f'  Sample IDs in header: {len(sample_ids)}')

    disease_states = re.findall(r'"([^"]+)"', lines[ds_line])
    regions_raw = re.findall(r'"([^"]+)"', lines[region_line])
    titles = re.findall(r'"([^"]+)"', lines[title_line])

    log(f'  Disease states: {len(disease_states)}, Regions: {len(regions_raw)}, Titles: {len(titles)}')

    # Build labels dataframe
    rows = []
    for i, sample_id in enumerate(sample_ids):
        ds = disease_states[i] if i < len(disease_states) else ''
        is_ad = 'alzheimer' in ds.lower() or ' ad' in ds.lower() or ds.lower().rstrip().endswith('ad')
        is_normal = 'normal' in ds.lower()
        if is_ad:
            disease = 'AD'
            lbl = 1
        elif is_normal:
            disease = 'Normal'
            lbl = 0
        else:
            disease = 'Unknown'
            lbl = -1

        # Parse region
        region_str = regions_raw[i] if i < len(regions_raw) else ''
        m = re.search(r'brain,\s*([^"]+)', region_str)
        region = m.group(1).strip() if m else ''

        # Normalize region names
        region_norm = region.lower()
        if 'entorhinal' in region_norm:
            region_short = 'EC'
        elif 'hippocampus' in region_norm:
            region_short = 'HIP'
        elif 'middle temporal' in region_norm or 'medial temporal' in region_norm:
            region_short = 'MTG'
        elif 'posterior cingulate' in region_norm:
            region_short = 'PC'
        elif 'superior frontal' in region_norm:
            region_short = 'SFG'
        elif 'primary visual' in region_norm:
            region_short = 'VC'
        else:
            region_short = region

        rows.append({
            'sample_id': sample_id,
            'group': disease,
            'label': lbl,
            'region': region_short,
            'title': titles[i] if i < len(titles) else ''
        })

    labels_df = pd.DataFrame(rows)
    log(f'  Labels: AD={int(sum(labels_df["label"]==1))}, Normal={int(sum(labels_df["label"]==0))}, Unknown={int(sum(labels_df["label"]==-1))}')
    log(f'  Region distribution:\n{labels_df.groupby(["region","group"]).size().to_string()}')

    # Filter by regions if specified
    if regions_filter is not None:
        labels_df = labels_df[labels_df['region'].isin(regions_filter)].copy()
        log(f'  After region filter {regions_filter}: {len(labels_df)} samples')
        # Filter expression matrix and APOE proxy to those samples
        keep_samples = labels_df['sample_id'].tolist()
        gene_expr = gene_expr[keep_samples]
        log(f'  Gene expression filtered to {gene_expr.shape}')

    # APOE proxy
    if 'APOE' in gene_expr.index:
        apoe_expr = gene_expr.loc['APOE']
        apoe_df = pd.DataFrame({
            'sample_id': apoe_expr.index,
            'eps4_proxy': apoe_expr.values
        })
        log(f'  APOE proxy: {len(apoe_df)} samples, range [{apoe_df["eps4_proxy"].min():.3f}, {apoe_df["eps4_proxy"].max():.3f}]')
    else:
        log(f'  WARNING: APOE not in gene_expr!')
        apoe_df = pd.DataFrame(columns=['sample_id', 'eps4_proxy'])

    # Probe mapping record
    n_probes_per_gene = df_mapped.groupby('gene_symbol').size().reset_index(name='n_probes')

    return gene_expr.T, labels_df, apoe_df, n_probes_per_gene  # Transpose for consistency


# -------------------------------------------------------------
# 2b. GSE48350 (Affymetrix HG-U133 Plus 2.0)
# -------------------------------------------------------------
def load_gse48350(matrix_path, probe2symbol_csv, regions_filter=None):
    """Load GSE48350 expression matrix, map probes to gene symbols, build labels.

    GSE48350 metadata structure (6 !Sample_characteristics_ch1 rows):
      Row 0: individual (first N samples only, format 'individual: ID, C/AA')
      Row 1: brain region (first N samples only, format 'brain region: ...')
      Rows 2-5: gender/age/braak/apoe/mmse (mixed; not used for grouping)
    Only samples with a valid individual label are retained.

    regions_filter: list of brain regions to include. If None, use all labeled samples.
    """
    log(f'=== Loading GSE48350 ===')
    log(f'  Reading series matrix...')

    # Find header line
    with open(matrix_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    header_line = None
    for i, line in enumerate(lines):
        if line.startswith('"ID_REF"') or line.startswith('ID_REF'):
            header_line = i
            break

    df = pd.read_csv(matrix_path, sep='\t', skiprows=header_line)
    log(f'  Loaded: {df.shape}')

    # First column is ID_REF (probe ID)
    df = df.rename(columns={df.columns[0]: 'probe_id'})
    sample_cols = [c for c in df.columns if c.startswith('GSM')]
    log(f'  Samples in matrix: {len(sample_cols)}')

    # Probe-to-symbol mapping (same GPL570 platform as GSE5281)
    p2s = pd.read_csv(probe2symbol_csv)
    p2s_dict = dict(zip(p2s['probe_id'], p2s['gene_symbol']))
    log(f'  Probe->symbol dict: {len(p2s_dict)}')

    df['gene_symbol'] = df['probe_id'].map(p2s_dict)
    n_mapped = df['gene_symbol'].notna().sum()
    log(f'  Probes mapped to gene: {n_mapped}/{len(df)}')

    df_mapped = df.dropna(subset=['gene_symbol'])
    gene_expr = df_mapped.groupby('gene_symbol')[sample_cols].mean()
    log(f'  Gene-level matrix: {gene_expr.shape}')

    # Build labels by parsing !Sample_characteristics_ch1 rows
    log(f'  Reading metadata for labels...')
    char_lines = [l for l in lines if l.startswith('!Sample_characteristics_ch1')]
    log(f'  Characteristics lines: {len(char_lines)}')

    # Parse each characteristics row
    char_vals = []
    for l in char_lines:
        parts = l.strip().split('\t')[1:]
        char_vals.append([p.strip('"').strip() for p in parts])

    sample_ids = re.findall(r'"(GSM\d+)"', lines[header_line])

    # Determine which samples have valid individual labels
    # Row 0 contains 'individual: ID, C/AA' for labeled samples, then other fields for unlabeled
    individual_vals = char_vals[0]
    region_vals = char_vals[1] if len(char_vals) > 1 else [''] * len(sample_ids)

    region_map = {
        'superior frontal gyrus': 'SFG',
        'postcentral gyrus': 'PCG',
        'post-central gyrus': 'PCG',
        'hippocampus': 'HIP',
        'entorhinal cortex': 'EC'
    }

    rows = []
    n_labeled = 0
    for i, sample_id in enumerate(sample_ids):
        ind = individual_vals[i] if i < len(individual_vals) else ''
        if not ind.lower().startswith('individual:'):
            continue  # skip unlabeled samples
        n_labeled += 1
        # group is the last segment after comma: C=Control/Normal, AA=Alzheimer's Disease
        group_raw = ind.split(',')[-1].strip().upper()
        if group_raw == 'C':
            disease = 'Normal'
            lbl = 0
        elif group_raw == 'AA':
            disease = 'AD'
            lbl = 1
        else:
            disease = 'Unknown'
            lbl = -1

        # region
        region_str = region_vals[i] if i < len(region_vals) else ''
        region_clean = re.sub(r'^brain region:\s*', '', region_str, flags=re.IGNORECASE)
        region_short = region_map.get(region_clean.lower(), region_clean)

        rows.append({
            'sample_id': sample_id,
            'group': disease,
            'label': lbl,
            'region': region_short,
            'individual_info': ind
        })

    labels_df = pd.DataFrame(rows)
    log(f'  Labeled samples: {n_labeled}')
    log(f'  Labels: AD={int(sum(labels_df["label"]==1))}, Normal={int(sum(labels_df["label"]==0))}, Unknown={int(sum(labels_df["label"]==-1))}')
    log(f'  Region distribution:\n{labels_df.groupby(["region","group"]).size().to_string()}')

    # Filter expression matrix to labeled samples (GSE48350 has unlabeled samples in matrix)
    keep_samples = labels_df['sample_id'].tolist()
    gene_expr = gene_expr[keep_samples]
    log(f'  Gene expression filtered to labeled samples: {gene_expr.shape}')

    # Filter by regions if specified
    if regions_filter is not None:
        labels_df = labels_df[labels_df['region'].isin(regions_filter)].copy()
        log(f'  After region filter {regions_filter}: {len(labels_df)} samples')
        keep_samples = labels_df['sample_id'].tolist()
        gene_expr = gene_expr[keep_samples]
        log(f'  Gene expression filtered to {gene_expr.shape}')

    # APOE proxy
    if 'APOE' in gene_expr.index:
        apoe_expr = gene_expr.loc['APOE']
        apoe_df = pd.DataFrame({
            'sample_id': apoe_expr.index,
            'eps4_proxy': apoe_expr.values
        })
        log(f'  APOE proxy: {len(apoe_df)} samples, range [{apoe_df["eps4_proxy"].min():.3f}, {apoe_df["eps4_proxy"].max():.3f}]')
    else:
        log(f'  WARNING: APOE not in gene_expr!')
        apoe_df = pd.DataFrame(columns=['sample_id', 'eps4_proxy'])

    n_probes_per_gene = df_mapped.groupby('gene_symbol').size().reset_index(name='n_probes')

    return gene_expr.T, labels_df, apoe_df, n_probes_per_gene


# -------------------------------------------------------------
# 3. Main
# -------------------------------------------------------------
def main():
    log('Step 10: 验证集数据准备')
    log('=' * 60)

    # Load sample labels
    sample_labels_df = pd.read_csv(os.path.join(BASE, 'data', 'other', 'sample_labels.csv'))
    log(f'Loaded sample_labels.csv: {len(sample_labels_df)} entries')

    # ---- HBTRC Cerebellum ----
    cb_expr, cb_labels, cb_apoe, cb_probe = load_hbtrc_region(
        'cerebellum',
        os.path.join(BASE, 'data', 'AD-HBTRC-MLC Human Cerebellum Agilent AD (Jun11) mlratio', 'GN362_MeanDataAnnotated_rev081815.txt'),
        os.path.join(BASE, 'data', 'Normal-HBTRC-MLC Human Cerebellum Agilent Normal (Jun11) mlratio', 'GN361_MeanDataAnnotated_rev081815.txt'),
        sample_labels_df
    )
    cb_expr.to_csv(os.path.join(OUT_DIR, 'validation_hbtrc_cerebellum_expr_gene.csv'))
    cb_labels.to_csv(os.path.join(OUT_DIR, 'validation_hbtrc_cerebellum_labels.csv'), index=False)
    cb_apoe.to_csv(os.path.join(OUT_DIR, 'validation_hbtrc_cerebellum_apoe_proxy.csv'), index=False)
    cb_probe.to_csv(os.path.join(OUT_DIR, 'validation_hbtrc_cerebellum_gene2probe.csv'), index=False)
    log(f'  Saved HBTRC Cerebellum outputs')

    # ---- HBTRC Visual Cortex ----
    vc_expr, vc_labels, vc_apoe, vc_probe = load_hbtrc_region(
        'visual_cortex',
        os.path.join(BASE, 'data', 'AD-HBTRC-MLC Human Visual Cortex Agilent AD (Jun11) mlratio', 'GN365_MeanDataAnnotated_rev081815.txt'),
        os.path.join(BASE, 'data', 'Normal-HBTRC-MLC Human Visual Cortex Agilent Normal (Jun11) mlratio', 'GN364_MeanDataAnnotated_rev081815.txt'),
        sample_labels_df
    )
    vc_expr.to_csv(os.path.join(OUT_DIR, 'validation_hbtrc_visualcortex_expr_gene.csv'))
    vc_labels.to_csv(os.path.join(OUT_DIR, 'validation_hbtrc_visualcortex_labels.csv'), index=False)
    vc_apoe.to_csv(os.path.join(OUT_DIR, 'validation_hbtrc_visualcortex_apoe_proxy.csv'), index=False)
    vc_probe.to_csv(os.path.join(OUT_DIR, 'validation_hbtrc_visualcortex_gene2probe.csv'), index=False)
    log(f'  Saved HBTRC Visual Cortex outputs')

    # ---- GSE48350 ----
    gse48350_matrix = os.path.join(BASE, 'data', 'GSE48350', 'GSE48350_series_matrix.txt')
    p2s_csv = os.path.join(OUT_DIR, 'gpl570_probe_to_symbol.csv')

    # Save all labeled samples (173 with individual/group info)
    gse48350_expr_all, gse48350_labels_all, gse48350_apoe_all, gse48350_probe_all = load_gse48350(gse48350_matrix, p2s_csv, regions_filter=None)
    gse48350_expr_all.to_csv(os.path.join(OUT_DIR, 'validation_gse48350_all_expr_gene.csv'))
    gse48350_labels_all.to_csv(os.path.join(OUT_DIR, 'validation_gse48350_all_labels.csv'), index=False)
    gse48350_apoe_all.to_csv(os.path.join(OUT_DIR, 'validation_gse48350_all_apoe_proxy.csv'), index=False)
    gse48350_probe_all.to_csv(os.path.join(OUT_DIR, 'validation_gse48350_all_gene2probe.csv'), index=False)
    log(f'  Saved GSE48350 (all labeled) outputs')

    # EC subset: derived from all by filtering
    ec_mask48350 = gse48350_labels_all['region'] == 'EC'
    ec_labels48350 = gse48350_labels_all[ec_mask48350].copy().reset_index(drop=True)
    ec_samples48350 = ec_labels48350['sample_id'].tolist()
    ec_expr48350 = gse48350_expr_all.loc[ec_samples48350]
    ec_apoe48350 = gse48350_apoe_all[gse48350_apoe_all['sample_id'].isin(ec_samples48350)].copy()
    log(f'  EC subset derived from full: {ec_expr48350.shape}, {len(ec_labels48350)} labels, {len(ec_apoe48350)} APOE')
    ec_expr48350.to_csv(os.path.join(OUT_DIR, 'validation_gse48350_ec_expr_gene.csv'))
    ec_labels48350.to_csv(os.path.join(OUT_DIR, 'validation_gse48350_ec_labels.csv'), index=False)
    ec_apoe48350.to_csv(os.path.join(OUT_DIR, 'validation_gse48350_ec_apoe_proxy.csv'), index=False)
    gse48350_probe_all.to_csv(os.path.join(OUT_DIR, 'validation_gse48350_ec_gene2probe.csv'), index=False)
    log(f'  Saved GSE48350 (EC subset) outputs')

    # ---- GSE5281 ----
    gse_matrix = os.path.join(BASE, 'data', 'GSE5281 Human Brain Normal Full Liang (Jul09) RMA', 'GSE5281_series_matrix.txt')

    # Save all 161 samples first (full dataset)
    gse_expr_all, gse_labels_all, gse_apoe_all, gse_probe_all = load_gse5281(gse_matrix, p2s_csv, regions_filter=None)
    gse_expr_all.to_csv(os.path.join(OUT_DIR, 'validation_gse5281_all_expr_gene.csv'))
    gse_labels_all.to_csv(os.path.join(OUT_DIR, 'validation_gse5281_all_labels.csv'), index=False)
    gse_apoe_all.to_csv(os.path.join(OUT_DIR, 'validation_gse5281_all_apoe_proxy.csv'), index=False)
    gse_probe_all.to_csv(os.path.join(OUT_DIR, 'validation_gse5281_all_gene2probe.csv'), index=False)
    log(f'  Saved GSE5281 (all regions) outputs')

    # EC subset: derived from all by filtering (avoid reloading 74MB matrix)
    ec_mask = gse_labels_all['region'] == 'EC'
    ec_labels = gse_labels_all[ec_mask].copy().reset_index(drop=True)
    ec_samples = ec_labels['sample_id'].tolist()
    ec_expr = gse_expr_all.loc[ec_samples]
    ec_apoe = gse_apoe_all[gse_apoe_all['sample_id'].isin(ec_samples)].copy()
    log(f'  EC subset derived from full: {ec_expr.shape}, {len(ec_labels)} labels, {len(ec_apoe)} APOE')
    ec_expr.to_csv(os.path.join(OUT_DIR, 'validation_gse5281_ec_expr_gene.csv'))
    ec_labels.to_csv(os.path.join(OUT_DIR, 'validation_gse5281_ec_labels.csv'), index=False)
    ec_apoe.to_csv(os.path.join(OUT_DIR, 'validation_gse5281_ec_apoe_proxy.csv'), index=False)
    gse_probe_all.to_csv(os.path.join(OUT_DIR, 'validation_gse5281_ec_gene2probe.csv'), index=False)
    log(f'  Saved GSE5281 (EC subset) outputs')

    log('=' * 60)
    log('Step 10 done.')


if __name__ == '__main__':
    main()
