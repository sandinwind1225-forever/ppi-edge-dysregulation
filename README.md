# PPI 锚定边上的分子共表达状态扰动 — 项目目录结构

## Step 目录 (按论文 Methods 章节组织)

| Step | Methods | 内容 |
|------|---------|------|
| 01_数据读取与表达矩阵构建 | 2.1 | 数据读取(GN367/GN368)、样本标签、探针到基因映射、Z-scoring |
| 02_PPI边宇宙构建 | 2.2 | STRING v11.5 high-confidence PPI edges (score>=0.70, 175,263 edges) |
| 03_边级差异共表达FisherZ扫描 | 2.3 | Pearson r + Fisher-z two-sample z-test (AD vs control) |
| 04_APOE表达代理控制 | 2.4 | APOE expression proxy、partial correlation (Gate3)、median-stratified (Gate2) |
| 05_多重检验与候选裁决 | 2.5 | Bonferroni screen、three-gate adjudication、Fisher-combined Top-100 |
| 06_鲁棒性检查 | 2.6 | Spearman rank re-scan、non-parametric bootstrap (B=2000) |
| 07_独立复制与证据分级 | 2.7 | GSE5281/HBTRC CB/HBTRC VC validation、Holm、Tier1-4 |
| 08_枢纽基因与模块分析 | 2.8 | Degree-corrected hubs (Binomial)、Louvain clustering、functional modules |
| 09_细胞类型组成敏感性 | section 3.8 | Five marker-panel scores、global residualisation、survival |
| 10_交叉验证 | section 4.7 | Jansen GWAS/DEG/KEGG hsa05010、degree-matched permutation |
| 11_阳性和阴性对照 | section 3.1/4.7 | Within-control null、GSE48350 ageing positive control、cross-platform |
| 12_统计功效分析 | 2.9 | Fisher-z power curve、Bonferroni vs nominal alpha、sample-size sensitivity |

## 其他目录 (本仓库不含)

| 目录 | 说明 |
|------|------|
| data/ | 原始数据 (HBTRC PFC/CB/VC, GSE5281, GSE48350, STRING, 参考AD队列) — 不纳入仓库 |
| 论文写作/ | 论文草稿、审稿回复、gen_figures_en.py、figures_en/ |
| 数据追溯/ | 数据一致性核查脚本与报告 |
| paper_data_source/ | 论文图表数据追溯 (figure/table/paper.xlsx) |
| archive/ | 未纳入主分析的遗留脚本 (step13-17, SNP data) |

## Data availability

Raw input data are NOT included in this repository (size and data-sharing policy). Obtain them as follows:

| Data | Source | Role |
|------|--------|------|
| HBTRC Agilent microarray (PFC / Cerebellum / Visual Cortex; AD & Normal) | HBTRC cohort (see manuscript Methods 2.1) | main discovery cohort |
| GSE5281 | NCBI GEO | Human Brain Normal (Liang 2009, RMA); replication |
| GSE48350 | NCBI GEO | cross-platform replication / ageing positive control |
| STRING v11.5 PPI | STRING database | high-confidence edges, combined_score >= 0.70 (175,263 edges) |

After downloading, place them under a local data/ directory following the layout expected by 01_数据读取与表达矩阵构建.

## Usage

    pip install -r requirements.txt
    # execute the pipeline in order, step 01 -> 12
    python "01_数据读取与表达矩阵构建/<script>.py"

Each step folder contains a .md describing inputs, outputs and key parameters. Steps run sequentially; intermediate artefacts from one step feed the next.
