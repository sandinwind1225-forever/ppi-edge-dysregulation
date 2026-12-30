# JAD analysis A

This directory accompanies *A PPI-Anchored Framework for Prioritising Differential Co-expression in Alzheimer’s Disease*. It records the analysis used for the revised manuscript, including the corrected GSE48350 diagnosis assignment.

## Results

| File | Contents |
| --- | --- |
| `results/Table_S1_Top_100.csv` | The 100 ranked edges, regional correlations, and tier assignments |
| `results/Table_S2_Primary_candidates.csv` | All 1,231 primary candidate edges in rank order |
| `results/Table_S3_Scan_checks.csv` | Published summaries of the base scan, label permutations, and DGCA-type comparison |
| `results/Table_1_Tier_1.csv` | All 24 Tier 1 edges, regional statistics, and bootstrap intervals |
| `results/analysis_checks/` | Aggregate results for gate omission, regional backgrounds, network and marker-score analyses, and external cohorts and gene sets |
| `SHA256SUMS.txt` | File checksums for this release |

### Verify the supplied results

Run `python verify_release.py` from this directory with Python 3.11 or later. The check uses only the Python standard library. It verifies the package files, 1,231 candidates, the four tiers (24/36/32/8), agreement between the Top 100 and Table 1, and the nine Tier 1 edges with marginal bootstrap intervals excluding zero in all three regions.

### Analysis and data access

Gate 2 in the primary analysis requires agreement in direction between the lower and higher APOE-expression strata. The comparison between the lower stratum and the full cohort is a sensitivity analysis. With the other filters held fixed, omitting Gate 2 and using the alternate direction rule both yield the same 2,609 edges in this dataset. The 24 Tier 1 edges meet concordance and nominal significance criteria in two additional HBTRC regions with donor overlap. External cohort comparisons are exploratory.

`01_inputs/input_manifest.json` and `04_network_and_external_validation/extra_inputs.json` list the paths and checksums for analysis inputs. Full recomputation starts from versioned gene-level inputs and archived analysis intermediates. Obtain controlled HBTRC inputs through the data resource and applicable access agreements. Retrieve the [GSE118553 expression matrix](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE118nnn/GSE118553/matrix/GSE118553_series_matrix.txt.gz) separately and save it as `GSE118553_full.gz` in the public matrix directory supplied to the runner. The bundled `GPL10558_symbols.tsv` contains the platform mapping used by the analysis. The manifests use English paths under the analysis input root. The runner also accepts the original input directory layout by locating each file by name and verifying its SHA-256 checksum. The manifests include the archived project tables used for comparison.

From this directory, install the versions used for the recomputation and run the pipeline against the authorised inputs.

```sh
python -m pip install -r requirements.txt
python reproduce.py --data-root PATH_TO_VERSIONED_INPUTS --public-dir PATH_TO_GEO_MATRIX
```

The runner writes phase-specific output directories and generated figures. Start each complete rerun from a fresh copy of this directory. Figure S1 and Figure S2 use the previously generated control and power analyses. The archived 1,000 label permutations apply to the base discovery scan.
