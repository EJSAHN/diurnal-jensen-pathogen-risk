# Temporal averaging bias in thermal pathogen-risk projections rivals multi-model spread

**Authors:** Ezekiel Ahn<sup>1,*</sup>, Insuck Baek<sup>2</sup>, Moon S. Kim<sup>2</sup>, Seunghyun Lim<sup>1</sup>, Sunchung Park<sup>1</sup>, Lyndel W. Meinhardt<sup>1</sup>, and Clint Magill<sup>3</sup>  
<sup>1</sup>Sustainable Perennial Crops Laboratory, USDA-ARS, Beltsville, MD 20705, USA  
<sup>2</sup>Environmental Microbial and Food Safety Laboratory, USDA-ARS, Beltsville, MD 20705, USA  
<sup>3</sup>Department of Plant Pathology and Microbiology, Texas A&M University, College Station, TX 77843, USA  
<sup>*</sup>Corresponding author: `ezekiel.ahn@usda.gov`

> **Archive note:** This repository hosts the complete reproducible codebase, configuration, source-provenance ledgers, pre-analysis protocol, frozen R4 numerical summaries, and verification tests for peer review. The `v1.0.0` release is permanently archived on Zenodo: https://doi.org/10.5281/zenodo.24668179.

---

## 1. Scientific Summary & Author-Approved R4 Panel

- **Source-audited panel (`51 -> 47 -> 43 / 9 crops / 68 pairs`):** All 51 legacy Togashi/Chaloner pathogen entries matched to CropGRIDS cropland were audited against 474 matched digitized Togashi records (`data/source_audit/R4_CARDINAL_SOURCE_RECORDS.csv`) and targeted primary literature. Four entries were excluded (`{29, 40, 49, 50}`), four were retained strictly as function-only exposure benchmarks (`{0, 23, 36, 38}`), leaving **47 retained functions** (**43 crop-attributed**: 24 IN, 19 SG across 9 crops = 68 pairs; 8 annual crops = 66 pairs; 0 coffee pairs).
- **Author sign-off & English provenance ledger:** The frozen Ceres input file `ceres_packages/CODE2_v202_posthoc_r4/inputs/PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv` (and the associated Ceres run verdict JSONs) retains the run-time placeholder `author_decision = PENDING_AUTHOR_REVIEW` and Korean audit notes; that field is never used in numerical computation. The corresponding author's complete English provenance rationale and final approval record for all 51 rows are documented in **`ceres_packages/CODE2_v202_posthoc_r4/inputs/PANEL_DECISIONS_51_EN.csv`** (verified programmatically against the frozen CSV in `tests/run_smoke_test.py`).
- **Separation of historical v3 vs final R4 inputs:** `hpc/era5_1h_truth/inputs/PATHOGEN_51_PANEL_DECISION.csv` is the historical upstream v3 48-curve streaming input used on Ceres to generate the saved 1-hourly ERA5 annual arrays; final R4 results drop record 29 (`Ustilago tritici`) and lock the fixed-24h mask via `ceres_packages/CODE2_v202_posthoc_r4/resummarize_era5_1h_r4.py` using `PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv`.
- **Headline R4 results:** Across eight 3-hourly CMIP6 models (1985–2014 vs 2071–2100), monthly averaging produces ΔMAE = **0.0386** (**0.91×** raw SSP5-8.5 inter-GCM SD; **1.01×** raw SSP2-4.5; **1.41×** and **1.57×** after ERA5 bias correction on common support) and reverses trend signs for **5.84%** of strong-consensus curves (wheat 13.0%, barley 15.5%). Native-daily GC3-M cuts monthly projection error by **94.7%** (**0.048×** SD) and 30-year 1-h ERA5 error by **95.1%** (**0.0024**, local solar day). Daily `Cov(r(T), g(RH))` increases in **8/8 GCMs across all 32 evaluated model-level combinations**.

---

## 2. Quickstart: Offline Smoke Test & Verification (~15–30 seconds)

### Environment setup

`environment.yml` and `requirements.txt` specify portable minimum version bounds for local verification and analysis; the locked HPC Python runtime used on USDA-ARS SCINet Ceres is provisioned separately via `hpc/code2_v202/setup_tools.sh`.

```bash
conda env create -f environment.yml
conda activate diurnal-jensen-pathogen-risk
# Or with pip (Python 3.10-3.12):
# pip install -r requirements.txt
```

### Run the portable smoke test & integrity suite

```bash
python tests/run_smoke_test.py
# Include isolated clean-room manuscript rebuild check (cross-platform LF/CRLF safe):
python tests/run_smoke_test.py --rebuild-manuscript
```

`tests/run_smoke_test.py` verifies:
1. Preflight checks for required config, manifests, station matching JSON, strict raw verifier (`compare_v201_v202_raw_v2.py`), and ERA5 v3 runner CLI (`--help`).
2. Python syntax compilation (`py_compile`) across all `.py` scripts in the repository.
3. Core analytical & quadrature unit tests (`code/02b_unit_tests.py` [UT1–UT5] and `code/02c_day_window_tests.py`).
4. Synthetic 4-GCM end-to-end R4 post-hoc suite (`ceres_packages/CODE2_v202_posthoc_r4/tests/test_r4_posthoc.py`: 5 synthetic tests covering sentinel zero-leakage, fixed-24h ERA5 resummary, Identity-51 regression + `Inf` rejection, and `verify_r4_outputs.py`; the 6th test requires the large non-bundled v3 ERA5 NPZ and skips cleanly offline).
5. Strict CODE2 bit-for-bit reproducibility verifier test (`hpc/code2_v202/tests/test_reproducibility.py`, always executed) plus the remaining 5 CODE2 HPC test modules (`test_calendar`, `test_worker`, `test_analysis`, `test_control`, `test_integration`, executed automatically whenever `cftime`/`xarray` are installed).
6. Parity between `PANEL_DECISIONS_51_EN.csv` and frozen `PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv` (exact actions, scopes, crop pairs, and function-only flags; zero pending rows; zero Korean text).
7. Synthetic diurnal Jensen sign-reversal and exact hygro-thermal covariance decomposition (`< 1e-14`).
8. SHA-256 verification of all published repository files (`checksums/SHA256SUMS_GITHUB_RELEASE.txt`) and frozen R4 headline invariants.
9. With `--rebuild-manuscript`: isolated execution of `code/19_build_manuscript_r4.py` under both frozen (`study_capture_period`/`pre30d_plus_capture_period`) and producer (`survey_window`/`pre30d_plus_survey`) Kirk window labels, reporting raw byte SHA-256 match, line-ending-normalized text match against `results/FREEZE_MANIFEST_R4_SUBMISSION.json` (`553b4595...`), and exact alias-parity SHA-256 equality.

---

## 3. Figure & Table Provenance Map

| Manuscript Element | Primary Analysis Script(s) | Figure / Table Builder | Frozen Result Input(s) |
|---|---|---|---|
| **Figure 1** (Mechanism & global 1° maps) | `hpc/code2_v202/gcm_worker.py`, `ceres_packages/CODE2_v202_posthoc_r4/analyze_curated47_r4.py` | `code/18_generate_publication_figures_r4.py` | `results/ceres_code2_v202_posthoc_r4/analysis_curated47_r4/global_estimator_rollup_curated47_r4.csv` + Release `v1.0.0` map NPZs (see §5C) |
| **Figure 2 & Table 1** (Estimator hierarchy, Raw vs BC, R4 strata, per-crop) | `ceres_packages/CODE2_v202_posthoc_r4/analyze_curated47_r4.py` | `code/18_generate_publication_figures_r4.py`, `code/19_build_manuscript_r4.py` | `global_estimator_rollup_curated47_r4.csv`, `raw_vs_bc_common_mask_comparison_r4.csv`, `annual_global_sensitivity_curated47_r4.csv`, `function_only_47curves_benchmark_r4.csv`, `per_crop_thermal_summary_curated47_r4.csv` |
| **Figure 3 & Table S2** (1-h ERA5 fixed-24h ref., GHCN-Hourly/Daily, Kirk 657 windows) | `hpc/era5_1h_truth/era5_1h_direct_truth_benchmark_v3.py`, `ceres_packages/CODE2_v202_posthoc_r4/resummarize_era5_1h_r4.py`, `code/11a_match_ghcnh_stations.py`, `code/11a2_upgrade_ghcnh_matches.py`, `code/11_independent_station_benchmark.py`, `code/11b_ghcnd_tmax_tmin_audit.py`, `code/14_kirk_field_disease_validation.py`, `code/16b_kirk_clustered_audit.py` | `code/18_generate_publication_figures_r4.py`, `code/19_build_manuscript_r4.py` | `era5_1h_r4_rollup.csv`, `ghcnh_benchmark_summary.json`, `ghcnd_true_minmax_gc3_audit.csv`, `kirk_validation_summary.json`, `kirk_clustered_and_loso_audit.csv` |
| **Figure 4 & Table S3** (Hygro-thermal covariance & 8/8 GCM shifts) | `hpc/code2_v202/gcm_worker.py`, `ceres_packages/CODE2_v202_posthoc_r4/analyze_curated47_r4.py` | `code/18_generate_publication_figures_r4.py`, `code/19_build_manuscript_r4.py` | `annual_global_hygro_curated47_r4.csv`, `annual_global_hygro_pergcm_agreement_r4.csv`, `per_gcm_hygro_covariance_curated47_r4.csv`, `global_hygro_thermal_covariance_curated47_r4.csv`, `era5_vs_gcm_covariance_rollup_curated47_r4.csv` + Release `v1.0.0` map NPZs |
| **Figure 5 & Table S7** (Bebber 2016 *H. vastatrix* SG/AP & Kirk null audit) | `code/13_colombia_clr_epidemic_hindcast.py`, `code/16_coffee_rust_timeblock_and_central_america.py`, `code/16b_coffee_rust_bebber2016_sg_ap.py`, `code/16b_kirk_clustered_audit.py` | `code/18_generate_publication_figures_r4.py`, `code/19_build_manuscript_r4.py` | `results/empirical_validation_bebber2016/*.csv`, `coffee_rust_bebber2016_validation_summary.json`, `kirk_clustered_and_loso_audit.csv` |
| **Held-out 12-cluster (36-site) × 377-species & raw-grid sensitivity** | `code/00_fetch_sources.py`, `code/01_harmonize_and_lock.py`, `code/03_pilot_calibrate_and_freeze.py`, `code/04_locked_external_validation.py`, `code/04b_run_rawgrid_sensitivity.py`, `code/04c_build_rawgrid_paired_delta.py` | `code/19_build_manuscript_r4.py` | `config.json`, `protocol/preanalysis_protocol.json`, `data/raw/site_catalog_48.csv`, `data/processed/pathogens_species_primary.csv`, `results/headline_summary.json`, `results/open_meteo_rawgrid_*.csv` |
| **Supplementary Tables S1, S4, S5, S6, S8** | `ceres_packages/CODE2_v202_posthoc_r4/analyze_curated47_r4.py`, `hpc/code2_v202/gcm_worker.py` | `code/19_build_manuscript_r4.py` | `PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv`, `PANEL_DECISIONS_51_EN.csv`, `code2_8gcm_manifest.json`, `task_00..07_status.json`, R4 CSVs |

---

## 4. External Data Sources & Preparation (Not Bundled in Git)

| Dataset | Role | Public Source / DOI | Retrieval / Placement |
|---|---|---|---|
| **CMIP6 3-hourly (`tas`, `huss`) & daily (`tas`, `tasmin`, `tasmax`) + `Amon/ps`, `fx/sftlf`** | 8 GCMs (1985–2014, 2071–2100; SSP2-4.5 & SSP5-8.5) | AWS CMIP6 Open Data Zarr / ESGF (`hpc/code2_v202/data/code2_8gcm_manifest.json`) | Streamed by `hpc/code2_v202/gcm_worker.py` |
| **ERA5 1-hourly 2 m temperature (1985–2014)** | Global 1-h discrete reference & CMIP6 bias correction | WeatherBench2 / Copernicus C3S GCS (`gs://weatherbench2/datasets/era5/...`) | Streamed by `hpc/code2_v202/code2_control.py` & `hpc/era5_1h_truth/era5_1h_direct_truth_benchmark_v3.py` |
| **CropGRIDS (1° harvested area, CC BY 4.0)** | Global 10-crop cropland mask & harvested-area weights | Tang et al. (2024), *Scientific Data*, https://doi.org/10.1038/s41597-024-03247-7 | Prepared by `hpc/code2_v202/code2_control.py`; 1° NPZ also attached to GitHub Release `v1.0.0` (CC BY 4.0 attribution to Tang et al. 2024) |
| **GGCMI Phase 3 crop calendars** | Growing-season envelope sensitivity | Jägermeyr et al. (2021) (`hpc/code2_v202/data/code2_ggcmi_manifest.json`) | Prepared by `hpc/code2_v202/code2_control.py` |
| **Togashi / Chaloner cardinal temperatures** | 474 species split & 51-record source audit | Bebber, Chaloner & Gurr (2020), Dryad https://doi.org/10.5061/dryad.tqjq2bvw6 (digitized CSV: Zenodo record 3897456) | `python code/00_fetch_sources.py` |
| **NOAA GHCN-Hourly & GHCN-Daily (2019–2023)** | 9 strict agricultural stations & 6 co-located thermometer audits | NOAA NCEI Public HTTPS Archives (`data/stations/ghcnh_matched_stations.json`) | `code/11a_match_ghcnh_stations.py`, `code/11a2_upgrade_ghcnh_matches.py`, `code/11_independent_station_benchmark.py`, `code/11b_ghcnd_tmax_tmin_audit.py` |
| **Kirk et al. field disease surveys (657 windows)** | Weather-window ERA5 aggregation & clustered incidence null audit | Kirk et al. (2024/2025), Borealis https://doi.org/10.5683/SP3/OS56WJ | Download `ELE_-_climate_and_plant_disease_code_and_data.zip` (SHA-256 `d45ad7fad5a7874b3a75f97744541f78103da060c8ddf6e65ad98bd8c594abc2`) from Borealis and unzip into `scratch/kirk_disease/` so `scratch/kirk_disease/ELE - climate and plant disease code and data/data/complete_plant_disease_database.csv` (`f04f4fe8eed0e0d080885d24b381b137c83916f77f72eaa1cd134a6b2aaa96da`) and `complete_plant_study_climate_data.csv` (`757839c77a2ee6fc60db4e3eaf141ab0959a6b701a2ad9ef40f4f1306b0451bf`) are present before running `code/14_kirk_field_disease_validation.py`. |
| **Open-Meteo ERA5 Archive (1995–2024)** | 48-site held-out benchmark, raw-grid sensitivity, coffee sites | Open-Meteo Historical Weather API (`https://archive-api.open-meteo.com`) | `code/00_fetch_sources.py`, `code/04b_run_rawgrid_sensitivity.py`, `code/13`, `code/16`, `code/16b` |

---

## 5. Full Reproduction Order

### A. Local Benchmarks, Audits & Reference Verification (No HPC Required)
```bash
python code/00_fetch_sources.py
python code/01_harmonize_and_lock.py
python code/02b_unit_tests.py
python code/02c_day_window_tests.py
python code/03_pilot_calibrate_and_freeze.py
python code/04_locked_external_validation.py
python code/04b_run_rawgrid_sensitivity.py
python code/04c_build_rawgrid_paired_delta.py
python code/05_verify_references.py
python code/10_host_restricted_ranking.py
# Canonical station matches are tracked in data/stations/ghcnh_matched_stations.json
# (mirrored at scratch/ghcnh_matched_stations.json); default reproduction uses this canonical file.
# Optional rematching via code/11a_match_ghcnh_stations.py + code/11a2_upgrade_ghcnh_matches.py
# requires a separate NOAA GHCN-Hourly station inventory (scratch/ghcnh_station_list.txt) and live NCEI access.
python code/11_independent_station_benchmark.py
python code/11b_ghcnd_tmax_tmin_audit.py
python code/12_cmip6_killtest.py
# Place Kirk Borealis CSVs in scratch/kirk_disease/ (see §4) before stage 14:
python code/14_kirk_field_disease_validation.py
python code/16b_kirk_clustered_audit.py
python code/13_colombia_clr_epidemic_hindcast.py
python code/16_coffee_rust_timeblock_and_central_america.py
python code/16b_coffee_rust_bebber2016_sg_ap.py
python code/17_lock_freeze_manifest_r4.py
```

### B. Global CMIP6 -> 1-Hourly ERA5 -> R4 Post-Hoc Pipeline (Slurm HPC, Strict Order)
1. **Stage B1 — CODE2 v2.0.2 (8 GCMs, 1985–2014 & 2071–2100):**
   ```bash
   export SLURM_ACCOUNT="YOUR_SLURM_ACCOUNT"
   export PROJECT_ROOT="/path/to/diurnal_jensen_global"
   bash hpc/code2_v202/START_CODE2.sh "$PROJECT_ROOT"
   # Wait until all prepare, gcm (0..7), and analyze jobs complete; then resolve RUN_DIR and locked Python:
   RUN_DIR="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_dir"])' "$PROJECT_ROOT/latest_code2_run.json")"
   RUNTIME_PY="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["python"])' "$RUN_DIR/runtime_tools.json")"
   ```
2. **Stage B2 — 30-year 1-hourly ERA5 discrete-reference streaming (must finish before B3):**
   ```bash
   "$RUNTIME_PY" hpc/era5_1h_truth/era5_1h_direct_truth_benchmark_v3.py        --project-root "$PROJECT_ROOT" --run-dir "$RUN_DIR"
   ```
3. **Stage B3 — Final R4 post-hoc re-aggregation, fixed-24h ERA5 resummary, Identity-51 regression & gate verification:**
   ```bash
   export SLURM_ACCOUNT="YOUR_SLURM_ACCOUNT"
   bash ceres_packages/CODE2_v202_posthoc_r4/RUN_ALL_R4_CERES.sh submit-all        "$(pwd)/ceres_packages/CODE2_v202_posthoc_r4" "$PROJECT_ROOT" "$RUN_DIR"
   ```

### C. Publication Figures & Manuscript Regeneration
- **Figures 1–5 (`code/18_generate_publication_figures_r4.py`):** Requires the two compact 1° map NPZs attached to **GitHub Release `v1.0.0`** (or extracted from the Stage B3 collected R4 archive under `results/ceres_code2_v202_posthoc_r4/`):
  - Place `global_maps_1deg_curated47_r4.npz` (SHA-256: `7d9c617607575834d607376efc243f474f1c61c3e3f83d5859a56441f0c82eaf`) at `results/ceres_code2_v202_posthoc_r4/analysis_curated47_r4/global_maps_1deg_curated47_r4.npz`
  - Place `cropgrids_1deg_10crops_v201.npz` (derived from CropGRIDS v1.08, Tang et al. 2024, CC BY 4.0; SHA-256: `71ab4dbdc03dc0fb13fd5d88ddb81973217fea9869920ef19cad355bc354946f`) at `results/ceres_code2_v202_posthoc_r4/prepared_data_ref/cropgrids_1deg_10crops_v201.npz`
  - Then run `python code/18_generate_publication_figures_r4.py`.
- **Manuscript, SI & Cover Letters (`code/19_build_manuscript_r4.py`):** Runs directly offline on the frozen CSVs/JSONs and PNGs already included in this repository:
  ```bash
  python code/19_build_manuscript_r4.py
  ```

---

## 6. Checksums, Upstream Freeze Reconciliation & Path Sanitization

- `checksums/SHA256SUMS_GITHUB_RELEASE.txt` provides exact SHA-256 digests for all published repository files (verified by `tests/run_smoke_test.py`, which always updates `tests/SMOKE_TEST_REPORT.json` on both pass and fail).
- **Reconciling `results/FREEZE_MANIFEST_R4.json` (16 upstream items):** Seven scientific CSV/JSON files match `FREEZE_MANIFEST_R4.json` byte-for-byte; five JSON metadata/summary files have intentionally updated SHA-256 digests solely due to string sanitization while preserving 100% numeric equality (four Ceres JSON run logs had internal HPC path prefixes replaced with `<HPC_PROJECT_ROOT>`, and `coffee_rust_bebber2016_validation_summary.json` had internal review wording removed from `registration_disclosure`; see `checksums/PATH_SANITIZATION_NOTE.md`); and four large bundled ZIP archives (`DIURNAL_JENSEN_*_REVIEW_*.zip` and `CODE2_v202_POSTHOC_R4_FINAL.zip`) are excluded from Git by design.
- **Line endings:** `.gitattributes` sets `* text=auto eol=lf` and disables Git text conversion (`-text`) on `.csv`/`.json`/`.sha256` files so all checksums remain identical across Windows (`core.autocrlf=true` or `false`), macOS, and Linux checkouts.

## License

MIT License (with U.S. Government public-domain work notice for USDA-ARS authors); see `LICENSE`.
