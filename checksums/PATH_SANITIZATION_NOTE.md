# Path, Account & Docstring Sanitization Disclosure

Prior to public release, internal HPC filesystem paths, Slurm allocation defaults, and internal review-process comments were sanitized while preserving 100% numerical and scientific fidelity:

| File | Replacements | Action |
| --- | ---: | --- |
| `code/11b_ghcnd_tmax_tmin_audit.py` | 2 | Module docstring cleaned of internal review chatter (executable logic unchanged) |
| `code/16_coffee_rust_timeblock_and_central_america.py` | 2 | Module docstring cleaned of internal review chatter (executable logic unchanged) |
| `code/16b_coffee_rust_bebber2016_sg_ap.py` | 2 | Docstring/disclosure cleaned of internal review chatter (scientific metrics unchanged) |
| `code/18_generate_publication_figures_r4.py` | 1 | Module docstring cleaned of internal review chatter (figure output byte-identical) |
| `code/19_build_manuscript_r4.py` | 1 | Module docstring cleaned of internal review chatter (manuscript output 100% identical) |
| `code/04b_run_rawgrid_sensitivity.py` | 1 | Promoted from scratch/run_rawgrid_sensitivity.py into code/ with local sys.path |
| `code/04c_build_rawgrid_paired_delta.py` | 2 | Promoted from scratch/build_rawgrid_paired_delta.py into code/ with local sys.path |
| `code/11a_match_ghcnh_stations.py` | 1 | Promoted from scratch/match_ghcnh_stations.py into code/ with local sys.path |
| `code/11a2_upgrade_ghcnh_matches.py` | 1 | Promoted from scratch/upgrade_ghcnh_matches.py into code/ with local sys.path |
| `ceres_packages/CODE2_v202_posthoc_r4/resummarize_era5_1h_r4.py` | 1 | Module docstring cleaned; 100% executable AST equality verified |
| `ceres_packages/CODE2_v202_posthoc_r4/tests/test_r4_posthoc.py` | 1 | Updated REPO_WORKER_CSV path to hpc/code2_v202/data/curated_51_pathogens_v2.csv |
| `ceres_packages/CODE2_v202_posthoc_r4/RUN_ALL_R4_CERES.sh` | 1 | Default SLURM_ACCOUNT sanitized to YOUR_SLURM_ACCOUNT (pure LF preserved) |
| `hpc/code2_v202/tools/compare_v201_v202_raw_v2.py` | 3 | Strict final v2 bit-exact verifier included; docstring example path sanitized |
| `hpc/code2_v202/code2_control.py` | 1 | Default --account sanitized to SLURM_ACCOUNT env / YOUR_SLURM_ACCOUNT |
| `hpc/code2_v202/START_CODE2.sh` | 1 | Default project_root sanitized to ${PROJECT_ROOT:-./diurnal_jensen_global} |
| `hpc/code2_v202/STATUS_CODE2.sh` | 1 | Default project_root sanitized to ${PROJECT_ROOT:-./diurnal_jensen_global} |
| `hpc/era5_1h_truth/era5_1h_direct_truth_benchmark_v3.py` | 3 | Docstring and 2 comment labels cleaned; 100% executable AST equality verified |
| `results/ceres_code2_v202_posthoc_r4/analysis_curated47_r4/CURATED47_R4_VERDICT.json` | 4 | Internal HPC absolute path replaced with <HPC_PROJECT_ROOT>; 100% numeric/boolean equality verified |
| `results/ceres_code2_v202_posthoc_r4/era5_1h_r4_summary/era5_1h_r4_verdict.json` | 5 | Internal HPC absolute path replaced with <HPC_PROJECT_ROOT>; 100% numeric/boolean equality verified |
| `results/ceres_code2_v202_posthoc_r4/logs_posthoc_r4/R4_VERIFICATION_GATE_REPORT.json` | 5 | Internal HPC absolute path replaced with <HPC_PROJECT_ROOT>; 100% numeric/boolean equality verified |
| `results/ceres_code2_v202_posthoc_r4/logs_posthoc_r4/identity51_r4_regression_report.json` | 2 | Internal HPC absolute path replaced with <HPC_PROJECT_ROOT>; 100% numeric/boolean equality verified |
| `results/ceres_code2_v202/gcm_outputs/task_00_status.json` | 1 | Internal HPC absolute path replaced with <HPC_PROJECT_ROOT>; 100% numeric/boolean equality verified |
| `results/ceres_code2_v202/gcm_outputs/task_01_status.json` | 1 | Internal HPC absolute path replaced with <HPC_PROJECT_ROOT>; 100% numeric/boolean equality verified |
| `results/ceres_code2_v202/gcm_outputs/task_02_status.json` | 1 | Internal HPC absolute path replaced with <HPC_PROJECT_ROOT>; 100% numeric/boolean equality verified |
| `results/ceres_code2_v202/gcm_outputs/task_03_status.json` | 1 | Internal HPC absolute path replaced with <HPC_PROJECT_ROOT>; 100% numeric/boolean equality verified |
| `results/ceres_code2_v202/gcm_outputs/task_04_status.json` | 1 | Internal HPC absolute path replaced with <HPC_PROJECT_ROOT>; 100% numeric/boolean equality verified |
| `results/ceres_code2_v202/gcm_outputs/task_05_status.json` | 1 | Internal HPC absolute path replaced with <HPC_PROJECT_ROOT>; 100% numeric/boolean equality verified |
| `results/ceres_code2_v202/gcm_outputs/task_06_status.json` | 1 | Internal HPC absolute path replaced with <HPC_PROJECT_ROOT>; 100% numeric/boolean equality verified |
| `results/ceres_code2_v202/gcm_outputs/task_07_status.json` | 1 | Internal HPC absolute path replaced with <HPC_PROJECT_ROOT>; 100% numeric/boolean equality verified |
| `results/empirical_validation_bebber2016/coffee_rust_bebber2016_validation_summary.json` | 1 | Registration disclosure wording cleaned ('following 3-AI review' removed); 100% numeric/boolean equality verified |

**Byte-identical frozen scientific data:** All frozen R4 CSV result tables, `PATHOGEN_51_FINAL_RECOMMENDATION_R4.csv`, `R4_CARDINAL_SOURCE_RECORDS.csv`, `config.json`, `preanalysis_protocol.json`, empirical benchmark JSON/CSV summaries (held-out 36-site/377-species, NOAA GHCN-Hourly/GHCN-Daily, Kirk et al. 657 survey windows, Bebber et al. 2016 coffee leaf rust), `REFERENCE_VERIFICATION_LOG.json`, publication PNGs (`figures_r4/Fig1..5.png`), and the 3 recovered upstream ERA5 v3 execution files (`hpc/era5_1h_truth/*`) remain byte-for-byte identical to the frozen execution archives.
