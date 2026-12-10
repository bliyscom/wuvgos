# VGOS-Troposphere: Reproducibility Repository

Public reproducibility code and solver outputs accompanying the manuscript:
**"Diagnosing Instrumental Noise and Tropospheric Modeling Limits in Global VGOS Observations via Machine Learning and Hardware-Coupled VieVS Covariance Weighting"** (*Journal of Geodesy*, under review).

## Repository Contents

- `src/` — Data processing, CatBoost/XGBoost/LightGBM/RF benchmarking, LOSO validation, SHAP/ERA5 diagnostics, and Paper 1 plotting scripts (`plot_paper1_figures.py`, `train_hybrid_v3_professional.py`, `process_all_2024_v3.py`, `solver_integration.py`, `reproducibility_audit.py`).
- `results/solver/` — Published VieVS normal-equation baseline length repeatability (BLR) and 7-parameter Helmert outputs (`global_inversion_repeatability.csv`, `global_inversion_summary.json`, `helmert_datum_shifts.csv`, `station_repeatability.csv`).
- `vievs_octave_patches/` — GNU Octave 11.3.0 compatibility shims (`WORK/*.m`), the $\alpha$-sensitivity sweep driver (`WORK/run_alpha_sweep_real.m`), and the patched `VIE_LSM` modules (`vie_lsm.m` with Eq. (13) HHI covariance coupling, `helmert.m`, `splitx.m`, `snx_split.m`) for running VieVS `VIE_INIT` → `VIE_MOD` → `VIE_LSM` in Octave.

## Raw Data

Raw 2024 VGOS Operational (`vgosDB`) NetCDF4 archives are publicly available from the NASA Crustal Dynamics Data Information System (CDDIS) and the International VLBI Service for Geodesy and Astrometry (IVS).

## Authors & Acknowledgment

Babey Dimla Tonny, Krisanadej Jaroensutasinee (`jkrisana@wu.ac.th`), Mullica Jaroensutasinee, and Elena B. Sparrow.  
Supported by the **College of Graduate Studies, Walailak University**, Thailand.
