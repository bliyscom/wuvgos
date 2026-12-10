# VGOS-Troposphere: Multi-Paper Reproducibility Repository

Public reproducibility code, VieVS Octave compatibility patches, and solver outputs for the 2024 VGOS Operational (`vgosDB`) research program at Walailak University.

## Paper-by-Paper Reproducibility Guide

| Manuscript | Target Journal | Entry-Point Scripts | Primary Outputs |
| :--- | :--- | :--- | :--- |
| **Paper 1:** Diagnosing Instrumental Noise and Tropospheric Modeling Limits via ML & Hardware-Coupled VieVS Weighting | *Journal of Geodesy* | `src/process_all_2024_v3.py`, `src/train_hybrid_v3_professional.py`, `src/atmospheric_fusion.py`, `src/plot_paper1_figures.py`, `vievs_octave_patches/` | `results/solver/global_inversion_repeatability.csv`, `results/solver/global_inversion_summary.json` |
| **Paper 2:** Unsupervised Anomaly Detection and Predictive Maintenance in Broadband Geodetic VLBI | *GPS Solutions* | `src/train_maintenance_model.py`, `src/cross_correlate.py`, `src/plot_paper2_figures.py` | Reconstructed from CDDIS `Cal-Cable.nc` / `Met.nc` |
| **Paper 3:** Deep Sequence Prognostics and Remaining Useful Life (RUL) in VGOS Phase-Calibration Systems | *IEEE TGRS* | `src/train_prognostics.py`, `src/train_prognostics_benchmark.py`, `src/plot_paper3_figures.py`, `src/plot_paper3_expanded_figures.py` | Deep prognostics benchmarks & RUL curves |
| **Paper 4:** Geodetic Datum Distortion and Helmert Transformation Instabilities Induced by Asymmetric Telemetry Omission | *IEEE JSTARS* | `src/plot_paper4_figures.py`, `vievs_octave_patches/` | `results/solver/helmert_datum_shifts.csv`, `results/solver/global_inversion_repeatability.csv` |

## Repository Contents

- `src/` — Shared `vgosDB` ingestion, ML benchmarking, ERA5 fusion, unsupervised PdM, deep prognostics, and per-paper plotting scripts.
- `results/solver/` — Published VieVS normal-equation baseline length repeatability (BLR) and 7-parameter Helmert outputs (`global_inversion_repeatability.csv`, `global_inversion_summary.json`, `helmert_datum_shifts.csv`, `station_repeatability.csv`).
- `vievs_octave_patches/` — GNU Octave 11.3.0 compatibility shims (`WORK/*.m`), the $\alpha$-sensitivity sweep driver (`WORK/run_alpha_sweep_real.m`), and the patched `VIE_LSM` modules (`vie_lsm.m` with Eq. (13) HHI covariance coupling, `helmert.m`, `splitx.m`, `snx_split.m`) for running VieVS `VIE_INIT` → `VIE_MOD` → `VIE_LSM` in Octave.

## Raw Data

Raw 2024 VGOS Operational (`vgosDB`) NetCDF4 archives are publicly available from the NASA Crustal Dynamics Data Information System (CDDIS) and the International VLBI Service for Geodesy and Astrometry (IVS).

## Authors & Acknowledgment

Babey Dimla Tonny, Krisanadej Jaroensutasinee (`krisanadej@gmail.com`), Mullica Jaroensutasinee, and Elena B. Sparrow.  
Supported by the **College of Graduate Studies, Walailak University**, Thailand.
