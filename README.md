# AI-Augmented VGOS Operations: Disentangling Macro-Systematics from Micro-Noise to Achieve Sub-Millimeter Geodesy

This repository houses the end-to-end research code, datasets, and manuscripts for high-precision space geodesy using the **VLBI Global Observing System (VGOS)**.

---

## 🏛️ Project Directory Structure

```text
VGOS-Troposphere/
├── README.md                          # Repository guide and roadmap
│
├── src/                               # Core Python research pipeline (data ingestion, ML, models)
├── vievs/                             # Vienna VLBI and Satellite Software (VieVS) normal equation solver
├── data/                              # Extracted vgosDB NetCDF archives, master datasets
├── models/                            # Trained PyTorch LSTM & CatBoost checkpoints
├── results/                           # VieVS geodetic inversion outputs, repeatability benchmarks
│
├── manuscripts/                       # The 4 Target Q1 Geodetic & Space Science Manuscripts
│   ├── paper_1_journal_of_geodesy/            # Flagship: VieVS normal equation inversion & BLR
│   ├── paper_2_gps_solutions/                 # Physics limit: Tropospheric ray-tracing vs. systematics
│   ├── paper_3_ieee_tgrs/                     # Instrumentation: Deep LSTM prognostics & HHI
│   ├── paper_4_advances_in_space_research/    # Operations: Geodetic cost of missing telemetry
│   └── archive/                               # Early exploratory drafts
│
├── reports/                           # Academic analysis reports & visualizations
│   ├── figures/                       # Publication-grade figures & charts
│   ├── progress_reports/              # Official doctoral progress report submissions
│   ├── baselineresults.md             # Walkthrough of VieVS geodetic normal inversion
│   └── VGOS pipeline explanation.md   # Architectural explanation of the processing chain
│
├── presentations/                     # Slide decks and academic event media
│   ├── qe/                            # Qualifying Exam presentation slides, flyer, photo
│   ├── proposal/                      # PhD Proposal defense presentation slides
│   ├── seminar/                       # External journal club & seminar decks (e.g., MSWD)
│   └── assets/                        # Background graphics and media assets
│
├── thesis/                            # Doctoral thesis proposal and dissertation materials
│   ├── Tonny PhD research proposal vgos.md    # Approved PhD Research Proposal
│   ├── Chapter_2_Literature_Review/           # Comprehensive literature review chapter
│   └── archive/                               # Early drafts of the research proposal
│
├── grants/                            # Travel & research grant applications (TWAS, IUGG)
└── scratch/                           # Diagnostic scripts, verification audits & temp caches
```

---

## 🎯 Target Manuscripts & Venues (100% Q1, 92%+ Percentile, 0 THB APC)

| # | Topic & Directory | Core Scientific Contribution | Target Journal | APC |
|---|---|---|---|:---:|
| **1** | [paper_1_journal_of_geodesy](manuscripts/paper_1_journal_of_geodesy/) | VieVS Gauss-Markov Least-Squares Inversion under 7-param Helmert datum; HHI dynamic covariance weighting reduces median BLR by 36.7% across 24 sessions. | **Journal of Geodesy** *(Springer / IAG)*<br>Top 5%, 95th–97th %ile, Q1 | **0 THB**<br>(Subscription) |
| **2** | [paper_2_gps_solutions](manuscripts/paper_2_gps_solutions/) | SHAP attribution audit on CatBoost (91% proxy leakage) + Kolmogorov turbulent ray-tracing proving atmospheric modeling limits. | **GPS Solutions** *(Springer)*<br>Top 5%, 96th %ile, Q1 | **0 THB**<br>(Subscription) |
| **3** | [paper_3_ieee_tgrs](manuscripts/paper_3_ieee_tgrs/) | Formulation of Hardware Health Index ($\text{HHI}$) from cable jitter; PyTorch LSTM prognostics ($R^2 = 0.9907$) & Remaining Useful Life (RUL) estimation. | **IEEE TGRS**<br>Top 3%, 97th–98th %ile, Q1 | **0 THB**<br>(Standard) |
| **4** | [paper_4_advances_in_space_research](manuscripts/paper_4_advances_in_space_research/) | Global network audit of 18 stations revealing 7 silent observatories, Westford's 30/31 dominance, and jitter-SNR coupling ($r = -0.428$). | **Advances in Space Research (ASR)** *(Elsevier / COSPAR)*<br>~92nd %ile, Q1 | **0 THB**<br>(Subscription) |

---

## 🔬 Core Geodetic Inversion Results (VieVS Solved)

* **Post-Fit Delay Residual WRMS:** **15.5 ps** (~4.6 mm, within authentic broadband VGOS physical noise regime).
* **Median Baseline Length Repeatability (BLR):** Reduced from **2.45 mm to 1.55 mm** (**36.7% scatter reduction**).
* **Sub-Millimeter Baselines (< 1.0 mm):** Increased from 21 to **27 baselines** globally under Slide 11 dynamic HHI weighting.
* **Transatlantic Benchmark:** `WESTFORD–WETTZ13S` BLR improved from **2.77 mm to 1.43 mm** (+48.2% scatter reduction).

---
**Author:** Babey Dimla Tonny  
**PhD Program in Data Science and Artificial Intelligence (International Program)**  
**Walailak University, Thailand**
