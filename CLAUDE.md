# Optimum-1 MMN Analysis Project

## Project Overview
Human intracranial single-unit/multi-unit electrophysiology study of auditory deviance detection using the Optimum-1 multi-feature oddball paradigm. Code generates all figures and statistics for a manuscript under revision.

## Repository Structure
```
├── MMN_MSfigs.py                    # Main analysis (~6200 lines, cell-based execution)
├── plot_combined_SDF_raster_mmn.py  # Standalone SDF + raster plots (Fig 6)
├── MMN_funcs.py                     # Core helpers (SDF building, model fitting)
├── MMN_stathelp.py                  # Permutation tests, FDR correction
├── Optimum1_ProcessedData/          # De-identified .mat/.csv data
│   ├── Session{1,2,3}/SDFs/         # P01_analysis.mat ...
│   └── Session{1,2,3}/FRTabs/       # P01_FRtable.mat, .csv ...
└── Figures/                         # Output directory
```

## Code Style & Conventions
- Python 3.9+. Scientific stack: numpy, pandas, matplotlib, seaborn, scipy, statsmodels
- Interactive cell-based workflow: `#%%` markers define sections (run in Spyder/VS Code)
- Monolithic structure preferred — do NOT split MMN_MSfigs.py into separate modules
- Variable naming: camelCase for DataFrames (e.g., `DF_sdfs`, `DF_FRall`), snake_case for functions
- Brain region abbreviations: Amy, HPC, TTG, AIns, PIns
- De-identified participant IDs: P01–P13. NEVER reference original IDs (HEC###)

## Key Variables
- `DF_sdfs`: Main DataFrame — spike density functions per trial/unit/timepoint. Large (~millions of rows)
- `DF_SDFmeans`: Epoch-averaged version of DF_sdfs (much smaller)
- `DF_FRall`: Firing rate table per unit
- `DF_Units`: Unit-level metadata (region, SU/MU, firing rate)
- `model_type = 'LME'`: Always use LME (linear mixed-effects) with participant as random intercept

## Statistical Framework
- **Epoch-based**: LME per unit → binomial population test (significant units vs chance)
- **Time-resolved**: LME at each timepoint, ΔAIC model comparison, FDR correction
- **Permutation tests**: Sliding window (25ms), 2000–5000 permutations
- Group variable for LME: `ID` (participant)

## Commands
- Run interactively: open MMN_MSfigs.py in Spyder/VS Code, execute cells with `#%%`
- Standalone raster: `python plot_combined_SDF_raster_mmn.py`
- No test suite exists

## Important Constraints
- Data files are .mat (MATLAB format) loaded via `pymatreader` and `scipy.io.loadmat`
- Memory can be tight: DF_sdfs is very large. SpikeDensity columns are downcast to float32; TP entropy columns are dropped after loading
- TP entropy columns are computed during loading but NOT used in manuscript analyses (dropped post-load)
- `rmUnitLabels` list (~line 1020) contains de-identified unit labels for exclusion
- Figures should be publication-ready (target: no Illustrator post-processing needed)

## Figure Standards
- Font: Arial or Helvetica, 8–10pt for panel labels, 7–8pt for axis labels
- Colors: use `create_mmn_colormap_for_plots()` for deviant type colors
- DPI: 300 for raster, vector (PDF/SVG) preferred
- Panel labels: uppercase letters (A, B, C...) in top-left corner
- Significance markers: * p<0.05, ** p<0.01, *** p<0.001

## What NOT to Do
- Do NOT add new dependencies without asking
- Do NOT split the monolithic script into modules
- Do NOT remove commented-out code blocks (they serve as documentation)
- Do NOT change the statistical approach (LME) without discussion
