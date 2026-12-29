# Original analysis pipeline (read-only reference snapshot)

These Python scripts were preserved from the analysis workspace that produced the derived tables in `data/`. They are included to document the calculations behind the manuscript. They expect the raw public archives and original directory layout; they were not re-run from raw files during the supplementary-code packaging test. The verified quick reproduction uses the derived tables and the scripts in the parent `code/` directory.

## Software

The project records document NumPy 2.3.1-2.3.5 and pandas 3.0.1 in the original computational environment. The figure/quick-reproduction environment used here is listed in `../../REQUIREMENTS.txt`. The raw-pipeline scripts use Python's standard library plus NumPy and pandas. No R installation is required to execute these Python scripts; the R objects in the ASM archives are read directly.

## Inputs and working layout

Work in a fresh, isolated copy. Expected under the working root:

- `ASM.zip` and `ASM_R2.zip` from the Zenodo DOIs in the main README;
- `CASE/annotations/` and `CASE/eda/` from the figshare non-interpolated data;
- the local pre-analysis plan used by the CASE checks (the file and its SHA-256 are identified in the manuscript).

The scripts write result files to nearby output directories (`ASM_results`, `CASE_results`, `audit_results`). Do not run them in the original archive or overwrite an existing verified output set. The archived outputs shipped under `../../data/` are the products of this workflow and are the inputs to the quick reproduction.

## Recorded order in the original project

Primary/secondary analyses: `asm_distance.py`, `asm_sensitivity.py`, `asm_validation.py`, `asm_composition.py`, `case_check.py`, `case_validate.py`, `verify_studies.py` (with the required real-data flag), then `audit11.py`, `audit12_order.py`, `audit12_verify.py`, `audit12.py`, `audit12_jack.py`, `audit11_layers.py`, `audit13.py`, `audit13_extra.py`, `audit16.py`, `audit17.py`, `audit17_check.py`, `audit18_null.py`, `audit18_variants.py`, `audit18_calibrate.py`, `audit18_boundary.py`, `audit18_check.py`, and `audit20_identity.py`. This is the order recorded in the analysis handoff; some scripts take optional arguments and their headers should be consulted before reuse.

## What is not included

Raw data, newly generated intermediate person-level caches, and internal project-management or literature-retrieval utilities are outside this supplementary code archive. The files here are the analysis pipeline snapshot, not a stand-alone downloader or a public repository mirror.
