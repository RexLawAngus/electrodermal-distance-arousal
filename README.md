# Supplementary Code: Electrodermal distance and reported arousal similarity

Manuscript: **Between-Person Electrodermal Distance at Similar Arousal Ratings: The Role of Stimulus Weighting**

This archive accompanies version 1 of the preprint (29 December 2026). It contains the code and aggregated, non-identifying derived tables that regenerate the reported numerical summary and the five figure files. It does not contain raw participant-level data; those data remain available from the original public archives cited in the manuscript.

## What the comparison measures

With the same stimulus weights in both groups, matching on reported arousal changed mean electrodermal distance by less than 2% in each sample. This does not establish equivalence. The post hoc analysis separates the effect of changing stimulus weights from the within-stratum contrast.

| Study | Fixed reduction | Screened reduction | Composition (pp) | Within stratum (pp) |
|---|---:|---:|---:|---:|
| ASM | −0.22% | 10.22% | 9.15 | 1.07 |
| CASE | 1.62% | 11.67% | 10.92 | 0.75 |

## Contents

- `code/check_strata.py` independently reconstructs the two contrasts from 48 picture-by-presentation summaries and 114 film windows. It checks the reported permutation p-values against the stored null draws.

- `code/reproduce_results.py` — rebuilds `data/main.csv` from the archived derived result tables. It also performs internal consistency assertions against the original study outputs and prints the recomputed summary.
- `code/reproduce_figures.py` — uses the derived tables to regenerate Figures 1–2 and Supplementary Figures S1–S3 as 450-dpi PNG, vector PDF and SVG files.
- `code/validate_reproduction.py` — compares the regenerated main table and PNGs with the reference outputs, and checks that all figure files were produced.
- `reference_outputs/` — original derived `main.csv` and the five reference figure sets.
- `data/` — aggregated derived tables and analysis notes retained from the analysis handoff. `main.csv` is the compact numerical summary used in manuscript Tables 1 and 2. Subdirectories hold layer summaries, bootstrap/permutation outputs, sensitivity analyses, simulations and diagnostics. No new participant-level data were added.
- `code/original_analysis_pipeline/` — read-only snapshot of the scripts used to derive the result tables from the archived raw datasets. These scripts are included for transparency and reuse; see `code/original_analysis_pipeline/README.md`.
- `REQUIREMENTS.txt` — software versions used for the verified local regeneration.
- `VERIFICATION.json` — commands, environment and checks from the successful regeneration performed when this archive was assembled.
- `SHA256SUMS.txt` — SHA-256 digests of all other archive members.

## Quick reproduction from the included derived tables

Requirements: Python with the packages in `REQUIREMENTS.txt`; Arial installed for faithful glyph rendering. From the repository root, run:

```text
python code/reproduce_results.py
python code/reproduce_figures.py
python code/validate_reproduction.py
python code/check_strata.py
```

The first command rewrites `data/main.csv`; the second writes 15 files to `figures/`; the third checks that `main.csv` matches its reference byte for byte, that all five PNGs agree in pixel values, mode, dimensions and DPI, and that PDF/SVG headers are present. PDFs and SVGs may contain creation-time metadata, so their exact byte streams need not match after a later run. With the pinned environment above, the five PNG byte streams were identical to the reference files on regeneration.

The reproduction is deterministic given the archived derived inputs and the pinned numerical/plotting environment. Font versions and library upgrades may alter pixel-level or vector artwork without changing the plotted values.

## Reproducing from the raw public data

Raw data are not bundled. Download:

- ASM: Zenodo records `10.5281/zenodo.6497286` (version 1) and `10.5281/zenodo.7514306` (version 2), both CC BY 4.0. The archive authors ask secondary users to contact them because the data are still being updated.
- CASE: figshare `10.6084/m9.figshare.8869157.v1`, CC0 1.0. The analysis used the non-interpolated version.

The original project had `ASM.zip` and `ASM_R2.zip` in its working root and the CASE `annotations` and `eda` directories beneath `CASE/`, together with the local analysis-plan documents. See `code/original_analysis_pipeline/README.md` for the preserved script order and required layout. Those scripts were used to produce the derived tables and are supplied for transparency; the packaged quick-reproduction test did not re-run them from raw files. Work in a fresh copy because the scripts write outputs beside the input project and may overwrite same-named files.

## Scope and limitations

- The reported estimands and their uncertainty are those of the accompanying manuscript; rerunning this archive reproduces the published numerical summary and artwork, not a new sample or a new validation.
- `data/` includes only aggregate outputs needed for the reproducible workflow. Individual-level raw ratings, physiological recordings and participant metadata are not included.
- The original analysis code and the derived tables retain filenames such as `11_layers.csv`, `12_fixed.csv`, `13_*`, `16_*`, `17_*` and `18_*` that refer to the project's analysis audit sequence. See the manuscript for how the reported quantities map to these outputs.
- The supplementary code is supplied as a research record for this manuscript. No separate licence is asserted here; the original datasets retain their own licences.


## Repository notes

The GitHub copy adds the stratum-level check and compares all RGBA channels in the PNG check. VERIFICATION.json documents the original package run. SHA256SUMS.txt describes the checkout before regeneration. Source data attribution: Koppold et al. (ASM) and Castellini et al. (CASE), linked above. Derived summaries were computed for this study.
