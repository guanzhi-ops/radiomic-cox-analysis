# CT Radiomics and Survival Modeling for Nasopharyngeal Carcinoma

This repository contains the research code accompanying the paper:

> **Integrating computed tomography image features improves clinical prediction models for outcomes in nasopharyngeal carcinoma patients treated with (chemo)radiation**
> Author: Guanzhi Zhou, Baoqiang Ma, Yan Li, Pei Yang, Yingrui Shi, Arjen van der Schaaf, Lisanne V. van Dijk, Johannes A. Langendijk, Nanna M. Sijtsema

The pipeline proceeds in two stages:

1. **Radiomic feature extraction** — DICOM CT series and paired RTSTRUCT contours are converted to NIfTI, resampled to isotropic 1 mm³ spacing, and processed with PyRadiomics to yield handcrafted radiomic features per patient.
2. **Survival modeling** — Radiomic and clinical features are screened with univariable Cox regression, preselected by correlation, and entered into a bootstrap forward-selection procedure. Final model performance is evaluated by C-index and calibration plot on held-out (multiply-imputed) test data.

---

## Repository structure

```
.
├── README.md
├── python/
│   └── CT_radiomics_extraction.py   # Stage 1: DICOM → NIfTI + PyRadiomics extraction
└── R/
    └── Cox_survival_modelling.R     # Stage 2: Cox regression, selection, evaluation

```

> **Note:** Raw DICOM images and patient data are not distributed with this repository. See the Data Availability section of the paper for access instructions.

---

## Dependencies

### Python — `python/CT_radiomics_extraction.py`

| Package | Tested version | Purpose |
|---|---|---|
| Python | ≥ 3.7 | Runtime |
| pydicom | ≥ 2.3 | Reading DICOM files |
| SimpleITK | ≥ 2.2 | Image I/O and resampling |
| nibabel | ≥ 4.0 | NIfTI file handling |
| numpy | ≥ 1.21 | Array operations |
| scipy | ≥ 1.7 | Binary fill holes |
| scikit-image | ≥ 0.19 | Polygon rasterisation of contours |
| pandas | ≥ 1.3 | Cohort spreadsheet and results tables |
| pyradiomics | ≥ 3.0 | Radiomic feature extraction |

Install with pip:

```bash
pip install pydicom SimpleITK nibabel numpy scipy scikit-image pandas pyradiomics
```

Or from a requirements file (if provided):

```bash
pip install -r python/requirements.txt
```

---

### R — `R/Cox_survival_modelling.R`

| Package | Tested version | Purpose |
|---|---|---|
| R | ≥ 4.1 | Runtime |
| dplyr | ≥ 1.0 | Data manipulation |
| survival | ≥ 3.3 | Cox regression and `Surv()` objects |
| riskRegression | ≥ 2022.11 | `predictRisk()` for calibration |
| ggplot2 | ≥ 3.4 | Calibration plot |

Install from CRAN:

```r
install.packages(c("dplyr", "survival", "riskRegression", "ggplot2"))
```

---

## How to run

### Stage 1 — Radiomic feature extraction (Python)

1. Open `python/CT_radiomics_extraction.py` and set the three path variables near the bottom of the file:

   ```python
   DICOM_ROOT  = '/path/to/dicom/data'         # root directory of DICOM input
   NIFTI_ROOT  = '/path/to/nifti/output'        # where NIfTI files will be written
   COHORT_EXCEL = '/path/to/cohort_info.xlsx'   # spreadsheet with case metadata
   ```

2. The cohort spreadsheet must contain at least two columns:
   - `rtstruct_path` — absolute path to each patient's RTSTRUCT DICOM file
   - `roi_name` — exact ROI name to extract (e.g. `GTV`)

3. Run the script:

   ```bash
   python python/CT_radiomics_extraction.py
   ```

**Outputs written to `NIFTI_ROOT/`:**

| File | Description |
|---|---|
| `<case_id>/ct.nii` | Original CT volume (HU clipped to [−200, 200]) |
| `<case_id>/gtv.nii` | Binary GTV mask at original resolution |
| `<case_id>/ct_resampled.nii` | CT resampled to isotropic 1 mm³ |
| `<case_id>/gtv_resampled.nii` | GTV mask resampled to isotropic 1 mm³ |
| `features_original.xlsx` | Radiomic features (original resolution) |
| `features_resampled.xlsx` | Radiomic features (resampled) |
| `conversion_errors.xlsx` | Log of cases that could not be converted |

---

### Stage 2 — Cox survival modeling (R)

1. Open `R/Cox_survival_modelling.R` and update the **USER-DEFINED INPUTS** block at the top of the script (Section 0):

   ```r
   path_train       <- "path/to/imp_data_train.rdata"
   path_test        <- "path/to/imp_data_test.rdata"
   endpoint_time    <- "TIME"     # name of the time-to-event column
   endpoint_status  <- "STATUS"   # name of the binary event indicator column
   ```

   Also review `exclude_vars`, `categorical_vars`, `forced_vars`, and `calibration_time` to match your dataset.

2. After bootstrap forward selection (Section 4), inspect `freq_table` and set the final model variables in Section 5:

   ```r
   final_vars <- c("Predictor1", "Predictor2")
   ```

3. Source or run the script interactively in RStudio, or from the terminal:

   ```bash
   Rscript R/Cox_survival_modelling.R
   ```

**Key outputs:**

| Output | Description |
|---|---|
| Console | Pooled univariable results, bootstrap selection frequencies, C-index (training & test), calibration intercept and slope |
| `calibration_<endpoint>.png` | Calibration plot saved to the working directory |

---

## Citation

If you use this code in your work, please cite the paper.


---

## Contact

For questions about the code, please open a GitHub issue or contact GZhou at g.zhou@umcg.nl.
