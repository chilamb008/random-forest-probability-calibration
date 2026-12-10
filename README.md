# Post-Hoc Calibration of Random Forest Probabilities

**Platt Scaling versus Isotonic Regression on Three UCI Datasets**

This repository contains the experimental Python implementation and figure associated with a study comparing uncalibrated Random Forest probabilities with sigmoid (Platt) scaling and isotonic regression under full and reduced training-data regimes. Exploratory ensemble controls are also implemented.

## Repository contents

- `Experimental_Code.py` — experiment, diagnostic, control and reporting code.
- `Fig1.png` — figure supplied with the manuscript.
- `requirements.txt` — pinned Python package versions used for the reported environment.
- `results/` — location for generated JSON summaries and regenerated figures. The raw result files are not included in this initial repository snapshot; regenerate them using the commands below.

## Datasets and provenance

The code loads the datasets through scikit-learn's built-in dataset loaders:

- Breast Cancer Wisconsin Diagnostic (`load_breast_cancer`)
- Wine (`load_wine`)
- Optical Recognition of Handwritten Digits data distributed by scikit-learn (`load_digits`)

No network access or manual dataset download is required to execute the code. The `load_digits` loader returns the scikit-learn dataset (1,797 observations), not the complete 5,620-instance UCI repository collection. The manuscript should retain this distinction when describing the data source.

## Experimental design implemented in the script

- Five-fold stratified outer cross-validation, repeated with fold seeds `42 + repeat_index`.
- Full training regime and a reduced regime using 25% of each outer training fold.
- Random Forest with 100 trees for the principal uncalibrated, sigmoid and isotonic methods.
- Calibration through `CalibratedClassifierCV` with five-fold internal cross-validation.
- Metrics: accuracy, multiclass Brier score, log-loss and top-label expected calibration error (ECE).
- Paired Wilcoxon signed-rank comparisons are reported by the script. Interpret these in light of repeated cross-validation and the manuscript's stated limitations; do not treat them as independent-sample confirmatory tests.
- Exploratory controls: a single 500-tree uncalibrated forest (`rf500`) and a five-forest probability average without a calibrator (`foldens`). These controls were added after inspection of the principal results and must be described as exploratory.

## Environment

The reported environment is Python 3.12.3 with the package versions pinned in `requirements.txt`. Results can vary with software versions, numerical libraries and hardware. Record any deviations from this environment when reproducing the study.

## Installation

Create and activate a virtual environment, then install the pinned dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproduce the principal experiments

Run the following commands from the repository root. The default is 10 repetitions; an optional third argument can set another repetition count.

```bash
python Experimental_Code.py run breast_cancer 10
python Experimental_Code.py run wine 10
python Experimental_Code.py run digits 10
```

These commands generate `results_breast_cancer.json`, `results_wine.json` and `results_digits.json` in the current working directory.

## Reproduce the exploratory controls

```bash
python Experimental_Code.py control breast_cancer 10
python Experimental_Code.py control wine 10
python Experimental_Code.py control digits 10
python Experimental_Code.py controlreport
```

The control commands generate `results_control_<dataset>.json` files. `controlreport` reads the principal and control result files and writes `control_summary.json`.

## Generate the main report and figure

After all three principal runs have completed:

```bash
python Experimental_Code.py report
```

This generates `summary.json` and `fig_ece.png` in the current working directory and prints the aggregate metrics and statistical comparisons.

For the breast-cancer certainty diagnostic:

```bash
python Experimental_Code.py diag
```

## Keep generated outputs organised

The script writes output files to the current working directory. To keep generated outputs under `results/`, run it from that directory, for example:

```bash
cd results
python ../Experimental_Code.py run breast_cancer 10
python ../Experimental_Code.py run wine 10
python ../Experimental_Code.py run digits 10
python ../Experimental_Code.py control breast_cancer 10
python ../Experimental_Code.py control wine 10
python ../Experimental_Code.py control digits 10
python ../Experimental_Code.py report
python ../Experimental_Code.py controlreport
python ../Experimental_Code.py diag
```

## Reproducibility and interpretation notes

1. Run all principal experiments and controls before running the corresponding reporting commands.
2. Preserve the generated JSON files alongside the code when archiving a particular run. They provide the numerical inputs used by the reporting functions.
3. The ensemble controls are exploratory, post hoc analyses, not preregistered comparisons.
4. Repeated cross-validation reuses observations across repeats. The resulting paired tests describe sensitivity across repeated partitions and should not be overstated as independent-sample inference.
5. Top-label ECE depends on the binning procedure. The code uses 10 bins.
6. The script uses `n_jobs=-1`, which requests all available CPU cores from scikit-learn. Do not describe the run as single-core unless the execution environment was explicitly restricted to one core.
7. The code's random seeds are specified in the script. For exact reproduction, use the pinned environment and record the operating system and hardware.

## Scope of this repository

This repository is intended for research-code transparency and computational reproducibility. It does not contain the anonymised manuscript, title page, cover letter, author declarations or correspondence with the journal.

## Citation

If you use this code, cite the associated research article after its publication and follow the citation details supplied by the authors. No DOI or publication status is asserted in this repository.
