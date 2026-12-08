# Porto Seguro Safe Driver Prediction – software

This folder contains the solution of the project: four Jupyter notebooks, a small Python module with the
final preparation and a script that runs everything in order.

**Kaggle challenge:** [Porto Seguro's Safe Driver Prediction](https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction)
(binary classification: will a driver file an insurance claim in the next year?).

## Contents

| File / folder | Content |
|---|---|
| `Notebooks/01_eda.ipynb` | 1. Exploratory data analysis |
| `Notebooks/02_preparation.ipynb` | 2. Data preparation and ablation of the preparation choices |
| `Notebooks/03_models.ipynb` | 3. Model search, choice of the model and the threshold (training set only) |
| `Notebooks/04_evaluation.ipynb` | 4. Evaluation on the test set |
| `Notebooks/*.pdf` | The four notebooks exported as PDF (landscape) |
| `Notebooks/preparation.py` | Final preparation of `02_preparation.ipynb` (feature lists, recoding, preprocessors), imported by 03 and 04 |
| `run_all.py` | Runs the four notebooks in order in fresh kernels and saves their outputs |
| `results/` | Written by the notebooks: decision of 03 (`03_decision.json`, `03_model_comparison_cv.csv`), the trained final model of 03 (`03_final_pipeline.joblib`) and the test results of 04 |
| `requirements.txt` | Python packages with the tested versions |

Each notebook starts with its workflow (numbered steps); the sections inside follow the same numbers.

## Prerequisites

- Python 3.14 (tested with 3.14.4 on Windows 11)
- The packages in `requirements.txt`
- 16 GB of RAM recommended; a multi-core CPU helps (the searches run in parallel with `n_jobs=-1`)
- A Kaggle account to download the data

## Installation

```bash
cd project
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The data are not part of this repository (Kaggle rules). Download `train.csv` from the
[competition data page](https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction/data)
(the competition rules must be accepted first) and put it into `project/Data/`:

```
project/Data/train.csv     (595,212 rows, 59 columns, about 111 MB)
```

With the Kaggle API (`pip install kaggle`, API token in `~/.kaggle/kaggle.json`):

```bash
kaggle competitions download -c porto-seguro-safe-driver-prediction -f train.csv -p Data
```

(unzip the file if it arrives as `train.csv.zip`). Only `train.csv` is used: the Kaggle `test.csv` has no target.

## Running

The notebooks must run in order, because 03 saves the chosen model that 04 evaluates.

**All at once** (from the `project` folder):

```bash
python run_all.py            # all four notebooks
python run_all.py 03 04      # only some of them
```

The progress is written to `run_all.log`. A full run takes about 7 hours on a laptop (4 cores, 8 threads, 16 GB RAM);
most of the time (about 6 hours) goes to the hyperparameter searches in `03_models.ipynb`.

**Only the evaluation:** `results/03_final_pipeline.joblib` is the final pipeline (preparation + LightGBM) that `03_models.ipynb`
trained on the whole training set. It is part of the repository, so `04_evaluation.ipynb` can be run on its own
(`python run_all.py 04`, about 40 minutes) without repeating the searches of 03. It needs the package versions of `requirements.txt`.

**Interactively:** open the notebooks in VS Code (or in Jupyter, after `pip install jupyterlab`) from the `Notebooks` folder and run them top to bottom
(the paths `../Data` and `../results` are relative to that folder).

All random steps use the seed 42, so the split, the folds and the results are reproducible.
