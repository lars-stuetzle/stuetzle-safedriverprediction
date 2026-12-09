# Porto Seguro Safe Driver Prediction – software

This folder contains the solution of the project: four Jupyter notebooks and a small Python module with the
final preparation.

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
| `Notebooks/preparation.py` | Final preparation of `02_preparation.ipynb` (feature lists, recoding, preprocessors), imported by 02, 03 and 04 |
| `results/` | Written by the notebooks: decision of 03 (`03_decision.json`, `03_model_comparison_cv.csv`), the trained final model of 03 (`03_final_pipeline.joblib`) and the test results of 04 |
| `requirements.txt` | Python packages with the tested versions |

Each notebook starts with its workflow (numbered steps); the sections inside follow the same numbers.

## Prerequisites and installation

Python 3.14 (tested with 3.14.4) and the packages in `requirements.txt`:

```bash
cd project
pip install -r requirements.txt
```

## Data

The data are not part of this repository (Kaggle rules). To get them:

1. Sign in to Kaggle, open the [competition data page](https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction/data)
   and accept the competition rules.
2. Download `train.csv` (or "Download All" and unzip the archive; only `train.csv` is needed).
3. Put it into `project/Data/`:

```
project/Data/train.csv     (595,212 rows, 59 columns, about 116 MB)
```

Only `train.csv` is used: the Kaggle `test.csv` has no target.

## Running

Open the notebooks from the `Notebooks` folder (in VS Code, or in Jupyter after `pip install jupyterlab`)
and run them in order, each from top to bottom: 03 saves the chosen model that 04 evaluates.
The paths `../Data` and `../results` are relative to that folder.

A full run takes about 7 hours on a laptop (4 cores, 8 threads, 16 GB RAM);
about 6 hours of it go to `03_models.ipynb`, mostly to its hyperparameter searches.

**Only the evaluation:** `results/03_final_pipeline.joblib` is the final pipeline (preparation + LightGBM) that `03_models.ipynb`
trained on the whole training set. It is part of the repository, so `04_evaluation.ipynb` can be run on its own
(about 40 minutes) without repeating the searches of 03. It needs the package versions of `requirements.txt`.

All random steps use the seed 42, so the split, the folds and the results are reproducible.
