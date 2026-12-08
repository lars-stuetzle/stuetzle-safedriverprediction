# stuetzle-safedriverprediction

B3155 Project Work in Machine Learning and Data Mining (University of Bologna, A.Y. 2026/2027).
Predicting auto insurance claims on the Kaggle dataset
[Porto Seguro's Safe Driver Prediction](https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction).

## Objective

Porto Seguro, a Brazilian insurer, wants to know which drivers will file a claim in the next year.
The task is a binary classification: for every driver, estimate the probability of a claim (`target = 1`).
What counts is how well the drivers are **ranked** by their risk, so the metric is the ROC AUC,
or the normalized Gini coefficient used by the competition (Gini = 2 · AUC − 1).

The data are hard: 595,212 drivers, 57 anonymized features and only 3.6 % claims.

## Approach

Only the Kaggle `train.csv` is used (the Kaggle `test.csv` has no target).
It is split once, stratified, into 80 % training and 20 % test data. All decisions are made on the training part
with 5-fold stratified cross-validation; the test part is used once, at the end.

| Step | Notebook | Content |
|---|---|---|
| 1 | `01_eda.ipynb` | Exploratory data analysis: missing values, distributions, relation to the target, correlations |
| 2 | `02_preparation.ipynb` | Preparation pipelines for linear and tree models; every preparation choice tested by cross-validation (ablation); PCA |
| 3 | `03_models.ipynb` | Baseline and hyperparameter search for 7 model kinds; choice of the model, ablation, threshold |
| 4 | `04_evaluation.ipynb` | One evaluation on the test set: AUC with uncertainty, decisions at the threshold, gains and lift, feature importance |

## Results

| | CV (training set, 5 folds) | Test set (119,043 drivers) |
|---|---|---|
| Chosen model | LightGBM | |
| ROC AUC | 0.6421 ± 0.0040 | **0.6436** (95 % bootstrap interval 0.6353–0.6522) |
| Normalized Gini | 0.2841 | **0.2872** |

- **Model comparison (CV AUC):** LightGBM 0.6421 > HistGradientBoosting 0.6400 > random forest 0.6348 > MLP 0.6295 = logistic regression 0.6295
  > decision tree 0.6119 > Naive Bayes 0.6090 > dummy 0.5000. LightGBM was better than every other model in all 5 folds.
- **CV vs test:** the test AUC lies within the CV estimate (+0.4 std), so the estimate was reliable.
- **Preparation:** 35 of the 57 features are used; the 20 `calc` features look like noise and lower the AUC in all 5 folds.
- **Ranking for the insurer:** the riskiest 10 % of the test drivers contain 22 % of all claims, the riskiest 1 % have a claim rate
  4 times the average (14.7 % against 3.6 %).
- **Decisions at a threshold** (highest F1, chosen on the training set): 11.7 % of the drivers flagged, 24.6 % of the claims found,
  precision 7.7 % against 3.4 % for a random choice of the same size.
- **Most important features** (permutation importance on the test set): `ps_ind_03`, `ps_car_13`, `ps_ind_05_cat`.
- **Conclusion:** the model ranks drivers clearly better than chance and is useful for risk-based pricing,
  but the anonymized features explain only a small part of the risk, so it is not a reliable yes/no rule.

## Repository structure

```
stuetzle-safedriverprediction/
├── README.md             this file
├── project/              software and results (see project/README.md)
│   ├── README.md         installation, data download and how to run
│   ├── requirements.txt
│   ├── run_all.py        runs the four notebooks in order
│   ├── Notebooks/        01-04 as .ipynb and .pdf, preparation.py
│   └── results/          saved decision of 03 and test results of 04
└── doc/                  presentation (LaTeX beamer source and PDF)
```

## References

- Kaggle competition and data: https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction
- scikit-learn: Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011. https://scikit-learn.org
- LightGBM: Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017. https://lightgbm.readthedocs.io
- Wilson score interval: E. B. Wilson, *Probable Inference, the Law of Succession, and Statistical Inference*, JASA 22, 1927.
- Bootstrap: B. Efron, R. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993.

## Author

Lars Stützle
