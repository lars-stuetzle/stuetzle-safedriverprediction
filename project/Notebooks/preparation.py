"""Final data preparation of 02_preparation.ipynb (decisions of section 5, scored together in 5.9).

Used by 02_preparation, 03_models and 04_evaluation, so that every notebook uses exactly the same
preparation (stable, reused code in one .py module).

- The fixed recoding learns nothing from the data, so it is a plain function.
- Everything that is learned from the data (medians, means and standard deviations, categories)
  is inside the preprocessors, so it is refitted in every cross-validation fold.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

# Final feature lists: 35 of 57 features
# Without the 20 calc features (02: 5.3), ps_car_11_cat (02: 5.6) and ps_ind_14 (02: 5.8)
CAT_COLS = [
    "ps_ind_02_cat", "ps_ind_04_cat", "ps_ind_05_cat",
    "ps_car_01_cat", "ps_car_02_cat", "ps_car_03_cat", "ps_car_04_cat", "ps_car_05_cat",
    "ps_car_06_cat", "ps_car_07_cat", "ps_car_08_cat", "ps_car_09_cat", "ps_car_10_cat",
]
BIN_COLS = [
    "ps_ind_06_bin", "ps_ind_07_bin", "ps_ind_08_bin", "ps_ind_09_bin", "ps_ind_10_bin",
    "ps_ind_11_bin", "ps_ind_12_bin", "ps_ind_13_bin", "ps_ind_16_bin", "ps_ind_17_bin",
    "ps_ind_18_bin",
]
NUM_COLS = [
    "ps_ind_01", "ps_ind_03", "ps_ind_15",
    "ps_reg_01", "ps_reg_02", "ps_reg_03",
    "ps_car_11", "ps_car_12", "ps_car_13", "ps_car_14", "ps_car_15",
]
# Right-skewed features: log10 for the linear models only (02: 5.7)
LOG_COLS = ["ps_car_13", "ps_reg_03"]


def recode(X):
    # Fixed recoding: -1 -> NaN in the numeric features only
    # The _cat features keep -1 as own category
    X = X.copy()
    num_all = [col for col in X.columns if not col.endswith(("_cat", "_bin"))]
    X[num_all] = X[num_all].replace(-1, np.nan)
    return X


def make_preprocessor_linear():
    # Linear models: median + missing indicators + scaling, log10 first for LOG_COLS, one-hot for _cat
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    log_pipeline = Pipeline([
        ("log", FunctionTransformer(np.log10, feature_names_out="one-to-one")),
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, [col for col in NUM_COLS if col not in LOG_COLS]),
            ("log", log_pipeline, LOG_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("bin", "passthrough", BIN_COLS),
        ],
        remainder="drop",
    )


def make_preprocessor_tree():
    # Tree models: median + missing indicators (no scaling, no log), one integer column per _cat feature
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median", add_indicator=True), NUM_COLS),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS),
            ("bin", "passthrough", BIN_COLS),
        ],
        remainder="drop",
    )
