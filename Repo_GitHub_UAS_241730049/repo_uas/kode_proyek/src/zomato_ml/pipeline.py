"""Seluruh preprocessing dan pemodelan berada di dalam Pipeline sehingga parameter dipelajari ulang hanya dari data latih."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler

from .config import URUTAN_LALU_LINTAS


def buat_preprocessor(fitur):
    tr = []
    if fitur["numerik"]:
        tr.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]), fitur["numerik"]))
    if fitur["ordinal"]:
        tr.append(("ord", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                    ("enc", OrdinalEncoder(categories=[URUTAN_LALU_LINTAS] * len(fitur["ordinal"]),
                                                           handle_unknown="use_encoded_value", unknown_value=-1))]), fitur["ordinal"]))
    if fitur["nominal"]:
        tr.append(("nom", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                    ("oh", OneHotEncoder(drop="first", handle_unknown="ignore", min_frequency=0.01))]), fitur["nominal"]))
    return ColumnTransformer(tr, remainder="drop", sparse_threshold=0)


def buat_pipeline(estimator, fitur):
    return Pipeline([("prep", buat_preprocessor(fitur)), ("model", estimator)])
