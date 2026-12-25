"""Konfigurasi tunggal proyek: semua keputusan eksperimen dibekukan di sini sebelum model dijalankan."""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

SEED = 42
KAGGLE_DATASET = "saurabhbadole/zomato-delivery-operations-analytics-dataset"
HF_DATASET = "allenborochin/zomato_delivery_EDA"

DEV_FRACTION = 0.80        # 80% awal (kronologis) = pengembangan; 20% akhir = test dikunci
N_SPLITS = 5               # TimeSeriesSplit pada data pengembangan
LABEL_QUANTILE = 0.75      # label lambat = durasi > persentil ke-75 data pengembangan (asumsi)
CAPACITY = 0.20            # tim hanya sanggup menindaklanjuti 20% pesanan (asumsi)
N_BOOT = 500               # pengambilan ulang bootstrap untuk selang PR-AUC test
MIN_SEGMEN_N, MIN_SEGMEN_POS = 50, 10
URUTAN_LALU_LINTAS = ["Low", "Medium", "High", "Jam"]
KESEDERHANAAN = ["logistic_regression", "decision_tree", "gradient_boosting", "mlp"]   # dari paling sederhana
NAMA_MODEL = {"baseline": "Baseline (prevalensi)", "logistic_regression": "Regresi logistik", "decision_tree": "Decision tree",
              "gradient_boosting": "Gradient boosting", "mlp": "MLP"}
SCORING = {"PR_AUC": "average_precision", "ROC_AUC": "roc_auc", "Brier": "neg_brier_score"}


def make_models(seed=SEED):
    """Baseline dan empat model kandidat; semuanya dipakai dengan split, preprocessing, fold, dan metrik yang sama."""
    return {
        "baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=2000),
        "decision_tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, random_state=seed),
        "gradient_boosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, early_stopping=False, random_state=seed),
        "mlp": MLPClassifier(hidden_layer_sizes=(32,), activation="relu", early_stopping=True, validation_fraction=0.1,
                             n_iter_no_change=10, max_iter=300, random_state=seed),
    }


GRIDS = {   # ruang pencarian kecil dan beralasan; hanya model terpilih yang dituning
    "logistic_regression": {"model__C": [0.01, 0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
    "decision_tree": {"model__max_depth": [3, 5, 8], "model__min_samples_leaf": [20, 50, 100]},
    "gradient_boosting": {"model__learning_rate": [0.05, 0.1], "model__max_depth": [3, None], "model__min_samples_leaf": [20, 50]},
    "mlp": {"model__hidden_layer_sizes": [(16,), (32,), (64,)], "model__alpha": [0.0001, 0.01]},
}
