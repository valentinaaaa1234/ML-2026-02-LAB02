"""Representaciones fijas, ensambles y espacios de búsqueda del LAB 03.

Todo sigue los apéndices A y B del enunciado: las dimensiones del embedding
quedan fijas y solo se optimizan los hiperparámetros del ensamble.
"""

from __future__ import annotations

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE

# Dimensiones fijas (diapositiva 34).
D_PCA = 20
D_PCA_FISHER = 100
D_LDA_MAX = 20

# Búsqueda (diapositivas 38-41).
N_FOLDS = 3
N_ITER_RANDOM = 6
SCORING = {"f1_macro": "f1_macro", "accuracy": "accuracy"}
REFIT = "f1_macro"

REPRESENTACIONES = ("PCA", "LDA", "Fisherfaces")
ALGORITMOS = ("RF", "ADA", "GB")
ESTRATEGIAS = ("Grid", "Random")

NOMBRES_ALGORITMOS = {
    "RF": "Random Forest",
    "ADA": "AdaBoost",
    "GB": "Gradient Boosting",
}


def dimension_lda(n_clases: int) -> int:
    """LDA queda acotada a C - 1; el enunciado pide min(20, C - 1)."""
    return min(D_LDA_MAX, n_clases - 1)


def crear_representaciones(n_clases: int) -> dict:
    """Embeddings sin ajustar. Se vuelven a aprender dentro de cada fold."""
    d = dimension_lda(n_clases)
    return {
        "PCA": PCA(n_components=D_PCA, svd_solver="full", random_state=RANDOM_STATE),
        "LDA": LDA(n_components=d, solver="svd"),
        "Fisherfaces": Pipeline(
            [
                ("pca", PCA(n_components=D_PCA_FISHER, svd_solver="full",
                            random_state=RANDOM_STATE)),
                ("lda", LDA(n_components=d, solver="svd")),
            ]
        ),
    }


def crear_ensambles() -> dict:
    """Ensambles con los parámetros fijos de las diapositivas 35-37."""
    return {
        "RF": RandomForestClassifier(
            bootstrap=True,
            max_features="sqrt",
            n_jobs=1,
            random_state=RANDOM_STATE,
        ),
        "ADA": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
            random_state=RANDOM_STATE,
        ),
        "GB": GradientBoostingClassifier(
            loss="log_loss",
            subsample=1.0,
            random_state=RANDOM_STATE,
        ),
    }


_P = "clasificador__"

# 12 combinaciones por algoritmo; Grid las recorre todas y Random muestrea 6.
ESPACIOS = {
    "RF": {
        _P + "n_estimators": [100, 200],
        _P + "max_depth": [10, 20, None],
        _P + "min_samples_leaf": [1, 2],
    },
    "ADA": {
        _P + "n_estimators": [100, 200],
        _P + "learning_rate": [0.05, 0.1, 1.0],
        _P + "estimator__max_depth": [1, 2],
    },
    "GB": {
        _P + "n_estimators": [50, 100],
        _P + "learning_rate": [0.05, 0.1],
        _P + "max_depth": [1, 2, 3],
    },
}


def tamano_espacio(algoritmo: str) -> int:
    total = 1
    for valores in ESPACIOS[algoritmo].values():
        total *= len(valores)
    return total
