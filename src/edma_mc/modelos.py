"""Pré-processamento, classificadores e hiperparâmetros usados no Monte Carlo.

Todos os modelos recebem o mesmo pré-processamento (imputação pela moda + z-score),
ajustado apenas no treino de cada partição, e são treinados com pesos de amostra
``'balanced'`` (ver :mod:`edma_mc.monte_carlo`).
"""

from __future__ import annotations

from typing import Callable

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEMENTE_MODELOS = 42

HIPERPARAMETROS: dict[str, dict] = {
    "Random Forest": dict(n_estimators=50, max_depth=8, min_samples_leaf=1,
                          min_samples_split=10, max_features="sqrt", n_jobs=-1),
    "XGBoost": dict(n_estimators=164, max_depth=8, learning_rate=0.016385297008979564,
                    subsample=0.7506955879751763, colsample_bytree=0.9383307429628964,
                    gamma=1.10317574508814, min_child_weight=6,
                    reg_alpha=0.027612787175114912, reg_lambda=9.568783104845407,
                    objective="binary:logistic", eval_metric="logloss", n_jobs=-1),
    "Decision Tree": dict(max_depth=8, min_samples_split=10, min_samples_leaf=1,
                          criterion="entropy"),
    "Logistic Regression": dict(solver="lbfgs", C=0.001, max_iter=2000),
    "SVM Gaussiano": dict(kernel="rbf", C=1, gamma=0.01),
    "SVM Linear": dict(kernel="linear", C=1, gamma=0.01),  # gamma é ignorado pelo kernel linear
    "SVM Gaussiano com K-Means": dict(kernel="rbf", C=1, gamma=0.01),
    "MLP": dict(hidden_layer_sizes=(128, 64), activation="logistic", solver="adam", alpha=1,
                learning_rate_init=0.1, max_iter=500, early_stopping=True,
                validation_fraction=0.5, n_iter_no_change=10),
    "LightGBM": dict(n_estimators=25, max_depth=3, learning_rate=0.01, num_leaves=15,
                     n_jobs=-1, verbosity=-1),
    "CatBoost": dict(iterations=100, depth=10, learning_rate=0.01, verbose=0,
                     allow_writing_files=False),  # não cria catboost_info/; não afeta o modelo
    "Gradient Boosting Machine": dict(n_estimators=50, max_depth=3, learning_rate=0.001,
                                      min_samples_split=5, min_samples_leaf=10),
}

KMEANS = dict(n_clusters=20, init="k-means++", n_init=10)


def _xgb(**kw):
    from xgboost import XGBClassifier
    return XGBClassifier(**kw)


def _lgb(**kw):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(**kw)


def _cat(**kw):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(**kw)


CLASSIFICADORES: dict[str, Callable] = {
    "Random Forest": RandomForestClassifier,
    "XGBoost": _xgb,
    "Decision Tree": DecisionTreeClassifier,
    "Logistic Regression": LogisticRegression,
    "SVM Gaussiano": SVC,
    "SVM Linear": SVC,
    "SVM Gaussiano com K-Means": SVC,
    "MLP": MLPClassifier,
    "LightGBM": _lgb,
    "CatBoost": _cat,
    "Gradient Boosting Machine": GradientBoostingClassifier,
}

MODELOS = list(CLASSIFICADORES)
# KNN foi excluído: KNeighborsClassifier não aceita sample_weight.


def construir_preprocessador(features: list[str]) -> ColumnTransformer:
    """Imputação pela moda + padronização z-score das features do cenário."""
    return ColumnTransformer(
        transformers=[("numeric", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("scaler", StandardScaler()),
        ]), features)],
        remainder="passthrough",
    )


def construir_pipeline(nome: str, features: list[str]) -> Pipeline:
    """Pipeline ``preprocessor -> [kmeans] -> classifier`` de um modelo."""
    if nome not in CLASSIFICADORES:
        raise KeyError(f"Modelo desconhecido: {nome!r}. Opções: {', '.join(MODELOS)}")
    clf = CLASSIFICADORES[nome](**HIPERPARAMETROS[nome], random_state=SEMENTE_MODELOS)
    passos = [("preprocessor", construir_preprocessador(features))]
    if nome == "SVM Gaussiano com K-Means":
        passos.append(("kmeans", KMeans(**KMEANS, random_state=SEMENTE_MODELOS)))
    passos.append(("classifier", clf))
    return Pipeline(steps=passos)


def construir_pipelines(features: list[str], modelos: list[str] | None = None) -> dict[str, Pipeline]:
    return {nome: construir_pipeline(nome, features) for nome in (modelos or MODELOS)}
