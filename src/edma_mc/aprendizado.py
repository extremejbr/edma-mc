"""Curvas de aprendizado sobre as partições Monte Carlo.

Para cada uma das primeiras ``n_particoes`` partições (300 na dissertação), o modelo é
treinado em frações estratificadas aleatórias do treino da partição (com pesos 'balanced' recalculados
sobre cada subconjunto) e avaliado no próprio subconjunto e no teste da partição.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split

from .monte_carlo import ajustar_balanceado

FRACOES_PADRAO = np.linspace(0.1, 1.0, 8)


def _metricas(y_true, y_pred) -> dict:
    vn, fp, fn, vp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "especificidade": vn / (vn + fp) if (vn + fp) else np.nan,
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def _tarefas(y, splits, fracoes, n_particoes, seed):
    """Lista (rep, fração, idx_subconjunto, idx_teste).

    Cada subamostra usa a semente ``seed + 1000 * rep + j``, com ``rep`` contado a partir
    de 1 e ``j`` (índice da fração) a partir de 0, como na execução das curvas da
    dissertação (20261108_154612_curvas300). A subamostra de cada par (partição, fração)
    não depende das demais, de ``n_particoes`` nem do modelo ou cenário.
    """
    tarefas = []
    for rep, (idx_tr, idx_te) in enumerate(splits[:n_particoes], start=1):
        idx_tr = np.asarray(idx_tr)
        for j, fr in enumerate(fracoes):
            if np.isclose(fr, 1.0):
                sub = idx_tr
            else:
                sub, _ = train_test_split(idx_tr, train_size=float(fr), stratify=y.iloc[idx_tr],
                                          random_state=seed + 1000 * rep + j)
            tarefas.append((rep, float(fr), sub, idx_te))
    return tarefas


def _executar(pipeline, X, y, rep, fr, sub, idx_te):
    X_sub, y_sub = X.iloc[sub], y.iloc[sub]
    if y_sub.nunique() != 2:
        raise ValueError(f"Subconjunto sem as duas classes (rep {rep}, fração {fr:.2f})")
    modelo = ajustar_balanceado(pipeline, X_sub, y_sub)
    linhas = []
    for conjunto, Xa, ya in (("treino", X_sub, y_sub), ("teste", X.iloc[idx_te], y.iloc[idx_te])):
        for metrica, valor in _metricas(ya, modelo.predict(Xa)).items():
            linhas.append(dict(repeticao=rep, fracao=fr, n_treino=len(sub), conjunto=conjunto,
                               metrica=metrica, valor=valor, prev_treino=y_sub.mean()))
    return linhas


def curva_aprendizado_mc(pipeline, X, y, splits, fracoes=FRACOES_PADRAO, n_particoes: int = 300,
                         seed: int = 42, n_jobs: int = 1) -> pd.DataFrame:
    """Devolve um DataFrame longo: repeticao, fracao, n_treino, conjunto, metrica, valor."""
    X = X.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    tarefas = _tarefas(y, splits, fracoes, n_particoes, seed)
    blocos = Parallel(n_jobs=n_jobs)(delayed(_executar)(pipeline, X, y, *t) for t in tarefas)
    return pd.DataFrame([linha for bloco in blocos for linha in bloco])


def curvas_aprendizado_modelos(X, y, pipelines: dict, splits, fracoes=FRACOES_PADRAO,
                               n_particoes: int = 300, seed: int = 42,
                               n_jobs: int = 1) -> pd.DataFrame:
    todos = []
    for nome, pipeline in pipelines.items():
        d = curva_aprendizado_mc(pipeline, X, y, splits, fracoes, n_particoes, seed, n_jobs)
        d.insert(0, "Modelo", nome)
        todos.append(d)
    return pd.concat(todos, ignore_index=True)
