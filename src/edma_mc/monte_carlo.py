"""Validação Monte Carlo com partições fixas e pareadas.

A função não sorteia partições: recebe a lista ``splits`` gerada uma única vez com
semente fixa. Assim, a repetição *i* é a mesma divisão treino/teste para todos os
modelos e cenários, o que torna equitativa a comparação descritiva (média ± DP das
repetições e regra de um desvio padrão). Não são aplicados testes de hipótese: as
partições e os cenários compartilham participantes, e as repetições não são
independentes (Nadeau e Bengio, 2003).

As repetições são independentes e podem rodar em paralelo (``n_jobs``) sem alterar
a ordem nem as sementes; a saída é a mesma da execução sequencial.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.utils.class_weight import compute_sample_weight

log = logging.getLogger(__name__)

METRICAS = ["accuracy", "f1_score", "precision", "recall", "especificidade",
            "balanced_accuracy", "prop_pred_pos", "prop_real_pos"]


def metricas_binarias(y_true, y_pred, pos_label: int = 1) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vn, fp, fn, vp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        "precision": precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        "especificidade": vn / (vn + fp) if (vn + fp) > 0 else np.nan,
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "prop_pred_pos": float(np.mean(y_pred == pos_label)),
        "prop_real_pos": float(np.mean(y_true == pos_label)),
        "vn": int(vn), "fp": int(fp), "fn": int(fn), "vp": int(vp),
    }


def ajustar_balanceado(pipeline, X, y):
    """Clona e ajusta o pipeline com pesos de amostra 'balanced' calculados sobre ``y``."""
    modelo = clone(pipeline)
    modelo.fit(X, y, classifier__sample_weight=compute_sample_weight("balanced", y))
    return modelo


def _avaliar_particao(pipeline, X, y, idx_treino, idx_teste, pos_label):
    modelo = ajustar_balanceado(pipeline, X.iloc[idx_treino], y.iloc[idx_treino])
    y_pred = modelo.predict(X.iloc[idx_teste])
    return metricas_binarias(y.iloc[idx_teste], y_pred, pos_label), np.asarray(y_pred)


@dataclass
class ResultadoModelo:
    df_metricas: pd.DataFrame          # uma linha por repetição
    predicoes: list[np.ndarray]        # y_pred de cada repetição (alinhado a splits[i][1])
    y_teste: list[np.ndarray]          # y verdadeiro de cada repetição

    @property
    def medias_finais(self) -> dict:
        d = self.df_metricas
        medias = {"media_prop_real_pos": d["prop_real_pos"].mean()}
        for m in METRICAS:
            if m != "prop_real_pos":
                medias[f"media_{m}"] = d[m].mean()
                medias[f"std_{m}"] = d[m].std()
        medias["media_matriz_confusao"] = d[["vn", "fp", "fn", "vp"]].mean().to_numpy().reshape(2, 2)
        return medias

    @property
    def idx_melhor(self) -> int:
        """Posição da repetição de maior F1 (a primeira, em caso de empate)."""
        return int(self.df_metricas["f1_score"].idxmax())

    @property
    def melhor_repeticao(self) -> dict:
        i = self.idx_melhor
        r = self.df_metricas.iloc[i].to_dict()
        r["repeticao"] = int(r["repeticao"])
        r["y_true"], r["y_pred"] = self.y_teste[i], self.predicoes[i]
        return r


def avaliar_modelos_monte_carlo(X: pd.DataFrame, y: pd.Series, pipelines: dict, splits,
                                pos_label: int = 1, n_jobs: int = 1) -> dict[str, ResultadoModelo]:
    """Treina e avalia cada pipeline em todas as partições.

    X, y   : dados do cenário, com índice posicional 0..n-1 alinhado aos splits.
    splits : lista de tuplas ``(idx_treino, idx_teste)`` — a mesma para todos os modelos.
    n_jobs : repetições em paralelo (joblib); ``1`` = sequencial.
    """
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    resultados = {}
    for nome, pipeline in pipelines.items():
        log.info("Treinando %s em %d partições...", nome, len(splits))
        saidas = Parallel(n_jobs=n_jobs)(
            delayed(_avaliar_particao)(pipeline, X, y, tr, te, pos_label) for tr, te in splits)
        df = pd.DataFrame([m for m, _ in saidas])
        df.insert(0, "repeticao", np.arange(1, len(splits) + 1))
        resultados[nome] = ResultadoModelo(
            df_metricas=df,
            predicoes=[p for _, p in saidas],
            y_teste=[y.iloc[te].to_numpy() for _, te in splits],
        )
        log.info("  %s: F1 médio = %.4f", nome, df["f1_score"].mean())
    return resultados
