"""Figuras: t-SNE, matrizes de confusão, curvas Monte Carlo e de aprendizado,
Qui-quadrado e correlação de Spearman.

Todas as funções salvam a figura (quando recebem um caminho), fecham-na para não
acumular memória em execuções longas e só a exibem se ``mostrar=True``.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DPI = 300


def _finalizar(fig, caminho: str | os.PathLike | None, formatos=("png",), mostrar=False):
    if caminho is not None:
        caminho = Path(caminho)
        if caminho.suffix.lower() in (".png", ".pdf", ".svg"):
            caminho = caminho.with_suffix("")
        caminho.parent.mkdir(parents=True, exist_ok=True)
        for fmt in formatos:
            fig.savefig(caminho.with_name(f"{caminho.name}.{fmt}"),
                        dpi=DPI if fmt == "png" else None, bbox_inches="tight")
    if mostrar:
        plt.show()
    plt.close(fig)


def tsne(nome_cenario, X, y, caminho_base=None, perplexity=50, random_state=42,
         color_by=None, color_label=None, titulo_legenda="miniA08AT", mostrar=False):
    """t-SNE após imputação pela moda e z-score (mesmo pré-processamento dos modelos).

    Ajustado sobre a amostra completa do cenário: é apenas visualização e não participa
    do treinamento. ``caminho_base`` sem extensão (salva .png e .pdf).
    """
    X_prep = make_pipeline(SimpleImputer(strategy="most_frequent"), StandardScaler()).fit_transform(X)
    X_tsne = TSNE(n_components=2, perplexity=perplexity,
                  random_state=random_state).fit_transform(X_prep)

    cores = np.asarray(y if color_by is None else color_by)
    fig, ax = plt.subplots(figsize=(8, 6))
    for v in np.unique(cores):
        idx = cores == v
        ax.scatter(X_tsne[idx, 0], X_tsne[idx, 1], label=f"{v}", alpha=0.7, s=18)
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.legend(title=titulo_legenda if color_by is None else color_label)
    _finalizar(fig, caminho_base, ("png", "pdf"), mostrar)
    return X_tsne


def matriz_confusao_media(media_cm, titulo, caminho=None, mostrar=False):
    disp = ConfusionMatrixDisplay(confusion_matrix=np.round(media_cm).astype(int),
                                  display_labels=[0, 1])
    disp.plot(cmap="Blues")
    disp.ax_.set_title(f"Matriz de Confusão Média - {titulo}")
    disp.ax_.grid(False)
    disp.figure_.tight_layout()
    _finalizar(disp.figure_, caminho, mostrar=mostrar)


def matriz_confusao(y_true, y_pred, titulo, caminho=None, mostrar=False):
    disp = ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=[0, 1],
                                                   display_labels=[0, 1], cmap="Blues")
    disp.ax_.set_title(f"Matriz de Confusão - {titulo}")
    disp.ax_.grid(False)
    disp.figure_.tight_layout()
    _finalizar(disp.figure_, caminho, mostrar=mostrar)


def curva_acumulada(df_metricas: pd.DataFrame, nome_modelo, caminho=None,
                    metricas=("f1_score",), mostrar=False):
    """Valor por repetição e média acumulada das métricas ao longo do Monte Carlo."""
    d = df_metricas.sort_values("repeticao")
    fig, ax = plt.subplots(figsize=(10, 6))
    for m in metricas:
        ax.plot(d["repeticao"], d[m], linestyle="-", alpha=0.4, label=f"{m} (valor individual)")
        ax.plot(d["repeticao"], d[m].expanding().mean(), linewidth=2, label=f"{m} (média acumulada)")
    ax.set_title(f"Curvas de resultados \nModelo: {nome_modelo}")
    ax.set_xlabel("Número de repetições Monte Carlo")
    ax.set_ylabel("Valor")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _finalizar(fig, caminho, mostrar=mostrar)


def curva_aprendizado(d: pd.DataFrame, nome_modelo, prevalencia, n_particoes, caminho=None,
                      nome_cenario=None, metricas=("f1", "balanced_accuracy"), mostrar=False):
    """Média ± dp por tamanho de treino, com a referência do classificador trivial."""
    f1_trivial = 2 * prevalencia / (1 + prevalencia)   # F1 de prever sempre positivo
    g = d.groupby(["metrica", "conjunto", "n_treino"]).valor.agg(["mean", "std"]).reset_index()
    fig, axs = plt.subplots(1, len(metricas), figsize=(6 * len(metricas), 4.5), squeeze=False)
    for ax, met in zip(axs[0], metricas):
        for conj, cor, mk in (("treino", "#2a78d6", "o"), ("teste", "#eb6834", "s")):
            s = g[(g.metrica == met) & (g.conjunto == conj)]
            ax.plot(s.n_treino, s["mean"], marker=mk, color=cor, label=conj.capitalize())
            ax.fill_between(s.n_treino, s["mean"] - s["std"], s["mean"] + s["std"],
                            color=cor, alpha=0.15)
        if met == "f1":
            ax.axhline(f1_trivial, color="#52514e", ls="--", lw=1,
                       label=f"Trivial (tudo positivo) = {f1_trivial:.3f}")
        if met == "balanced_accuracy":
            ax.axhline(0.5, color="#52514e", ls="--", lw=1, label="Acaso = 0,5")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Tamanho do conjunto de treino")
        ax.set_ylabel(met)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    rotulo = f"{nome_cenario} — {nome_modelo}" if nome_cenario else nome_modelo
    fig.suptitle(f"Curva de aprendizado — {rotulo} ({n_particoes} partições MC; média ± dp)")
    fig.tight_layout()
    _finalizar(fig, caminho, ("png", "pdf"), mostrar)


def qui2(resultados: pd.DataFrame, nome_cenario, alpha=0.05, top_n=50, caminho_base=None,
         titulo=False, mostrar=False):
    """Barras de -log10(p) com linha de corte em p = alpha."""
    top = resultados.head(top_n)
    corte = -np.log10(alpha)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(top["atributo"], -np.log10(top["p-valor"]),
           color=np.where(top["p-valor"] < alpha, "tab:blue", "lightgray"))
    ax.axhline(corte, linestyle="--", color="gray", linewidth=1)
    ax.text(len(top) - 0.5, corte + 0.6, f"p = {alpha:.2f}".replace(".", ","),
            ha="right", va="bottom", fontsize=9, color="gray")
    ax.set_ylabel(r"$-\log_{10}(p)$")
    ax.tick_params(axis="x", rotation=90)
    if titulo:
        ax.set_title(f"Associação univariada (Qui-quadrado) — {nome_cenario}")
    fig.tight_layout()
    _finalizar(fig, caminho_base, ("pdf", "png"), mostrar)


def correlacao(corr: pd.DataFrame, caminho_base=None, figsize=None, font_scale=2,
               formatos=("png", "pdf"), mostrar=False):
    """Mapa de calor da matriz de correlação de Spearman."""
    import seaborn as sns

    n = len(corr)
    if figsize is None:
        tam = max(10, min(n * 1.4, 30))
        figsize = (tam, max(8, tam * 0.85))
    fs = max(12, 30 - n // 2)
    with sns.plotting_context("notebook", font_scale=font_scale), sns.axes_style("darkgrid"):
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1,
                    xticklabels=corr.columns, yticklabels=corr.columns,
                    linewidths=0.5, linecolor="white", annot_kws={"fontsize": max(15, fs)},
                    cbar_kws={"label": "Correlação de Spearman"}, ax=ax)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha="center", fontsize=fs)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=fs)
        fig.tight_layout()
        _finalizar(fig, caminho_base, formatos, mostrar)
