"""Análises descritivas por cenário: Qui-quadrado, correlação de Spearman e VIF.

Todas operam sobre a mesma população do Monte Carlo (``df_base``); varia apenas o
conjunto de colunas.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

log = logging.getLogger(__name__)


def _imputar_moda(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(lambda s: s.fillna(s.mode().iloc[0] if not s.mode().empty else 0))


# ──────────────────────────────────────────────────────────────────────────────
# Qui-quadrado
# ──────────────────────────────────────────────────────────────────────────────


def qui2(df: pd.DataFrame, features: list[str], alvo: str) -> pd.DataFrame:
    """Teste Qui-quadrado de independência de cada feature com o desfecho.

    Ausentes são excluídos par a par. Ordenado por p-valor crescente.
    """
    linhas = []
    for col in (c for c in features if c in df.columns and c != alvo):
        tabela = pd.crosstab(df[col], df[alvo])
        estat, p, gl, _ = chi2_contingency(tabela)
        linhas.append({"atributo": col, "qui2": estat, "gl": gl,
                       "n": int(tabela.values.sum()), "p-valor": p})
    return pd.DataFrame(linhas).sort_values("p-valor").reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# Correlação de Spearman
# ──────────────────────────────────────────────────────────────────────────────


def correlacao_spearman(df: pd.DataFrame, features: list[str], alvo: str | None = None) -> pd.DataFrame:
    """Matriz de Spearman das features (e do desfecho, se informado); ausentes pela moda."""
    colunas = list(features) + ([alvo] if alvo and alvo not in features else [])
    sub = df[[c for c in colunas if c in df.columns]]
    n_aus = int(sub.isna().sum().sum())
    if n_aus:
        log.info("%d valores ausentes imputados pela moda para a correlação", n_aus)
    return _imputar_moda(sub).astype(float).corr(method="spearman")


# ──────────────────────────────────────────────────────────────────────────────
# Multicolinearidade (VIF)
# ──────────────────────────────────────────────────────────────────────────────
# 1. Intercepto explícito: variance_inflation_factor (statsmodels) não adiciona
#    constante; sem ela o VIF de variáveis não centradas fica inflado.
# 2. Apenas preditores: o desfecho nunca entra na matriz.
# 3. Imputação pela moda só para ausentes residuais (mesma estratégia do pipeline).
# 4. Eliminação iterativa (uma variável por vez) apenas como diagnóstico.


def preparar_X_vif(df: pd.DataFrame, colunas: list[str], alvo: str):
    colunas = [c for c in colunas if c != alvo]
    inexistentes = [c for c in colunas if c not in df.columns]
    if inexistentes:
        log.warning("Colunas inexistentes ignoradas: %s", inexistentes)
    X = df[[c for c in colunas if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    n_missing = X.isna().sum()
    X = X.apply(lambda s: s.fillna(s.mode().iloc[0]))
    constantes = [c for c in X.columns if X[c].nunique() <= 1]
    if constantes:
        log.warning("Removidas por variância nula: %s", constantes)
        X = X.drop(columns=constantes)
    return X.astype("float64"), n_missing


def calcular_vif(X: pd.DataFrame) -> pd.DataFrame:
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    Xc = sm.add_constant(X, has_constant="add")
    linhas = []
    for i, col in enumerate(Xc.columns):
        if col == "const":
            continue
        with np.errstate(divide="ignore"):
            v = variance_inflation_factor(Xc.values, i)
        linhas.append({"Variável": col, "VIF": v,
                       "Tolerância": 1.0 / v if np.isfinite(v) and v > 0 else 0.0})
    return pd.DataFrame(linhas).sort_values("VIF", ascending=False).reset_index(drop=True)


def eliminacao_iterativa_vif(X: pd.DataFrame, limiar: float = 10.0, protegidas=None):
    """Remove, uma a uma, a variável de maior VIF acima do limiar (exceto as protegidas)."""
    protegidas = set(protegidas or [])
    X_atual, historico = X.copy(), []
    while True:
        tabela = calcular_vif(X_atual)
        candidatas = tabela[(tabela["VIF"] > limiar) & ~tabela["Variável"].isin(protegidas)]
        if candidatas.empty:
            break
        removida = candidatas.iloc[0]
        historico.append({"Passo": len(historico) + 1, "Variável removida": removida["Variável"],
                          "VIF no momento da remoção": removida["VIF"]})
        log.info("VIF passo %d: remove %s (VIF = %.3f)", len(historico),
                 removida["Variável"], removida["VIF"])
        X_atual = X_atual.drop(columns=removida["Variável"])
    return tabela, pd.DataFrame(historico)


def vif_cenarios(df_base: pd.DataFrame, cenarios: dict[str, list[str]], alvo: str,
                 limiar: float = 10.0, protegidas=None, save_dir=None) -> pd.DataFrame:
    """VIF de cada cenário, eliminação iterativa e número de condição. Devolve o resumo."""
    import statsmodels.api as sm

    resumo = []
    for nome, colunas in cenarios.items():
        X, n_missing = preparar_X_vif(df_base, colunas, alvo)
        vif = calcular_vif(X)
        _, historico = eliminacao_iterativa_vif(X, limiar, protegidas)
        if save_dir:
            vif.round(4).to_csv(f"{save_dir}/{nome}_vif.csv", sep=";", decimal=",")
        Z = (X - X.mean()) / X.std(ddof=0)
        resumo.append({
            "Cenário": nome, "n": len(X), "p": X.shape[1],
            "Valores imputados": int(n_missing.sum()),
            "VIF máximo": vif["VIF"].max(),
            "Variável VIF máx.": vif.iloc[0]["Variável"],
            f"Qtd. VIF > {limiar:g}": int((vif["VIF"] > limiar).sum()),
            "Removidas (iterativo)": ", ".join(historico["Variável removida"]) if len(historico) else "—",
            "Nº de condição": np.linalg.cond(sm.add_constant(Z).values),
        })
    df_resumo = pd.DataFrame(resumo)
    if save_dir:
        df_resumo.round(4).to_csv(f"{save_dir}/resumo_vif.csv", sep=";", decimal=",", index=False)
    return df_resumo
