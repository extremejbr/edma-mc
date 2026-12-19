"""Sobreposição entre as classes no espaço das variáveis de cada cenário (Seção 5.3.4).

Medida descritiva, que não participa do treinamento nem da avaliação dos modelos:

* **kNN** — para cada participante, proporção dos seus ``k`` vizinhos mais próximos
  (distância euclidiana) que pertencem à outra classe; média sobre a amostra. Sem relação
  entre variáveis e desfecho, o valor esperado é ``2p(1 − p)``, em que ``p`` é a prevalência
  (45,4% na amostra analítica). Quanto menor, menor a mistura local entre as classes.

  Exclusão do próprio participante (``modo``):

  - ``"primeira_coluna"`` (padrão, o da dissertação): busca ``k + 1`` vizinhos e descarta o
    primeiro. Reproduz exatamente o ``sobreposicao.csv`` da dissertação. Quando há perfis
    repetidos, o primeiro vizinho pode ser uma cópia do participante (distância 0), e o
    próprio participante pode ficar entre os ``k``; como ele é da mesma classe, o valor
    tende a ficar um pouco abaixo do da exclusão estrita nesses cenários;
  - ``"estrito"``: nunca conta o próprio participante (``kneighbors()`` sem ``X``).
    Cenários sem perfis repetidos dão o mesmo valor nos dois modos;
* **perfis** — número de perfis distintos de respostas, porcentagem de participantes com
  perfil único, porcentagem em perfis que contêm as duas classes (conflito) e o erro mínimo
  de qualquer classificador que só veja essas variáveis (em cada perfil, a classe
  minoritária é necessariamente errada).

As variáveis passam pelo mesmo pré-processamento dos modelos (imputação pela moda e
z-score), ajustado na amostra completa, o que não gera vazamento porque nada aqui é usado
na avaliação.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

K_VIZINHOS = 10


def _padronizar(X: pd.DataFrame) -> np.ndarray:
    Xi = SimpleImputer(strategy="most_frequent").fit_transform(X)
    return StandardScaler().fit_transform(Xi)


MODOS = ("primeira_coluna", "estrito")


def knn_outra_classe(X: pd.DataFrame, y, k: int = K_VIZINHOS,
                     modo: str = "primeira_coluna") -> float:
    """Proporção média (0–1) de vizinhos da outra classe entre os ``k`` mais próximos."""
    if modo not in MODOS:
        raise ValueError(f"modo deve ser um de {MODOS}")
    y = np.asarray(y)
    Z = _padronizar(X)
    if modo == "estrito":
        # kneighbors() sem X nunca devolve o próprio ponto
        _, idx = NearestNeighbors(n_neighbors=k).fit(Z).kneighbors()
    else:
        _, idx = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(Z).kneighbors(Z)
        idx = idx[:, 1:]
    return float((y[idx] != y[:, None]).mean())


def perfis(X: pd.DataFrame, y) -> dict:
    """Perfis distintos, % de participantes com perfil único, % em perfis com as duas
    classes e erro mínimo (%) de um classificador que só vê essas variáveis."""
    d = X.reset_index(drop=True).copy()
    colunas = list(d.columns)
    d["__y__"] = np.asarray(y)
    tab = (d.groupby(colunas, dropna=False)["__y__"].value_counts()
           .unstack(fill_value=0))
    tamanho = tab.sum(axis=1)
    n = len(d)
    return {
        "padroes": len(tab),
        "pct_unicos": float((tamanho == 1).sum() / n * 100),
        "pct_conflito": float(tamanho[(tab > 0).sum(axis=1) > 1].sum() / n * 100),
        "erro_min": float(tab.min(axis=1).sum() / n * 100),
    }


def sobreposicao_cenario(X: pd.DataFrame, y, k: int = K_VIZINHOS,
                         modo: str = "primeira_coluna") -> dict:
    """Todas as medidas de um cenário, em %, mais a referência ``2p(1 − p)``."""
    p = float(np.mean(y))
    return {"features": X.shape[1], **perfis(X, y),
            "knn_outra_classe": knn_outra_classe(X, y, k, modo) * 100,
            "knn_ref_sem_estrutura": 2 * p * (1 - p) * 100}


def sobreposicao_cenarios(df_base: pd.DataFrame, cenarios: dict[str, list[str]], alvo: str,
                          k: int = K_VIZINHOS, modo: str = "primeira_coluna") -> pd.DataFrame:
    """Uma linha por cenário, nas colunas de ``sobreposicao.csv`` da dissertação."""
    y = df_base[alvo].to_numpy()
    linhas = [{"Cenario": nome, **sobreposicao_cenario(df_base[feats], y, k, modo)}
              for nome, feats in cenarios.items()]
    return pd.DataFrame(linhas)
