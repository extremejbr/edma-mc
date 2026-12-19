"""Curvas de aprendizado sobre as mesmas partições do Monte Carlo.

Para cada partição *r* (1…R) e fração *f* do treino (índice *j*):

* *f* < 1: subamostra estratificada do treino da partição, com
  ``random_state = seed + 1000·r + j``. Como população e desfecho são os mesmos em todos
  os cenários, a subamostra (*r*, *f*) é a mesma para todos os modelos e cenários
  (pareada) e não depende da ordem de execução nem do paralelismo;
* *f* = 1: treino completo da partição, isto é, exatamente o ajuste do Monte Carlo na
  repetição *r* (ver :func:`verificar_contra_mc`).

O modelo é ajustado com pesos 'balanced' calculados sobre cada subconjunto e avaliado no
próprio subconjunto e no teste da partição.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split

from .monte_carlo import ajustar_balanceado

log = logging.getLogger(__name__)

FRACOES_PADRAO = np.linspace(0.1, 1.0, 8)
METRICAS = ("f1", "recall", "especificidade", "balanced_accuracy")
# métrica da curva -> coluna de metricas_por_repeticao_<cenário>.csv
METRICAS_MC = {"f1": "f1_score", "recall": "recall", "especificidade": "especificidade",
               "balanced_accuracy": "balanced_accuracy"}
# Modelos com paralelismo interno: as partições rodam em sequência para não sobrecarregar
# a CPU. Só muda o tempo, não o resultado.
MODELOS_SEQUENCIAIS = ("XGBoost", "LightGBM", "CatBoost")


def _metricas(y_true, y_pred) -> dict:
    vn, fp, fn, vp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "especificidade": vn / (vn + fp) if (vn + fp) else np.nan,
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def semente_subamostra(seed: int, repeticao: int, indice_fracao: int) -> int:
    return seed + 1000 * repeticao + indice_fracao


def _avaliar_particao(pipeline, X, y, rep, idx_tr, idx_te, fracoes, seed) -> list[dict]:
    """Todas as frações de uma partição. Função pura: não depende da ordem nem do processo."""
    linhas = []
    X_te, y_te = X.iloc[idx_te], y.iloc[idx_te]
    for j, fr in enumerate(fracoes):
        if np.isclose(fr, 1.0):
            sub = np.asarray(idx_tr)
        else:
            sub, _ = train_test_split(np.asarray(idx_tr), train_size=float(fr),
                                      stratify=y.iloc[idx_tr],
                                      random_state=semente_subamostra(seed, rep, j))
        X_sub, y_sub = X.iloc[sub], y.iloc[sub]
        if y_sub.nunique() != 2:
            raise ValueError(f"Subconjunto sem as duas classes (rep {rep}, fração {fr:.3f})")
        modelo = ajustar_balanceado(pipeline, X_sub, y_sub)
        for conjunto, Xa, ya in (("treino", X_sub, y_sub), ("teste", X_te, y_te)):
            for metrica, valor in _metricas(ya, modelo.predict(Xa)).items():
                linhas.append(dict(repeticao=rep, fracao=float(fr), n_treino=len(sub),
                                   conjunto=conjunto, metrica=metrica, valor=valor,
                                   prev_treino=float(y_sub.mean())))
    return linhas


def curva_aprendizado_mc(pipeline, X, y, splits, fracoes=FRACOES_PADRAO, seed: int = 42,
                         n_jobs: int = 1) -> pd.DataFrame:
    """Curva em todas as partições recebidas, em paralelo por partição. DataFrame longo:
    repeticao, fracao, n_treino, conjunto, metrica, valor, prev_treino."""
    X = X.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    blocos = Parallel(n_jobs=n_jobs)(
        delayed(_avaliar_particao)(pipeline, X, y, rep, tr, te, fracoes, seed)
        for rep, (tr, te) in enumerate(splits, start=1))
    return pd.DataFrame([linha for bloco in blocos for linha in bloco])


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def _checkpoint_valido(d: pd.DataFrame, n_particoes: int, fracoes) -> bool:
    """O arquivo parcial corresponde exatamente a esta configuração?"""
    esperado = n_particoes * len(fracoes) * 2 * len(METRICAS)
    return (len(d) == esperado
            and set(d["repeticao"]) == set(range(1, n_particoes + 1))
            and np.allclose(np.sort(d["fracao"].unique()), np.sort(np.asarray(fracoes, float))))


def curvas_aprendizado_modelos(X, y, pipelines: dict, splits, fracoes=FRACOES_PADRAO,
                               seed: int = 42, n_jobs: int = 1,
                               modelos_sequenciais=MODELOS_SEQUENCIAIS,
                               dir_parciais: str | Path | None = None) -> pd.DataFrame:
    """Curvas de todos os modelos de um cenário.

    dir_parciais: se informado, salva ``curva_<modelo>.csv`` ao terminar cada modelo e
    reaproveita os arquivos válidos já existentes (retomada após interrupção).
    """
    if dir_parciais is not None:
        dir_parciais = Path(dir_parciais)
        dir_parciais.mkdir(parents=True, exist_ok=True)
    partes = []
    for nome, pipeline in pipelines.items():
        arq = dir_parciais / f"curva_{_slug(nome)}.csv" if dir_parciais else None
        if arq is not None and arq.exists():
            d = pd.read_csv(arq)
            if _checkpoint_valido(d, len(splits), fracoes):
                log.info("%s: curva retomada de %s", nome, arq)
                partes.append(d)
                continue
            log.warning("%s: checkpoint %s não corresponde à configuração; recalculando", nome, arq)
        nj = 1 if nome in set(modelos_sequenciais or ()) else n_jobs
        log.info("Curva de aprendizado: %s (%d partições, n_jobs=%s)", nome, len(splits), nj)
        d = curva_aprendizado_mc(pipeline, X, y, splits, fracoes, seed, nj)
        d.insert(0, "Modelo", nome)
        if arq is not None:
            d.to_csv(arq, index=False)
        partes.append(d)
    return pd.concat(partes, ignore_index=True)


# ──────────────────────────────────────────────────────────────────────────────
# Verificação e consolidação
# ──────────────────────────────────────────────────────────────────────────────


def verificar_contra_mc(curvas: pd.DataFrame, metricas_mc: pd.DataFrame, cenario: str,
                        tol: float = 1e-9) -> pd.DataFrame:
    """Compara o teste no ponto f = 1 com as métricas por repetição do Monte Carlo.

    ``metricas_mc`` no formato de ``metricas_por_repeticao_<cenário>.csv`` (colunas
    Modelo, repeticao, f1_score, recall, especificidade, balanced_accuracy).
    A diferença esperada é 0 (até ~1e-12).
    """
    ref = metricas_mc[["Modelo", "repeticao", *METRICAS_MC.values()]].rename(
        columns={v: f"{v}_mc" for v in METRICAS_MC.values()})
    final = (curvas[(curvas.conjunto == "teste") & np.isclose(curvas.fracao, 1.0)]
             .pivot_table(index=["Modelo", "repeticao"], columns="metrica", values="valor")
             .reset_index())
    m = final.merge(ref, on=["Modelo", "repeticao"], how="inner")
    n_esperado = curvas["repeticao"].nunique()
    linhas = []
    for modelo, g in m.groupby("Modelo", sort=False):
        difs = {f"max_dif_{k}": float(np.max(np.abs(g[k] - g[f"{v}_mc"])))
                for k, v in METRICAS_MC.items()}
        linhas.append({"Cenario": cenario, "Modelo": modelo, "repeticoes": len(g), **difs,
                       "reproduz_mc": len(g) == n_esperado and max(difs.values()) < tol})
    return pd.DataFrame(linhas)


def tabela_gap(todas: pd.DataFrame) -> pd.DataFrame:
    """Treino, teste e diferença (em %) no ponto f = 1, por cenário e modelo."""
    final = todas[np.isclose(todas.fracao, 1.0)]
    gap = (final.pivot_table(index=["Cenario", "Modelo", "metrica"], columns="conjunto",
                             values="valor", aggfunc="mean") * 100).reset_index()
    gap["gap"] = gap["treino"] - gap["teste"]
    gap = gap.pivot_table(index=["Cenario", "Modelo"], columns="metrica",
                          values=["treino", "teste", "gap"])
    gap.columns = [f"{met}_{conj}" for conj, met in gap.columns]
    ordem = [f"{m}_{c}" for m in ("recall", "f1", "especificidade", "balanced_accuracy")
             for c in ("treino", "teste", "gap")]
    return gap[ordem].reset_index()


def resumo_por_ponto(todas: pd.DataFrame) -> pd.DataFrame:
    """Média, dp e percentis 2,5–97,5 entre partições, por ponto da curva.

    Os percentis descrevem a dispersão entre partições; NÃO são IC 95% da média
    (as partições se sobrepõem e não são independentes).
    """
    return (todas.groupby(["Cenario", "Modelo", "metrica", "conjunto", "n_treino"]).valor
            .agg(media="mean", dp="std",
                 p2_5=lambda s: s.quantile(0.025), p97_5=lambda s: s.quantile(0.975))
            .reset_index())
