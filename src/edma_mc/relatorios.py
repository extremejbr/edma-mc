"""Tabelas de resultados por cenário e arquivos de reprodutibilidade.

As tabelas e os nomes de arquivo são os mesmos da versão em notebook, para não
quebrar a consolidação posterior dos resultados.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .monte_carlo import ResultadoModelo


def tabela_medios(resultados: dict[str, ResultadoModelo]) -> pd.DataFrame:
    linhas = []
    for nome, r in resultados.items():
        m = r.medias_finais
        linhas.append({
            "Modelo": nome,
            "Accuracy Média": m["media_accuracy"] * 100, "Std Accuracy": m["std_accuracy"] * 100,
            "F1-score Média": m["media_f1_score"] * 100, "Std F1-score": m["std_f1_score"] * 100,
            "Precisão Média": m["media_precision"] * 100, "Std Precisão": m["std_precision"] * 100,
            "Recall Média": m["media_recall"] * 100, "Std Recall": m["std_recall"] * 100,
            "Pred. Positivo Média": m["media_prop_pred_pos"] * 100,
            "Std Pred. Positivo": m["std_prop_pred_pos"] * 100,
            "Positivos Reais": m["media_prop_real_pos"] * 100,
        })
    return pd.DataFrame(linhas).round(2)


def tabela_extra(resultados: dict[str, ResultadoModelo]) -> pd.DataFrame:
    """Especificidade e acurácia balanceada (média e dp, em %)."""
    linhas = []
    for nome, r in resultados.items():
        d = r.df_metricas
        linhas.append({
            "Modelo": nome,
            "Especificidade Média": d["especificidade"].mean() * 100,
            "Std Especificidade": d["especificidade"].std() * 100,
            "Balanced Acc Média": d["balanced_accuracy"].mean() * 100,
            "Std Balanced Acc": d["balanced_accuracy"].std() * 100,
        })
    return pd.DataFrame(linhas).round(2)


def tabela_melhores(resultados: dict[str, ResultadoModelo]) -> pd.DataFrame:
    linhas = []
    for nome, r in resultados.items():
        b = r.melhor_repeticao
        linhas.append({"Modelo": nome, "Repetição": b["repeticao"],
                       "Accuracy": b["accuracy"] * 100, "F1-score": b["f1_score"] * 100,
                       "Precisão": b["precision"] * 100, "Recall": b["recall"] * 100})
    return pd.DataFrame(linhas).round(2)


def metricas_longas(nome_cenario: str, resultados: dict[str, ResultadoModelo]) -> pd.DataFrame:
    partes = []
    for nome, r in resultados.items():
        d = r.df_metricas.copy()
        d.insert(0, "Modelo", nome)
        d.insert(0, "Cenario", nome_cenario)
        partes.append(d)
    return pd.concat(partes, ignore_index=True)


def salvar_tabelas_cenario(nome_cenario: str, resultados: dict[str, ResultadoModelo],
                           save_dir: Path) -> dict[str, pd.DataFrame]:
    save_dir.mkdir(parents=True, exist_ok=True)
    medios, extra, melhores = (tabela_medios(resultados), tabela_extra(resultados),
                               tabela_melhores(resultados))
    metricas_longas(nome_cenario, resultados).to_csv(
        save_dir / f"metricas_por_repeticao_{nome_cenario}.csv", index=False)
    medios.merge(extra, on="Modelo").to_csv(
        save_dir / f"resultados_medios_{nome_cenario}.csv", index=False)
    melhores.to_csv(save_dir / f"melhor_repeticao_{nome_cenario}.csv", index=False)
    return {"medios": medios, "extra": extra, "melhores": melhores}


def _versoes() -> dict:
    import importlib.metadata as md
    versoes = {"python": sys.version.split()[0]}
    for pacote in ("scikit-learn", "xgboost", "lightgbm", "catboost", "numpy", "pandas", "joblib"):
        try:
            versoes[pacote] = md.version(pacote)
        except md.PackageNotFoundError:
            versoes[pacote] = None
    return versoes


def salvar_reprodutibilidade(base: Path, execucao: str, cfg: dict, fluxo: pd.DataFrame,
                             splits, n_populacao: int, prevalencia: float,
                             modelos: list[str], cenarios: dict[str, list[str]]) -> None:
    """Fluxo amostral, índices das partições e configuração/versões da execução."""
    base.mkdir(parents=True, exist_ok=True)
    fluxo.to_csv(base / "fluxo_amostral.csv", index=False)
    np.savez(base / "splits_monte_carlo.npz",
             treino=np.array([s[0] for s in splits]), teste=np.array([s[1] for s in splits]))
    mc, pop, ca = cfg["monte_carlo"], cfg["populacao"], cfg["curva_aprendizado"]
    registro = {
        "execucao": execucao,
        "modo_dedup": pop["modo_dedup"],
        "excluir_sem_sf12": pop["excluir_sem_sf12"],
        "seed_splits": mc["seed_splits"],
        "n_repeticoes": mc["n_repeticoes"],
        "test_size": mc["test_size"],
        "n_populacao": int(n_populacao),
        "prevalencia": float(prevalencia),
        "modelos": modelos,
        "cenarios": cenarios,
        "versoes": _versoes(),
        "curva_aprendizado": {
            "n_particoes": ca["n_particoes"] or mc["n_repeticoes"],
            "fracoes": [float(x) for x in np.linspace(0.1, 1.0, ca["n_fracoes"])],
            "seed_subamostras": f"{ca['seed']} + 1000*repeticao + indice_fracao",
            "sample_weight": "balanced, calculado no y de cada subconjunto",
            "referencia_mc": ca.get("referencia_mc"),
        },
        "n_jobs": mc.get("n_jobs", 1),
    }
    with open(base / "configuracao_execucao.json", "w", encoding="utf-8") as f:
        json.dump(registro, f, ensure_ascii=False, indent=2)
