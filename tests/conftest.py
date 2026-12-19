"""Dados sintéticos no mesmo formato dos arquivos de entrada (nenhum dado real)."""

import numpy as np
import pandas as pd
import pytest

from edma_mc import config
from edma_mc.dados import ALVO, SF12_BINARIAS, SF12_NUMERICAS, SOCIO_BINARIAS, SOCIO_NUMERICAS

N = 160
N_SEM_SF12 = 12

CATEGORIAS_SF12 = {"SF1201": 5, "SF1205": 5, "SF1202a": 3, "SF1202b": 3,
                   "SF1203a": 2, "SF1203b": 2, "SF1204a": 2, "SF1204b": 2,
                   "SF1206a": 6, "SF1206b": 6, "SF1206c": 6, "SF1207": 6}


def gerar_sintetico(n=N, n_sem_sf12=N_SEM_SF12, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.65, n)
    socio = pd.DataFrame({c: rng.integers(0, 2, n) for c in SOCIO_BINARIAS})
    socio["a05idade"] = rng.integers(18, 70, n)
    socio["a14qtirm"] = rng.integers(0, 8, n)
    socio["SuicidioFam_num"] = rng.integers(0, 3, n)
    socio["constante"] = 1
    socio[ALVO] = y

    completo = pd.DataFrame({"a05idade": socio["a05idade"], "id": np.arange(n)})
    for col, k in CATEGORIAS_SF12.items():
        # sinal fraco associado ao desfecho para que os modelos aprendam algo
        base = rng.integers(1, k + 1, n)
        completo[col] = np.clip(base + y * rng.integers(0, 2, n), 1, k).astype(float)
    completo.loc[: n_sem_sf12 - 1, list(CATEGORIAS_SF12)] = np.nan
    return socio[SOCIO_BINARIAS + SOCIO_NUMERICAS + ["constante", ALVO]], completo


@pytest.fixture
def arquivos(tmp_path):
    socio, completo = gerar_sintetico()
    p_socio, p_completo = tmp_path / "socio.csv", tmp_path / "completo.csv"
    socio.to_csv(p_socio, index=False)
    completo.to_csv(p_completo, sep=";", index=False)
    return p_socio, p_completo


@pytest.fixture
def cfg(arquivos, tmp_path):
    p_socio, p_completo = arquivos
    return config.carregar(
        dados={"socio": {"caminho": str(p_socio)}, "completo": {"caminho": str(p_completo)}},
        saida={"diretorio": str(tmp_path / "resultados")},
        populacao={"n_esperado": N - N_SEM_SF12},
        monte_carlo={"n_repeticoes": 4, "n_jobs": 1},
        curva_aprendizado={"n_particoes": 2, "n_fracoes": 3},
    )
