import numpy as np
import pandas as pd
import pytest

from edma_mc import dados
from edma_mc.dados import ALVO

from .conftest import N, N_SEM_SF12


def test_recodificacao_sentido_maior_pior():
    df = pd.DataFrame({"SF1203a": ["1", "2"], "SF1202a": ["1", "3"], "SF1206a": ["1", "6"],
                       "SF1206c": ["1", "6"], "SF1207": ["1", "6"], "SF1201": [1.0, 5.0]})
    r = dados.recodificar_sf12(df)
    assert r["SF1203a"].tolist() == [1, 0]
    assert r["SF1202a"].tolist() == [2, 0]
    assert r["SF1206a"].tolist() == [0, 5]
    assert r["SF1206c"].tolist() == [5, 0]
    assert r["SF1207"].tolist() == [5, 0]
    assert r["SF1201"].tolist() == [1, 5]


def test_recodificacao_falha_fora_do_mapa():
    with pytest.raises(ValueError, match="SF1207"):
        dados.recodificar_sf12(pd.DataFrame({"SF1207": ["7"]}))


def test_ausentes_preservados():
    r = dados.recodificar_sf12(pd.DataFrame({"SF1203a": ["1", None, " "]}))
    assert r["SF1203a"].isna().tolist() == [False, True, True]


def test_preparar_base_fluxo(cfg):
    df, _, pop = dados.preparar_base(cfg)
    assert "constante" not in df.columns
    assert len(pop.df_base) == N - N_SEM_SF12
    assert pop.fluxo["n"].tolist() == [N, N, N, N - N_SEM_SF12]
    assert pop.df_base[dados.SF12_ITENS].notna().all().all()


def test_n_esperado_divergente(cfg):
    cfg["populacao"]["n_esperado"] = 1
    with pytest.raises(ValueError, match="esperado 1"):
        dados.preparar_base(cfg)


def test_splits_estratificados_e_reprodutiveis():
    y = pd.Series(np.r_[np.zeros(30), np.ones(70)].astype(int))
    a = dados.gerar_splits(y, 5, 0.3, 1)
    b = dados.gerar_splits(y, 5, 0.3, 1)
    assert all((ta == tb).all() and (sa == sb).all() for (ta, sa), (tb, sb) in zip(a, b))
    assert all(abs(y.iloc[te].mean() - 0.7) < 0.05 for _, te in a)


def test_modo_legado_deduplica_no_subespaco(cfg):
    _, _, pop = dados.preparar_base(cfg)
    X, y, s = dados.preparar_cenario(pop.df_base, ["a03sexo_dicot"], None, ALVO,
                                     "subespaco_legado", n_splits=2, test_size=0.5, seed=0)
    assert len(X) <= 4 and len(s) == 2
