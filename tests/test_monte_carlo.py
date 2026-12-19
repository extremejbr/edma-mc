import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight

from edma_mc import aprendizado, cenarios, dados, modelos
from edma_mc.dados import ALVO
from edma_mc.executar import executar
from edma_mc.monte_carlo import avaliar_modelos_monte_carlo


@pytest.fixture
def cenario_c8(cfg):
    _, _, pop = dados.preparar_base(cfg)
    splits = dados.gerar_splits(pop.df_base[ALVO], 4, 0.3, 7)
    X, y, splits = dados.preparar_cenario(pop.df_base, cenarios.C8, splits)
    return X, y, splits


def test_cenarios():
    assert {k: len(v) for k, v in cenarios.PADRAO.items()} == {
        "C_EAD": 30, "C0": 18, "C1": 5, "C2": 12, "C3": 17, "C4": 16,
        "C5": 16, "C6": 13, "C7": 8, "C8": 8}
    assert set(cenarios.C0) | set(cenarios.C2) == set(cenarios.C_EAD)
    assert len(cenarios.VARIANTES_C8) == 57
    assert cenarios.VARIANTES_C8["C8_04a_06c_07"] == ["SF1204a", "SF1206c", "SF1207",
                                                     "a03sexo_dicot", "a05idade"]
    assert len(cenarios.selecionar(["padrao", "C8_04a_04b"])) == 11


@pytest.mark.parametrize("nome", modelos.MODELOS)
def test_todos_os_modelos_ajustam(nome, cenario_c8):
    X, y, splits = cenario_c8
    r = avaliar_modelos_monte_carlo(X, y, modelos.construir_pipelines(cenarios.C8, [nome]),
                                    splits[:2])[nome]
    assert len(r.df_metricas) == 2
    assert r.medias_finais["media_matriz_confusao"].sum() == pytest.approx(len(splits[0][1]))


def test_equivale_ao_laco_original(cenario_c8):
    """Mesmo resultado do laço sequencial do notebook original."""
    X, y, splits = cenario_c8
    nome = "Logistic Regression"
    pipe = modelos.construir_pipeline(nome, cenarios.C8)
    f1_orig = []
    for tr, te in splits:
        m = clone(pipe)
        m.fit(X.iloc[tr], y.iloc[tr], classifier__sample_weight=compute_sample_weight("balanced", y.iloc[tr]))
        f1_orig.append(f1_score(y.iloc[te], m.predict(X.iloc[te])))
    r = avaliar_modelos_monte_carlo(X, y, {nome: pipe}, splits)[nome]
    np.testing.assert_allclose(r.df_metricas["f1_score"], f1_orig)


def test_paralelo_igual_sequencial(cenario_c8):
    X, y, splits = cenario_c8
    pipes = modelos.construir_pipelines(cenarios.C8, ["Random Forest", "MLP"])
    seq = avaliar_modelos_monte_carlo(X, y, pipes, splits, n_jobs=1)
    par = avaliar_modelos_monte_carlo(X, y, pipes, splits, n_jobs=2)
    for nome in pipes:
        pd.testing.assert_frame_equal(seq[nome].df_metricas, par[nome].df_metricas)


def test_curva_aprendizado_paralela_igual(cenario_c8):
    X, y, splits = cenario_c8
    pipe = modelos.construir_pipeline("Decision Tree", cenarios.C8)
    a = aprendizado.curva_aprendizado_mc(pipe, X, y, splits, [0.5, 1.0], 2, 42, n_jobs=1)
    b = aprendizado.curva_aprendizado_mc(pipe, X, y, splits, [0.5, 1.0], 2, 42, n_jobs=2)
    pd.testing.assert_frame_equal(a, b)


def test_execucao_completa(cfg):
    cfg.update(cenarios=["C1", "C8_04a_04b"], modelos=["Decision Tree", "Logistic Regression"])
    cfg["etapas"].update(qui2=True, correlacao=True)
    todos = executar(cfg)
    assert list(todos) == ["C1", "C8_04a_04b"]

    base = next((p for p in todos["C1"]["save_dir"].parents if (p / "fluxo_amostral.csv").exists()))
    for arq in ["fluxo_amostral.csv", "splits_monte_carlo.npz", "configuracao_execucao.json",
                "C1-tsne.png", "C1-tsne.pdf", "vif/resumo_vif.csv", "vif/C1_vif.csv",
                "qui2_C1.csv", "spearman_C1.png",
                "C1/metricas_por_repeticao_C1.csv", "C1/resultados_medios_C1.csv",
                "C1/melhor_repeticao_C1.csv", "C1/curvas_aprendizado.csv",
                "C1/Decision Tree-matriz-media.png", "C1/Decision Tree-matriz-confusao.png",
                "C1/Decision Tree-curva-acumulada.png", "C1/Decision Tree-curva-aprendizado.png"]:
        assert (base / arq).exists(), arq
    assert not list(base.glob("dataset-socio-vida-*.csv"))  # base analítica não é salva por padrão

    reg = json.loads((base / "configuracao_execucao.json").read_text(encoding="utf-8"))
    assert reg["n_repeticoes"] == 4 and reg["cenarios"]["C1"] == cenarios.C1

    medios = pd.read_csv(base / "C1/resultados_medios_C1.csv")
    assert list(medios.columns[:3]) == ["Modelo", "Accuracy Média", "Std Accuracy"]
    assert "Balanced Acc Média" in medios.columns
