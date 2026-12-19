import numpy as np
import pandas as pd
import pytest

from edma_mc import aprendizado, cenarios, dados, modelos
from edma_mc.dados import ALVO
from edma_mc.executar import executar
from edma_mc.monte_carlo import avaliar_modelos_monte_carlo
from edma_mc.relatorios import metricas_longas

FRACOES = [0.5, 1.0]


@pytest.fixture
def cenario_c8(cfg):
    _, _, pop = dados.preparar_base(cfg)
    splits = dados.gerar_splits(pop.df_base[ALVO], 3, 0.3, 7)
    return dados.preparar_cenario(pop.df_base, cenarios.C8, splits)


def test_paralelo_igual_sequencial(cenario_c8):
    X, y, splits = cenario_c8
    pipe = modelos.construir_pipeline("Decision Tree", cenarios.C8)
    a = aprendizado.curva_aprendizado_mc(pipe, X, y, splits, FRACOES, 42, n_jobs=1)
    b = aprendizado.curva_aprendizado_mc(pipe, X, y, splits, FRACOES, 42, n_jobs=2)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 3 * len(FRACOES) * 2 * 4


def test_subamostras_pareadas_entre_modelos_e_ordem(cenario_c8):
    """A subamostra (r, f) não depende do modelo nem de quais partições rodam."""
    X, y, splits = cenario_c8
    dt = aprendizado.curva_aprendizado_mc(modelos.construir_pipeline("Decision Tree", cenarios.C8),
                                          X, y, splits, FRACOES, 42)
    lr = aprendizado.curva_aprendizado_mc(modelos.construir_pipeline("Logistic Regression", cenarios.C8),
                                          X, y, splits, FRACOES, 42)
    cols = ["repeticao", "fracao", "n_treino", "prev_treino"]
    pd.testing.assert_frame_equal(dt[cols], lr[cols])
    # rodar só a 3ª partição dá a mesma subamostra que no conjunto completo
    linhas = aprendizado._avaliar_particao(modelos.construir_pipeline("Decision Tree", cenarios.C8),
                                           X, y, 3, *splits[2], FRACOES, 42)
    so3 = pd.DataFrame(linhas)
    pd.testing.assert_frame_equal(so3.reset_index(drop=True),
                                  dt[dt.repeticao == 3].reset_index(drop=True))


def test_ponto_final_reproduz_monte_carlo(cenario_c8):
    X, y, splits = cenario_c8
    pipes = modelos.construir_pipelines(cenarios.C8, ["Decision Tree", "MLP"])
    mc = avaliar_modelos_monte_carlo(X, y, pipes, splits)
    curvas = aprendizado.curvas_aprendizado_modelos(X, y, pipes, splits, FRACOES, 42)
    v = aprendizado.verificar_contra_mc(curvas, metricas_longas("C8", mc), "C8")
    assert v["reproduz_mc"].all() and (v["repeticoes"] == 3).all()


def test_checkpoint_retomado(cenario_c8, tmp_path, monkeypatch):
    X, y, splits = cenario_c8
    pipes = modelos.construir_pipelines(cenarios.C8, ["Decision Tree"])
    a = aprendizado.curvas_aprendizado_modelos(X, y, pipes, splits, FRACOES, dir_parciais=tmp_path)
    assert (tmp_path / "curva_Decision_Tree.csv").exists()

    def falha(*_, **__):
        raise AssertionError("deveria ter usado o checkpoint")
    monkeypatch.setattr(aprendizado, "curva_aprendizado_mc", falha)
    b = aprendizado.curvas_aprendizado_modelos(X, y, pipes, splits, FRACOES, dir_parciais=tmp_path)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    # checkpoint de outra configuração (outras frações) não é reaproveitado
    with pytest.raises(AssertionError, match="checkpoint"):
        aprendizado.curvas_aprendizado_modelos(X, y, pipes, splits, [0.3, 1.0], dir_parciais=tmp_path)


def test_so_curvas_com_referencia(cfg):
    """Execução só de curvas, verificada contra uma execução Monte Carlo anterior."""
    cfg.update(cenarios=["C1"], modelos=["Logistic Regression"])
    cfg["etapas"].update(vif=False, tsne=False, matrizes_confusao=False, curvas_acumuladas=False)
    ref = executar(cfg)["C1"]["save_dir"].parent

    cfg["etapas"]["monte_carlo"] = False
    cfg["saida"]["sufixo"] = "_curvas"
    cfg["curva_aprendizado"]["referencia_mc"] = str(ref)
    base = executar(cfg)["C1"]["save_dir"].parent
    assert not (base / "C1" / "metricas_por_repeticao_C1.csv").exists()
    n_treino = len(np.load(base / "splits_monte_carlo.npz")["treino"][0])
    v = pd.read_csv(base / f"verificacao_ponto_{n_treino}_vs_mc.csv")
    assert v["reproduz_mc"].all() and v["Referencia"].eq(str(ref)).all()


def test_retomada_exige_mesmas_particoes(cfg):
    cfg.update(cenarios=["C1"], modelos=["Decision Tree"])
    cfg["etapas"].update(vif=False, tsne=False, monte_carlo=False)
    base = executar(cfg)["C1"]["save_dir"].parent
    cfg["saida"]["retomar_de"] = base.name
    cfg["monte_carlo"]["seed_splits"] = 1
    with pytest.raises(ValueError, match="partições diferem"):
        executar(cfg)
