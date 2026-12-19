"""Elegibilidade, comparações, sensibilidade aos limiares, pergunta (iv) e sobreposição."""

import numpy as np
import pandas as pd
import pytest

from edma_mc import avaliacao as av
from edma_mc import sobreposicao as so


def _linha(cen, modelo, recall, dp_recall, esp, f1=80.0, dp_f1=2.0, prec=79.0):
    return {"Cenario": cen, "Modelo": modelo, "Recall Média": recall, "Std Recall": dp_recall,
            "Especificidade Média": esp, "F1-score Média": f1, "Std F1-score": dp_f1,
            "Precisão Média": prec}


@pytest.fixture
def medios():
    return pd.DataFrame([
        # sem elegível: Sens+Esp máx. 1,22 (como o C7)
        _linha("CX", "A", 53.70, 3.77, 68.38),
        _linha("CX", "B", 57.96, 4.26, 57.76),
        # melhor = A (85,69 ± 2,66); B semelhante e mais estável; C reprova em Esp.;
        # D reprova em discriminação e em DP do F1
        _linha("CY", "A", 85.69, 2.66, 57.96, f1=82.40),
        _linha("CY", "B", 84.18, 2.10, 58.87, f1=81.73),
        _linha("CY", "C", 88.00, 2.00, 45.00, f1=83.00),
        _linha("CY", "D", 30.57, 37.04, 74.05, dp_f1=34.35),
        # cenário semelhante ao CY (diferença 0,51 < 2,66), como C5 × C6
        _linha("CZ", "A", 85.18, 2.71, 58.29, f1=82.18),
    ])


def test_criterios(medios):
    e = av.elegibilidade(medios).set_index(["Cenario", "Modelo"])
    assert e.loc[("CX", "A"), "Sens+Esp"] == pytest.approx(1.2208)
    assert not e.loc[("CX", "A"), "Elegível"]
    assert e.loc[("CY", "C"), "Critérios não atendidos"] == "Especificidade"
    assert e.loc[("CY", "D"), "Critérios não atendidos"] == "Discriminação, Estabilidade"
    assert e.loc[("CY", "A"), "Elegível"] and e.loc[("CY", "B"), "Elegível"]


def test_resumo_cenario(medios):
    r = av.resumo_cenarios(av.elegibilidade(medios)).set_index("Cenario")
    assert r.loc["CX", "Elegíveis"] == 0 and not r.loc["CX", "Atende"]
    assert r.loc["CY", "Melhor modelo"] == "A"           # C tem Recall maior, mas é inelegível
    assert r.loc["CY", "Pior Recall"] == pytest.approx(30.57)   # o pior caso inclui inelegíveis
    assert r.loc["CY", "Semelhantes (Recall a < 1 DP)"] == "B"
    assert r.loc["CY", "Alternativa mais estável"] == "B"
    assert r.loc["CY", "Consistente"]


def test_comparacao_entre_cenarios(medios):
    resumo = av.resumo_cenarios(av.elegibilidade(medios))
    c = av.comparar_cenarios(resumo, ["CX", "CY", "CZ"]).set_index("Cenario")
    assert c.loc["CX", "Situação"] == "não atende"
    assert c.loc["CY", "Situação"] == "melhor"
    assert c.loc["CZ", "Situação"] == "semelhante"
    assert c.loc["CZ", "Diferença para o melhor (p.p.)"] == pytest.approx(0.51)


def test_sensibilidade_limiares(medios):
    s = av.sensibilidade_limiares(medios).set_index("Critério")
    # CX deixa de atender acima de 1,2208; o melhor do CY (1,4365) muda acima de 1,43
    assert s.loc["sens_esp_min", "Conclusões iguais de"] == pytest.approx(1.23)
    assert s.loc["sens_esp_min", "Conclusões iguais até"] == pytest.approx(1.43)
    assert s.loc["sem Especificidade e Estabilidade", "Conclusões iguais"] == False  # noqa: E712


def test_subconjunto_indicado():
    linhas = [_linha("C8", "A", 83.80, 2.88, 59.56)]
    linhas += [_linha("C8_06c_07", "A", 87.15, 2.63, 53.65),      # 2 itens, semelhante
               _linha("C8_06b_06c", "A", 85.76, 2.68, 56.76),     # 2 itens, Recall menor
               _linha("C8_06a_07", "A", 79.05, 4.09, 55.83),      # abaixo de 83,80 − 2,88
               _linha("C8_04a_04b", "A", 88.46, 4.30, 43.21),     # inelegível (Esp. < 50%)
               _linha("C8_04a_04b_06a_06b_06c_07", "A", 83.80, 2.88, 59.56)]  # = C8, fica de fora
    resumo = av.resumo_cenarios(av.elegibilidade(pd.DataFrame(linhas)))
    tab, info = av.indicar_subconjunto(resumo)
    assert info["indicado"] == "C8_06c_07"
    assert info["limite_semelhante"] == pytest.approx(80.92)
    assert info["n_subconjuntos"] == 4 and info["n_semelhantes"] == 2
    assert "C8_04a_04b_06a_06b_06c_07" not in set(tab["Cenario"])


def test_avaliar_grava_arquivos(medios, tmp_path):
    av.avaliar(medios, save_dir=tmp_path)
    for nome in ("elegibilidade", "resumo_cenarios", "sensibilidade_limiares"):
        assert (tmp_path / f"{nome}.csv").exists()


# ──────────────────────────────────────────────────────────────────────────────
# Sobreposição
# ──────────────────────────────────────────────────────────────────────────────


def test_knn_separacao_perfeita_e_referencia():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(100, int), np.ones(100, int)]
    X = pd.DataFrame({"a": np.r_[rng.normal(-10, 1, 100), rng.normal(10, 1, 100)]})
    assert so.knn_outra_classe(X, y) == 0.0
    assert so.knn_outra_classe(X, y, modo="estrito") == 0.0
    r = so.sobreposicao_cenario(X, y)
    assert r["knn_ref_sem_estrutura"] == pytest.approx(50.0)


def test_knn_sem_estrutura_proximo_da_referencia():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.6519, 2000)
    X = pd.DataFrame(rng.normal(size=(2000, 3)), columns=list("abc"))
    r = so.sobreposicao_cenario(X, y)
    assert abs(r["knn_outra_classe"] - r["knn_ref_sem_estrutura"]) < 2.5


def test_perfis():
    X = pd.DataFrame({"a": [0, 0, 1, 1, 2], "b": [0, 0, 1, 1, 3]})
    y = [0, 1, 1, 1, 0]
    p = so.perfis(X, y)
    assert p["padroes"] == 3
    assert p["pct_unicos"] == pytest.approx(20.0)     # só o perfil (2, 3)
    assert p["pct_conflito"] == pytest.approx(40.0)   # perfil (0, 0) tem as duas classes
    assert p["erro_min"] == pytest.approx(20.0)       # 1 erro inevitável em 5


def test_modos_iguais_sem_perfis_repetidos_e_diferentes_com():
    rng = np.random.default_rng(2)
    y = rng.binomial(1, 0.65, 300)
    X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
    assert so.knn_outra_classe(X, y) == so.knn_outra_classe(X, y, modo="estrito")
    Xd = pd.DataFrame({"a": rng.integers(0, 3, 300), "b": rng.integers(0, 2, 300)})
    assert so.knn_outra_classe(Xd, y) != so.knn_outra_classe(Xd, y, modo="estrito")
    with pytest.raises(ValueError):
        so.knn_outra_classe(X, y, modo="outro")
