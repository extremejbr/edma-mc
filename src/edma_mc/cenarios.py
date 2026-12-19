"""Cenários de features avaliados na dissertação.

* ``C_EAD`` — 30 features retidas pela triagem Qui-quadrado da análise exploratória;
* ``C0``–``C8`` — cenários padrão;
* ``C8_*`` — 57 variantes do componente mental (MCS-12): toda combinação de 2 a 6 dos
  6 itens mentais do SF-12, sempre com sexo e idade.
"""

from __future__ import annotations

from itertools import combinations

SEXO_IDADE = ["a03sexo_dicot", "a05idade"]

C_EAD = [
    "SF1206c", "SF1204a", "SF1207", "SF1206b", "SF1204b", "SF1206a",
    "SF1203a", "SF1203b", "a03sexo_dicot", "SF1201", "SF1205", "SF1202a",
    "SF1202b", "a20medicpsi", "DoencasCroni_dicot", "a32caps", "a22antipsic",
    "a27moutrs", "a23antideprs", "situacaoconjugal", "SuicidioFam_num",
    "a24bzdp", "a05idade", "cordapele_dicot", "DoencasPSIFam_dicot",
    "b00doefam", "a14qtirm", "a21reghumr", "a25barb", "a26natur",
]

# C0 — sociodemográficas e clínicas do conjunto da AED (18)
C0 = [
    "a05idade", "a14qtirm", "SuicidioFam_num", "cordapele_dicot", "a03sexo_dicot",
    "DoencasCroni_dicot", "DoencasPSIFam_dicot", "situacaoconjugal", "a20medicpsi",
    "a23antideprs", "a26natur", "a32caps", "b00doefam", "a24bzdp", "a21reghumr",
    "a22antipsic", "a25barb", "a27moutrs",
]

# C1 — núcleo sociodemográfico e clínico (critério técnico da Psicologia) (5)
C1 = ["a03sexo_dicot", "a20medicpsi", "DoencasCroni_dicot", "situacaoconjugal", "a05idade"]

# C2 — 12 itens do SF-12
C2 = ["SF1201", "SF1202a", "SF1202b", "SF1203a", "SF1203b", "SF1204a",
      "SF1204b", "SF1205", "SF1206a", "SF1206b", "SF1206c", "SF1207"]

# C3 — conjunto consolidado: C2 + C1 (17)
C3 = C2 + C1

# C4 — C3 sem SF1203a (16)
C4 = [v for v in C3 if v != "SF1203a"]

# C5 — C3 sem SF1203b (16)
C5 = [v for v in C3 if v != "SF1203b"]

# C6 — SF-12 compacto: C2 sem SF1203b + sexo e idade (13)
C6 = [v for v in C2 if v != "SF1203b"] + SEXO_IDADE

# C7 — componente físico do SF-12 (PCS-12) + sexo e idade (8)
C7 = ["SF1201", "SF1202a", "SF1202b", "SF1203a", "SF1203b", "SF1205"] + SEXO_IDADE

# C8 — componente mental do SF-12 (MCS-12) + sexo e idade (8)
ITENS_MCS = ["SF1204a", "SF1204b", "SF1206a", "SF1206b", "SF1206c", "SF1207"]
C8 = ITENS_MCS + SEXO_IDADE

PADRAO: dict[str, list[str]] = {
    "C_EAD": C_EAD, "C0": C0, "C1": C1, "C2": C2, "C3": C3,
    "C4": C4, "C5": C5, "C6": C6, "C7": C7, "C8": C8,
}


def _variantes_c8() -> dict[str, list[str]]:
    """C8_<itens>: combinações de 2 a 6 itens do MCS-12 + sexo e idade (57)."""
    variantes = {}
    for k in range(2, len(ITENS_MCS) + 1):
        for combo in combinations(ITENS_MCS, k):
            nome = "C8_" + "_".join(item.removeprefix("SF12") for item in combo)
            variantes[nome] = list(combo) + SEXO_IDADE
    return variantes


VARIANTES_C8 = _variantes_c8()

TODOS: dict[str, list[str]] = {**PADRAO, **VARIANTES_C8}

GRUPOS = {"padrao": PADRAO, "variantes_c8": VARIANTES_C8, "todos": TODOS}


def selecionar(nomes: list[str] | str) -> dict[str, list[str]]:
    """Resolve nomes de cenários e/ou de grupos (``padrao``, ``variantes_c8``, ``todos``)."""
    if isinstance(nomes, str):
        nomes = [nomes]
    selecionados: dict[str, list[str]] = {}
    for nome in nomes:
        if nome in GRUPOS:
            selecionados.update(GRUPOS[nome])
        elif nome in TODOS:
            selecionados[nome] = TODOS[nome]
        else:
            raise KeyError(f"Cenário desconhecido: {nome!r}. "
                           f"Use um grupo {sorted(GRUPOS)} ou um de: {', '.join(TODOS)}")
    return selecionados
