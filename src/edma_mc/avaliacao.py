"""Elegibilidade e comparação dos modelos e dos cenários (Seção 5.9.4 da dissertação).

Tudo é calculado sobre as médias e os desvios padrão das repetições Monte Carlo, a partir
das tabelas ``resultados_medios_<cenário>.csv`` (valores em %). As três etapas são
descritivas, sem testes de hipótese:

1. **Elegibilidade** — Sensibilidade (Recall) + Especificidade ≥ 1,30, Especificidade ≥ 50%
   e desvio padrão do F1-score ≤ 15 p.p. Modelos inelegíveis permanecem nas tabelas e no
   pior caso, mas não podem ser indicados como melhor modelo.
2. **Comparação no cenário** — melhor modelo = elegível de maior Recall médio, com o
   F1-score médio como verificação. Outro elegível cujo Recall fica a menos de um desvio
   padrão do melhor tem desempenho semelhante; entre os semelhantes, o de menor desvio
   padrão do Recall é a alternativa mais estável.
3. **Comparação entre cenários** — pelo melhor caso de cada cenário, com a mesma regra de
   um desvio padrão. Cenário sem modelo elegível não atende.

O módulo também verifica a faixa de limiares em que as conclusões não mudam e aplica a
regra de escolha do subconjunto compacto (pergunta iv).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CRITERIOS: dict[str, float] = {
    "sens_esp_min": 1.30,   # Sensibilidade + Especificidade (proporções)
    "esp_min": 50.0,        # Especificidade média mínima (%)
    "dp_f1_max": 15.0,      # desvio padrão máximo do F1-score (p.p.)
}

# Cenários comparados em cada pergunta de pesquisa (Tabela 5.x da dissertação).
PERGUNTAS: dict[str, list[str]] = {
    "i": ["C0", "C1", "C2"],
    "i_complemento": ["C5", "C6"],
    "ii": ["C3", "C4", "C5"],
    "iii": ["C7", "C8"],
}

REFERENCIA_SUBCONJUNTOS = "C8"
PREFIXO_SUBCONJUNTOS = "C8_"
N_ITENS_MCS = 6

_COLUNAS = {"recall": "Recall Média", "dp_recall": "Std Recall",
            "f1": "F1-score Média", "dp_f1": "Std F1-score",
            "esp": "Especificidade Média", "precisao": "Precisão Média"}
_EPS = 1e-9   # tolerância numérica nas comparações com os limiares


# ──────────────────────────────────────────────────────────────────────────────
# Leitura
# ──────────────────────────────────────────────────────────────────────────────


def ler_medios(*diretorios: str | Path) -> pd.DataFrame:
    """Lê ``<execução>/<cenário>/resultados_medios_<cenário>.csv`` de uma ou mais execuções.

    Aceita também um CSV consolidado com a coluna ``Cenario``. Devolve uma tabela longa
    com a coluna ``Cenario`` e uma linha por cenário × modelo.
    """
    partes = []
    for d in map(Path, diretorios):
        if d.is_file():
            partes.append(pd.read_csv(d))
            continue
        for arq in sorted(d.glob("*/resultados_medios_*.csv")):
            t = pd.read_csv(arq)
            if "Cenario" not in t.columns:
                t.insert(0, "Cenario", arq.stem.removeprefix("resultados_medios_"))
            partes.append(t)
    if not partes:
        raise FileNotFoundError(f"Nenhum resultados_medios_*.csv em {', '.join(map(str, diretorios))}")
    df = pd.concat(partes, ignore_index=True)
    faltam = [c for c in _COLUNAS.values() if c not in df.columns]
    if faltam:
        raise ValueError(f"Colunas ausentes nas tabelas de médias: {faltam}")
    duplicados = df.duplicated(["Cenario", "Modelo"])
    if duplicados.any():
        raise ValueError("Cenário × modelo repetido entre as execuções: "
                         f"{df.loc[duplicados, ['Cenario', 'Modelo']].values.tolist()[:5]}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Etapa 1 — elegibilidade
# ──────────────────────────────────────────────────────────────────────────────


def elegibilidade(df: pd.DataFrame, criterios: dict | None = None) -> pd.DataFrame:
    """Acrescenta ``Sens+Esp``, um indicador por critério, ``Elegível`` e os critérios
    não atendidos. Um critério com valor ``None`` não é aplicado."""
    c = {**CRITERIOS, **(criterios or {})}
    out = df.copy()
    out["Sens+Esp"] = (out[_COLUNAS["recall"]] + out[_COLUNAS["esp"]]) / 100
    regras = {
        "Discriminação": (out["Sens+Esp"] >= c["sens_esp_min"] - _EPS
                          if c["sens_esp_min"] is not None else True),
        "Especificidade": (out[_COLUNAS["esp"]] >= c["esp_min"] - _EPS
                           if c["esp_min"] is not None else True),
        "Estabilidade": (out[_COLUNAS["dp_f1"]] <= c["dp_f1_max"] + _EPS
                         if c["dp_f1_max"] is not None else True),
    }
    for nome, ok in regras.items():
        out[f"Critério {nome}"] = pd.Series(ok, index=out.index).astype(bool)
    criterios_cols = [f"Critério {n}" for n in regras]
    out["Elegível"] = out[criterios_cols].all(axis=1)
    out["Critérios não atendidos"] = out[criterios_cols].apply(
        lambda r: ", ".join(n.removeprefix("Critério ") for n, ok in r.items() if not ok), axis=1)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Etapa 2 — comparação dos modelos de um cenário
# ──────────────────────────────────────────────────────────────────────────────


def _resumo_um(cen: str, g: pd.DataFrame) -> dict:
    r, dr, f1 = _COLUNAS["recall"], _COLUNAS["dp_recall"], _COLUNAS["f1"]
    eleg = g[g["Elegível"]]
    pior_r, pior_f = g.loc[g[r].idxmin()], g.loc[g[f1].idxmin()]
    linha = {
        "Cenario": cen, "Modelos": len(g), "Elegíveis": len(eleg),
        "Atende": len(eleg) > 0,
        "Pior Recall": pior_r[r], "Modelo pior Recall": pior_r["Modelo"],
        "Pior F1": pior_f[f1], "Modelo pior F1": pior_f["Modelo"],
        "Maior Sens+Esp": g["Sens+Esp"].max(),
        "Modelo maior Sens+Esp": g.loc[g["Sens+Esp"].idxmax(), "Modelo"],
    }
    if eleg.empty:
        return linha
    # desempate: maior F1 e, depois, menor DP do Recall
    melhor = eleg.sort_values([r, f1, dr], ascending=[False, False, True]).iloc[0]
    melhor_f1 = eleg.sort_values([f1, r], ascending=[False, False]).iloc[0]
    semelhantes = eleg[(eleg["Modelo"] != melhor["Modelo"])
                       & (melhor[r] - eleg[r] < melhor[dr] - _EPS)]
    grupo = pd.concat([eleg[eleg["Modelo"] == melhor["Modelo"]], semelhantes])
    estavel = grupo.sort_values([dr, r], ascending=[True, False]).iloc[0]
    linha.update({
        "Melhor modelo": melhor["Modelo"], "Melhor Recall": melhor[r], "DP Recall": melhor[dr],
        "F1 do melhor": melhor[f1], "Esp. do melhor": melhor[_COLUNAS["esp"]],
        "Sens+Esp do melhor": melhor["Sens+Esp"],
        "Precisão do melhor": melhor[_COLUNAS["precisao"]],
        "Modelo maior F1 (elegível)": melhor_f1["Modelo"], "Maior F1 (elegível)": melhor_f1[f1],
        "Consistente": melhor["Modelo"] == melhor_f1["Modelo"],
        "Semelhantes (Recall a < 1 DP)": ", ".join(semelhantes["Modelo"]),
        "Alternativa mais estável": (estavel["Modelo"]
                                     if estavel["Modelo"] != melhor["Modelo"] else ""),
    })
    return linha


def resumo_cenarios(df_eleg: pd.DataFrame) -> pd.DataFrame:
    """Elegíveis, pior caso (todos os modelos) e melhor caso (elegíveis) de cada cenário."""
    linhas = [_resumo_um(cen, g) for cen, g in df_eleg.groupby("Cenario", sort=False)]
    return pd.DataFrame(linhas)


# ──────────────────────────────────────────────────────────────────────────────
# Etapa 3 — comparação entre cenários
# ──────────────────────────────────────────────────────────────────────────────


def comparar_cenarios(resumo: pd.DataFrame, cenarios: list[str]) -> pd.DataFrame:
    """Compara os cenários pelo melhor caso (maior Recall médio entre os elegíveis).

    O cenário de referência da comparação é o de maior Recall; os demais são
    ``semelhante`` se ficam a menos de um desvio padrão dele. O F1-score médio verifica a
    escolha (``Consistente``). Cenário sem elegível é ``não atende``.
    """
    sub = resumo.set_index("Cenario").reindex(cenarios)
    ausentes = sub.index[sub["Modelos"].isna()].tolist()
    if ausentes:
        raise KeyError(f"Cenários sem resultados: {ausentes}")
    atendem = sub[sub["Atende"].astype(bool)]
    linhas = []
    if atendem.empty:
        for cen, s in sub.iterrows():
            linhas.append({"Cenario": cen, "Situação": "não atende",
                           "Pior Recall": s["Pior Recall"], "Pior F1": s["Pior F1"]})
        return pd.DataFrame(linhas)
    ref = atendem.sort_values(["Melhor Recall", "Elegíveis"], ascending=[False, False]).index[0]
    ref_f1 = atendem["Maior F1 (elegível)"].idxmax()
    r_ref, dp_ref = atendem.loc[ref, "Melhor Recall"], atendem.loc[ref, "DP Recall"]
    for cen, s in sub.iterrows():
        if not s["Atende"]:
            situacao = "não atende"
        elif cen == ref:
            situacao = "melhor"
        elif r_ref - s["Melhor Recall"] < dp_ref - _EPS:
            situacao = "semelhante"
        else:
            situacao = "inferior"
        linhas.append({
            "Cenario": cen, "Situação": situacao, "Elegíveis": int(s["Elegíveis"]),
            "Melhor modelo": s.get("Melhor modelo"), "Melhor Recall": s.get("Melhor Recall"),
            "DP Recall": s.get("DP Recall"), "Diferença para o melhor (p.p.)":
                (r_ref - s["Melhor Recall"]) if s["Atende"] else np.nan,
            "Maior F1 (elegível)": s.get("Maior F1 (elegível)"),
            "Pior Recall": s["Pior Recall"], "Pior F1": s["Pior F1"],
        })
    out = pd.DataFrame(linhas)
    out["Consistente"] = ref == ref_f1
    out["Cenário de maior F1"] = ref_f1
    return out


def comparar_perguntas(resumo: pd.DataFrame, perguntas: dict | None = None) -> pd.DataFrame:
    """Aplica :func:`comparar_cenarios` a cada pergunta cujos cenários estão disponíveis."""
    partes = []
    for p, cens in (perguntas or PERGUNTAS).items():
        if set(cens) <= set(resumo["Cenario"]):
            t = comparar_cenarios(resumo, cens)
            t.insert(0, "Pergunta", p)
            partes.append(t)
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()


# ──────────────────────────────────────────────────────────────────────────────
# Sensibilidade das conclusões aos limiares
# ──────────────────────────────────────────────────────────────────────────────


def _conclusoes(df: pd.DataFrame, criterios: dict) -> tuple[tuple, tuple]:
    e = elegibilidade(df, criterios)
    r = resumo_cenarios(e)
    melhores = r["Melhor modelo"] if "Melhor modelo" in r else pd.Series(None, index=r.index)
    conclusoes = tuple(sorted(zip(r["Cenario"], melhores.where(r["Atende"], None))))
    elegiveis = tuple(sorted(map(tuple, e.loc[e["Elegível"], ["Cenario", "Modelo"]].values)))
    return conclusoes, elegiveis


GRADES = {
    "sens_esp_min": np.round(np.arange(1.00, 2.0001, 0.01), 2),
    "esp_min": np.round(np.arange(0.0, 100.0001, 0.5), 1),
    "dp_f1_max": np.round(np.arange(0.0, 50.0001, 0.1), 1),
}


def _faixa(valores, iguais, base) -> tuple[float, float]:
    """Intervalo contíguo de ``valores`` em torno de ``base`` em que ``iguais`` é True.
    ``-inf``/``inf`` indicam que a faixa vai até o extremo da grade; ``nan``, que o valor
    adotado não está na grade."""
    valores = np.asarray(valores)
    i0 = int(np.argmin(np.abs(valores - base)))
    if not iguais[i0]:
        return (np.nan, np.nan)
    lo = i0
    while lo > 0 and iguais[lo - 1]:
        lo -= 1
    hi = i0
    while hi < len(valores) - 1 and iguais[hi + 1]:
        hi += 1
    return (-np.inf if lo == 0 else float(valores[lo]),
            np.inf if hi == len(valores) - 1 else float(valores[hi]))


def sensibilidade_limiares(df: pd.DataFrame, criterios: dict | None = None,
                           grades: dict | None = None) -> pd.DataFrame:
    """Faixa de cada limiar (os outros dois fixos) em que não mudam (a) as conclusões —
    cenários que atendem e melhor modelo de cada cenário — e (b) o conjunto de elegíveis.

    ``-inf``/``inf`` indicam faixa aberta até o extremo da grade. Inclui as linhas
    ``sem Especificidade e Estabilidade`` e ``sem os três critérios``, que dizem se as
    conclusões se mantêm sem esses critérios.
    """
    c = {**CRITERIOS, **(criterios or {})}
    grades = {**GRADES, **(grades or {})}
    base_concl, base_eleg = _conclusoes(df, c)
    linhas = []
    for chave, grade in grades.items():
        sinais = [_conclusoes(df, {**c, chave: float(v)}) for v in grade]
        fc = _faixa(grade, [s[0] == base_concl for s in sinais], c[chave])
        fe = _faixa(grade, [s[1] == base_eleg for s in sinais], c[chave])
        linhas.append({"Critério": chave, "Valor adotado": c[chave],
                       "Conclusões iguais de": fc[0], "Conclusões iguais até": fc[1],
                       "Elegíveis iguais de": fe[0], "Elegíveis iguais até": fe[1]})
    for rotulo, alt in (("sem Especificidade e Estabilidade", {"esp_min": None, "dp_f1_max": None}),
                        ("sem os três critérios", {"sens_esp_min": None, "esp_min": None,
                                                   "dp_f1_max": None})):
        s = _conclusoes(df, {**c, **alt})
        linhas.append({"Critério": rotulo, "Conclusões iguais": s[0] == base_concl,
                       "Elegíveis iguais": s[1] == base_eleg})
    return pd.DataFrame(linhas)


# ──────────────────────────────────────────────────────────────────────────────
# Pergunta (iv) — subconjunto compacto
# ──────────────────────────────────────────────────────────────────────────────


def n_itens(cenario: str, prefixo: str = PREFIXO_SUBCONJUNTOS) -> int:
    """Número de itens do SF-12 de um subconjunto ``C8_<item>_<item>...``."""
    return len(cenario.removeprefix(prefixo).split("_"))


def indicar_subconjunto(resumo: pd.DataFrame, referencia: str = REFERENCIA_SUBCONJUNTOS,
                        prefixo: str = PREFIXO_SUBCONJUNTOS,
                        n_itens_completo: int = N_ITENS_MCS) -> tuple[pd.DataFrame, dict]:
    """Regra de escolha fixada antes da análise (Seção 5.4 da dissertação).

    Semelhante ao C8: melhor caso de Recall a menos de um desvio padrão do melhor caso do
    C8. Indicado: o de menor número de itens entre os semelhantes com modelo elegível;
    empates pelo maior Recall médio, mais modelos elegíveis e menor DP do Recall. A
    combinação com todos os itens (idêntica ao C8) é só verificação e fica de fora.

    Devolve a tabela dos subconjuntos (com ``Itens`` e ``Semelhante ao C8``) e um dicionário
    com a referência, o indicado e o melhor subconjunto de cada tamanho.
    """
    res = resumo.set_index("Cenario")
    if referencia not in res.index or not res.loc[referencia, "Atende"]:
        raise ValueError(f"A referência {referencia} não tem modelo elegível ou não foi avaliada.")
    r_ref, dp_ref = res.loc[referencia, "Melhor Recall"], res.loc[referencia, "DP Recall"]
    sub = resumo[resumo["Cenario"].str.startswith(prefixo)].copy()
    sub["Itens"] = sub["Cenario"].map(lambda c: n_itens(c, prefixo))
    sub = sub[sub["Itens"] < n_itens_completo]
    sub["Semelhante ao C8"] = sub["Atende"] & (r_ref - sub["Melhor Recall"] < dp_ref - _EPS)
    ordem = dict(by=["Itens", "Melhor Recall", "Elegíveis", "DP Recall"],
                 ascending=[True, False, False, True])
    candidatos = sub[sub["Semelhante ao C8"]].sort_values(**ordem)
    melhores_tamanho = (sub[sub["Atende"]].sort_values(**ordem)
                        .groupby("Itens", sort=True).head(1).set_index("Itens"))
    info = {
        "referencia": referencia, "recall_referencia": r_ref, "dp_referencia": dp_ref,
        "limite_semelhante": r_ref - dp_ref,
        "n_subconjuntos": len(sub), "n_com_elegivel": int(sub["Atende"].sum()),
        "n_semelhantes": int(sub["Semelhante ao C8"].sum()),
        "indicado": candidatos.iloc[0]["Cenario"] if len(candidatos) else None,
        "modelo_indicado": candidatos.iloc[0]["Melhor modelo"] if len(candidatos) else None,
        "melhor_por_tamanho": melhores_tamanho["Cenario"].to_dict(),
    }
    return sub.sort_values(**ordem).reset_index(drop=True), info


def sensibilidade_subconjunto(df: pd.DataFrame, criterios: dict | None = None,
                              grades: dict | None = None) -> pd.DataFrame:
    """Faixa de cada limiar (os outros dois fixos) em que o subconjunto indicado não muda,
    e se ele se mantém sem cada critério."""
    c = {**CRITERIOS, **(criterios or {})}
    grades = {**GRADES, **(grades or {})}

    def indicado(crit):
        try:
            return indicar_subconjunto(resumo_cenarios(elegibilidade(df, crit)))[1]["indicado"]
        except ValueError:        # a referência deixou de ter modelo elegível
            return None

    base = indicado(c)
    linhas = []
    for chave, grade in grades.items():
        f = _faixa(grade, [indicado({**c, chave: float(v)}) == base for v in grade], c[chave])
        linhas.append({"Critério": chave, "Valor adotado": c[chave], "Indicado": base,
                       "Mesmo indicado de": f[0], "Mesmo indicado até": f[1],
                       "Mesmo indicado sem o critério": indicado({**c, chave: None}) == base})
    return pd.DataFrame(linhas)


# ──────────────────────────────────────────────────────────────────────────────
# Execução completa
# ──────────────────────────────────────────────────────────────────────────────


def avaliar(df: pd.DataFrame, criterios: dict | None = None, perguntas: dict | None = None,
            save_dir: str | Path | None = None) -> dict:
    """Etapas 1–3, sensibilidade aos limiares e pergunta (iv). Grava CSVs em ``save_dir``."""
    eleg = elegibilidade(df, criterios)
    resumo = resumo_cenarios(eleg)
    e_sub = df["Cenario"].str.startswith(PREFIXO_SUBCONJUNTOS)
    saida = {"elegibilidade": eleg, "resumo_cenarios": resumo,
             "comparacoes": comparar_perguntas(resumo, perguntas)}
    if (~e_sub).any():   # faixa de limiares só nos cenários (C0–C8), como na dissertação
        saida["sensibilidade_limiares"] = sensibilidade_limiares(df[~e_sub], criterios)
    if (resumo["Cenario"] == REFERENCIA_SUBCONJUNTOS).any() and e_sub.any():
        subs, info = indicar_subconjunto(resumo)
        saida.update(subconjuntos=subs, subconjunto_indicado=info,
                     sensibilidade_subconjunto=sensibilidade_subconjunto(df, criterios))
        log.info("Subconjunto indicado: %s (%s); %d de %d semelhantes ao %s",
                 info["indicado"], info["modelo_indicado"], info["n_semelhantes"],
                 info["n_subconjuntos"], info["referencia"])
    if save_dir is not None:
        d = Path(save_dir)
        d.mkdir(parents=True, exist_ok=True)
        for nome, t in saida.items():
            if isinstance(t, pd.DataFrame) and not t.empty:
                t.to_csv(d / f"{nome}.csv", index=False)
        if "subconjunto_indicado" in saida:
            pd.Series(saida["subconjunto_indicado"]).to_json(
                d / "subconjunto_indicado.json", force_ascii=False, indent=2)
    return saida
