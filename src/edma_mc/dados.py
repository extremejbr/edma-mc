"""Carga, recodificação e definição da população analítica.

Etapas (na ordem em que são aplicadas por :func:`preparar_base`):

1. leitura dos dois arquivos (sociodemográfico e banco original) e verificação de
   alinhamento linha a linha;
2. seleção das colunas usadas na pesquisa;
3. recodificação dos itens do SF-12 para o sentido "maior = pior";
4. limpeza: texto vazio -> ausente, conversão numérica e remoção de colunas constantes;
5. população única para todos os cenários (fluxo amostral TRIPOD+AI);
6. partições Monte Carlo estratificadas, geradas uma única vez.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Colunas
# ──────────────────────────────────────────────────────────────────────────────
ALVO = "miniA08AT"  # episódio depressivo maior atual (MINI, módulo A)

SOCIO_NUMERICAS = ["a05idade", "a14qtirm", "SuicidioFam_num"]

SOCIO_BINARIAS = [
    "cordapele_dicot", "a03sexo_dicot", "DoencasCroni_dicot", "DoencasPSIFam_dicot",
    "situacaoconjugal", "a20medicpsi", "a23antideprs", "a26natur", "a32caps",
    "b00doefam", "a24bzdp", "a21reghumr", "a22antipsic", "a25barb", "a27moutrs",
]

SF12_NUMERICAS = ["SF1201", "SF1202a", "SF1202b", "SF1205",
                  "SF1206a", "SF1206b", "SF1206c", "SF1207"]

SF12_BINARIAS = ["SF1203a", "SF1203b", "SF1204a", "SF1204b"]

SF12_ITENS = SF12_NUMERICAS + SF12_BINARIAS

# ──────────────────────────────────────────────────────────────────────────────
# Recodificação do SF-12 para o sentido "maior = pior", conforme a codificação do banco
# APESM/UCPel. Itens 6a–6c e 7 na escala SF12CAL, com 6 categorias
# (1 todo o tempo ... 6 nem um pouco do tempo); itens 3a/3b/4a/4b como sim/não.
# ──────────────────────────────────────────────────────────────────────────────


def _identidade(n: int) -> dict[str, int]:
    """Categorias 1..n mantidas."""
    return {str(i): i for i in range(1, n + 1)}


def _deslocar(n: int) -> dict[str, int]:
    """Categorias 1..n -> 0..n-1, sentido mantido: x' = x - 1."""
    return {str(i): i - 1 for i in range(1, n + 1)}


def _inverter_zero(n: int) -> dict[str, int]:
    """Categorias 1..n invertidas para n-1..0: x' = n - x."""
    return {str(i): n - i for i in range(1, n + 1)}


SIM_NAO = {"1": 1, "2": 0}             # 1 = Sim (limitação), 0 = Não
DIFICULTA = {"1": 2, "2": 1, "3": 0}   # 1 = dificulta muito ... 3 = não dificulta  ->  x' = 3 - x

RECODIFICACAO_SF12: dict[str, dict[str, int]] = {
    "SF1201": _identidade(5),      # estado geral de saúde: 1 excelente ... 5 ruim
    "SF1205": _identidade(5),      # interferência da dor: 1 nada ... 5 extremamente
    "SF1202a": DIFICULTA, "SF1202b": DIFICULTA,
    "SF1203a": SIM_NAO, "SF1203b": SIM_NAO,
    "SF1204a": SIM_NAO, "SF1204b": SIM_NAO,
    "SF1206a": _deslocar(6),       # calmo/tranquilo: 1 -> 0 ... 6 -> 5
    "SF1206b": _deslocar(6),       # muita energia:   1 -> 0 ... 6 -> 5
    "SF1206c": _inverter_zero(6),  # desanimado:      1 -> 5 ... 6 -> 0
    "SF1207": _inverter_zero(6),   # interf. social:  1 -> 5 ... 6 -> 0
}


def recodificar_sf12(df: pd.DataFrame) -> pd.DataFrame:
    """Recodifica os itens do SF-12 presentes em ``df``.

    Falha (``ValueError``) se algum valor não ausente estiver fora do mapa do item,
    para que erros de codificação nunca virem dados ausentes em silêncio.
    """
    df = df.copy()
    for col, mapa in RECODIFICACAO_SF12.items():
        if col not in df.columns:
            continue
        orig = (df[col].astype("string").str.strip()
                .str.replace(r"\.0+$", "", regex=True)      # 1.0 -> 1
                .replace("", pd.NA))
        novos = orig.map(mapa)
        perdidos = orig.notna() & novos.isna()
        if perdidos.any():
            raise ValueError(f"{col}: valores fora do mapa de recodificação -> "
                             f"{sorted(orig[perdidos].unique())}")
        df[col] = novos.astype("Int8")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Leitura
# ──────────────────────────────────────────────────────────────────────────────


def carregar_dados(cfg_dados: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lê os dois arquivos e devolve ``(df_pesquisa, df_completo)``.

    ``df_pesquisa`` contém as colunas sociodemográficas, os 12 itens do SF-12 e o
    desfecho; ``df_completo`` é o banco original inteiro (usado na deduplicação).
    """
    socio = cfg_dados["socio"]
    completo = cfg_dados["completo"]
    df_socio = pd.read_csv(socio["caminho"], sep=socio.get("sep", ","),
                           decimal=socio.get("decimal", ","))
    df_completo = pd.read_csv(completo["caminho"], sep=completo.get("sep", ";"),
                              decimal=completo.get("decimal", ","))

    col_val = cfg_dados.get("coluna_validacao", "a05idade")
    if len(df_socio) != len(df_completo) or not (
            df_socio[col_val].values == df_completo[col_val].values).all():
        raise ValueError(f"Os arquivos não estão alinhados linha a linha (coluna '{col_val}').")

    df = pd.concat([
        df_socio[SOCIO_BINARIAS],
        df_socio[SOCIO_NUMERICAS],
        df_completo[SF12_BINARIAS],
        df_completo[SF12_NUMERICAS],
        df_socio[ALVO],
    ], axis=1)
    log.info("Dados carregados: %d linhas, %d colunas selecionadas", *df.shape)
    return df, df_completo


def _para_numerico(s: pd.Series) -> pd.Series:
    try:
        return pd.to_numeric(s)
    except (ValueError, TypeError):
        return s


def limpar(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Texto vazio -> ausente, conversão numérica e remoção de colunas constantes."""
    df = df.replace(r"^\s*$", np.nan, regex=True)
    df = df.apply(_para_numerico)
    constantes = [c for c in df.columns if df[c].nunique() == 1]
    if constantes:
        log.info("Colunas removidas por terem um único valor: %s", constantes)
    return df.drop(columns=constantes), constantes


def relatorio_faltantes(df: pd.DataFrame) -> pd.DataFrame:
    n = df.isna().sum()
    return (pd.DataFrame({"n_missing": n, "perc_missing": n / len(df) * 100})
            .sort_values("perc_missing", ascending=False))


# ──────────────────────────────────────────────────────────────────────────────
# População e partições
# ──────────────────────────────────────────────────────────────────────────────
MODOS_DEDUP = ("registro_completo", "nenhum", "subespaco_legado")


@dataclass
class Populacao:
    df_base: pd.DataFrame       # população analítica, índice 0..n-1
    fluxo: pd.DataFrame         # etapas de exclusão (TRIPOD+AI)
    diagnostico: dict


def definir_populacao(df: pd.DataFrame, df_completo: pd.DataFrame, alvo: str = ALVO,
                      modo_dedup: str = "registro_completo",
                      excluir_sem_sf12: bool = True) -> Populacao:
    """Define uma única população para todos os cenários.

    modo_dedup:
        ``'registro_completo'`` remove registros idênticos em todas as colunas do banco
        original; ``'nenhum'`` não remove; ``'subespaco_legado'`` não remove aqui e
        deduplica por cenário em :func:`preparar_cenario` (comportamento antigo).
    excluir_sem_sf12:
        exclui participantes sem nenhum item do SF-12 respondido.
    """
    if modo_dedup not in MODOS_DEDUP:
        raise ValueError(f"modo_dedup deve ser um de {MODOS_DEDUP}")

    sf12 = [c for c in SF12_ITENS if c in df.columns]
    n_ausentes_sf12 = df[sf12].isna().sum(axis=1)
    sem_sf12 = n_ausentes_sf12 == len(sf12)
    dup_registro = df_completo.duplicated(keep="first").reindex(df.index, fill_value=False)
    alvo_ausente = df[alvo].isna()

    diagnostico = {
        "linhas": len(df),
        "duplicados_registro_completo": int(dup_registro.sum()),
        "sem_sf12": int(sem_sf12.sum()),
        "desfecho_sem_sf12": df.loc[sem_sf12, alvo].value_counts().to_dict(),
        "itens_sf12_ausentes": n_ausentes_sf12.value_counts().sort_index().to_dict(),
        "desfecho_ausente": int(alvo_ausente.sum()),
    }

    mascara = pd.Series(True, index=df.index)
    fluxo = [{"etapa": "Banco original", "excluidos": 0, "n": int(mascara.sum())}]

    def excluir(criterio, descricao):
        nonlocal mascara
        fluxo.append({"etapa": descricao, "excluidos": int((mascara & criterio).sum()),
                      "n": int((mascara & ~criterio).sum())})
        mascara = mascara & ~criterio

    excluir(alvo_ausente, f"Desfecho ({alvo}) ausente")
    if modo_dedup == "registro_completo":
        excluir(dup_registro, "Registro duplicado (todas as colunas do banco original)")
    if excluir_sem_sf12:
        excluir(sem_sf12, "Nenhum item do SF-12 respondido")

    df_base = df.loc[mascara].reset_index(drop=True)
    df_base[alvo] = df_base[alvo].astype(int)
    return Populacao(df_base, pd.DataFrame(fluxo), diagnostico)


def gerar_splits(y, n_splits: int = 300, test_size: float = 0.3,
                 seed: int = 20261029) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partições treino/teste estratificadas (índices posicionais)."""
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    return list(sss.split(np.zeros(len(y)), y))


def remover_duplicatas_subespaco(df: pd.DataFrame, features: list[str],
                                 alvo: str = ALVO) -> pd.DataFrame:
    """Modo legado: remove linhas idênticas em X **e** y no subespaço do cenário."""
    df_novo = df[features + [alvo]].drop_duplicates(keep="first")
    log.info("Deduplicação no subespaço: %d -> %d linhas", len(df), len(df_novo))
    return df_novo.reset_index(drop=True)


def preparar_cenario(df_base: pd.DataFrame, features: list[str], splits, alvo: str = ALVO,
                     modo_dedup: str = "registro_completo", **kw_splits):
    """Devolve ``X, y, splits`` do cenário.

    Nos modos ``'registro_completo'`` e ``'nenhum'`` todos os cenários usam a mesma
    população e as mesmas partições. No modo ``'subespaco_legado'`` a população é
    deduplicada no subespaço do cenário e as partições são regeradas com a mesma
    semente (pareadas entre modelos, mas não entre cenários).
    """
    if modo_dedup == "subespaco_legado":
        df_c = remover_duplicatas_subespaco(df_base, features, alvo)
        splits = gerar_splits(df_c[alvo], **kw_splits)
    else:
        df_c = df_base
    return (df_c[features].reset_index(drop=True),
            df_c[alvo].reset_index(drop=True), splits)


def resumo_balanceamento(y: pd.Series, limiar: float = 0.4) -> str:
    contagem = y.value_counts().sort_index()
    perc = y.value_counts(normalize=True).sort_index() * 100
    linhas = [f"Classe {c}: {n} amostras ({perc[c]:.2f}%)" for c, n in contagem.items()]
    linhas.append("Dataset desbalanceado" if perc.min() / 100 < limiar else "Dataset balanceado")
    return " | ".join(linhas)


def preparar_base(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, Populacao]:
    """Executa as etapas 1–5 a partir da configuração. Devolve ``(df, df_completo, pop)``."""
    df, df_completo = carregar_dados(cfg["dados"])
    df = recodificar_sf12(df)
    df, _ = limpar(df)
    p = cfg["populacao"]
    pop = definir_populacao(df, df_completo, ALVO, p["modo_dedup"], p["excluir_sem_sf12"])

    d = pop.diagnostico
    log.info("Diagnóstico: %s", d)
    log.info("Fluxo amostral:\n%s", pop.fluxo.to_string(index=False))
    y = pop.df_base[ALVO]
    log.info("População final: n = %d | negativos = %d | positivos = %d | prevalência = %.2f%%",
             len(y), (y == 0).sum(), (y == 1).sum(), y.mean() * 100)

    n_esperado = p.get("n_esperado")
    if n_esperado is not None and len(pop.df_base) != n_esperado:
        raise ValueError(f"População com n = {len(pop.df_base)}, esperado {n_esperado}. "
                         "Confira os arquivos de entrada ou ajuste populacao.n_esperado.")
    return df, df_completo, pop
