"""Orquestração da execução completa (multi-cenário)."""

from __future__ import annotations

import logging
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import (aprendizado, avaliacao, cenarios as cen, diagnosticos, graficos, modelos,
               relatorios, sobreposicao)
from .dados import ALVO, gerar_splits, preparar_base, preparar_cenario, resumo_balanceamento
from .monte_carlo import avaliar_modelos_monte_carlo

log = logging.getLogger(__name__)


def _conferir_splits(arq: Path, splits, origem: str) -> None:
    """Interrompe se as partições diferirem das salvas em ``arq``."""
    ref = np.load(arq)
    iguais = (np.array_equal(ref["treino"], np.array([s[0] for s in splits])) and
              np.array_equal(ref["teste"], np.array([s[1] for s in splits])))
    if not iguais:
        raise ValueError(f"As partições diferem das de {origem} ({arq}). Não prossiga.")
    log.info("Partições idênticas às de %s.", origem)


def executar(cfg: dict) -> dict:
    """Executa todas as etapas configuradas. Devolve os resultados por cenário."""
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    etapas, mc, ca = cfg["etapas"], cfg["monte_carlo"], cfg["curva_aprendizado"]
    mostrar = cfg.get("mostrar_graficos", False)
    n_jobs = mc.get("n_jobs", 1)
    cenarios = cen.selecionar(cfg["cenarios"])
    nomes_modelos = cfg.get("modelos") or modelos.MODELOS

    agora = datetime.now().strftime("%Y%m%d_%H%M%S")
    retomar = cfg["saida"].get("retomar_de")
    execucao = retomar or agora + cfg["saida"].get("sufixo", "")
    base = Path(cfg["saida"]["diretorio"]) / execucao
    if retomar and not base.is_dir():
        raise FileNotFoundError(f"Execução a retomar não encontrada: {base}")
    base.mkdir(parents=True, exist_ok=True)
    log.info("Saída: %s%s", base, " (retomada)" if retomar else "")

    # ── População e partições (uma vez para todos os cenários) ──────────────────
    _, _, pop = preparar_base(cfg)
    df_base = pop.df_base
    kw_splits = dict(n_splits=mc["n_repeticoes"], test_size=mc["test_size"], seed=mc["seed_splits"])
    splits = gerar_splits(df_base[ALVO], **kw_splits)
    log.info("%d partições | treino = %d | teste = %d | semente = %d",
             len(splits), len(splits[0][0]), len(splits[0][1]), mc["seed_splits"])

    if retomar and (base / "splits_monte_carlo.npz").exists():
        _conferir_splits(base / "splits_monte_carlo.npz", splits, "a execução retomada")
    ref_mc = Path(ca["referencia_mc"]) if ca.get("referencia_mc") else None
    if ref_mc is not None:
        if (ref_mc / "splits_monte_carlo.npz").exists():
            _conferir_splits(ref_mc / "splits_monte_carlo.npz", splits, "a execução de referência")
        else:
            log.warning("%s/splits_monte_carlo.npz não encontrado: a equivalência será verificada "
                        "só pela reprodução das métricas no ponto f = 1.", ref_mc)

    relatorios.salvar_reprodutibilidade(
        base, execucao, cfg, pop.fluxo, splits, len(df_base), df_base[ALVO].mean(),
        list(nomes_modelos), cenarios)

    # ── Diagnósticos ─────────────────────────────────────────────────────────────
    if etapas.get("vif"):
        (base / "vif").mkdir(exist_ok=True)
        resumo = diagnosticos.vif_cenarios(df_base, cenarios, ALVO, cfg["vif"]["limiar"],
                                           cfg["vif"]["protegidas"], save_dir=base / "vif")
        log.info("Resumo VIF:\n%s", resumo.round(3).to_string(index=False))
    if etapas.get("qui2"):
        for nome, feats in cenarios.items():
            tab = diagnosticos.qui2(df_base, feats, ALVO)
            tab.to_csv(base / f"qui2_{nome}.csv", index=False)
            graficos.qui2(tab, nome, caminho_base=base / f"qui2_{nome}", mostrar=mostrar)
    if etapas.get("correlacao"):
        for nome, feats in cenarios.items():
            corr = diagnosticos.correlacao_spearman(df_base, feats, ALVO)
            corr.round(4).to_csv(base / f"spearman_{nome}.csv", sep=";", decimal=",")
            graficos.correlacao(corr, caminho_base=base / f"spearman_{nome}", mostrar=mostrar)

    if etapas.get("sobreposicao"):
        tab = sobreposicao.sobreposicao_cenarios(df_base, cenarios, ALVO,
                                                 cfg["sobreposicao"]["k"],
                                                 cfg["sobreposicao"].get("modo", "primeira_coluna"))
        tab.to_csv(base / "sobreposicao.csv", index=False)
        log.info("Sobreposição entre as classes (%%):\n%s", tab.round(2).to_string(index=False))

    # ── Por cenário: t-SNE, Monte Carlo e curvas de aprendizado ──────────────────
    todos = {}
    if not (etapas.get("tsne") or etapas.get("monte_carlo") or etapas.get("curvas_aprendizado")):
        return todos

    consolidacao = {"gap": [], "resumo": [], "verificacao": []}
    arq_todas = base / "curvas_aprendizado_todos_cenarios.csv"
    if etapas.get("curvas_aprendizado") and arq_todas.exists():
        arq_todas.unlink()   # reescrito a cada execução (inclusive na retomada)

    for nome_cenario, features in cenarios.items():
        log.info("=" * 60)
        log.info("CENÁRIO %s | %d features: %s", nome_cenario, len(features), features)
        X, y, splits_c = preparar_cenario(df_base, features, splits, ALVO,
                                          cfg["populacao"]["modo_dedup"], **kw_splits)
        log.info(resumo_balanceamento(y))
        save_dir = base / nome_cenario
        save_dir.mkdir(parents=True, exist_ok=True)
        dados_c = {"features": features, "X": X, "y": y, "splits": splits_c, "save_dir": save_dir}
        todos[nome_cenario] = dados_c

        if etapas.get("tsne"):
            graficos.tsne(nome_cenario, X, y, caminho_base=base / f"{nome_cenario}-tsne",
                          mostrar=mostrar)

        pipelines = modelos.construir_pipelines(features, nomes_modelos)
        dados_c["pipelines"] = pipelines

        if etapas.get("monte_carlo"):
            resultados = avaliar_modelos_monte_carlo(X, y, pipelines, splits_c, n_jobs=n_jobs)
            tabelas = relatorios.salvar_tabelas_cenario(nome_cenario, resultados, save_dir)
            dados_c.update(resultados=resultados, tabelas=tabelas)
            log.info("Resultados médios (%%):\n%s",
                     tabelas["medios"].merge(tabelas["extra"], on="Modelo").to_string(index=False))
            _figuras_mc(nome_cenario, resultados, save_dir, etapas, mostrar)

        if etapas.get("curvas_aprendizado"):
            _curvas_cenario(nome_cenario, dados_c, cfg, n_jobs, ref_mc, arq_todas,
                            consolidacao, mostrar)

        if etapas.get("monte_carlo") and cfg["notion"].get("ativo"):
            _publicar_notion(cfg, nome_cenario, dados_c, agora, len(df_base), nomes_modelos)

    if etapas.get("curvas_aprendizado"):
        _consolidar_curvas(base, consolidacao, ca["n_particoes"] or len(splits), len(splits[0][0]))

    if etapas.get("monte_carlo") and etapas.get("avaliacao"):
        avaliar_execucao(base, criterios=cfg["avaliacao"])

    if cfg.get("salvar_base_analitica"):
        # Contém dados de participantes: nunca versione este arquivo.
        df_base.to_csv(base / f"dataset-socio-vida-{agora}.csv", index=False)
    log.info("Concluído: %s", base)
    return todos


def avaliar_execucao(*diretorios, criterios: dict | None = None, destino=None) -> dict:
    """Elegibilidade, comparações e pergunta (iv) sobre uma ou mais execuções já gravadas.

    Grava em ``<destino>/avaliacao/`` (por padrão, a primeira execução informada).
    """
    primeiro = Path(diretorios[0])
    destino = Path(destino or (primeiro.parent if primeiro.is_file() else primeiro)) / "avaliacao"
    df = avaliacao.ler_medios(*diretorios)
    saida = avaliacao.avaliar(df, criterios, save_dir=destino)
    log.info("Avaliação gravada em %s", destino)
    log.info("Resumo por cenário:\n%s", saida["resumo_cenarios"][
        ["Cenario", "Elegíveis", "Maior Sens+Esp"] +
        [c for c in ("Melhor modelo", "Melhor Recall", "DP Recall")
         if c in saida["resumo_cenarios"]]].round(4).to_string(index=False))
    return saida


def _figuras_mc(nome_cenario, resultados, save_dir, etapas, mostrar):
    for nome_modelo, r in resultados.items():
        if etapas.get("matrizes_confusao"):
            graficos.matriz_confusao_media(
                r.medias_finais["media_matriz_confusao"], f"{nome_cenario}_{nome_modelo}",
                save_dir / f"{nome_modelo}-matriz-media.png", mostrar)
            b = r.melhor_repeticao
            graficos.matriz_confusao(
                b["y_true"], b["y_pred"], f"{nome_cenario}_{nome_modelo}_melhor",
                save_dir / f"{nome_modelo}-matriz-confusao.png", mostrar)
        if etapas.get("curvas_acumuladas"):
            graficos.curva_acumulada(r.df_metricas, nome_modelo,
                                     save_dir / f"{nome_modelo}-curva-acumulada.png",
                                     mostrar=mostrar)


def _curvas_cenario(nome_cenario, dados_c, cfg, n_jobs, ref_mc, arq_todas, consolidacao, mostrar):
    ca = cfg["curva_aprendizado"]
    save_dir, X, y = dados_c["save_dir"], dados_c["X"], dados_c["y"]
    splits_curva = dados_c["splits"][: ca["n_particoes"] or None]
    fracoes = np.linspace(0.1, 1.0, ca["n_fracoes"])

    curvas = aprendizado.curvas_aprendizado_modelos(
        X, y, dados_c["pipelines"], splits_curva, fracoes, ca["seed"], n_jobs,
        ca.get("modelos_sequenciais"), dir_parciais=save_dir / "parciais")
    curvas.to_csv(save_dir / "curvas_aprendizado.csv", index=False)
    for nome_modelo, d in curvas.groupby("Modelo", sort=False):
        graficos.curva_aprendizado(d, nome_modelo, float(y.mean()), len(splits_curva),
                                   save_dir / f"{nome_modelo}-curva-aprendizado",
                                   nome_cenario=nome_cenario, mostrar=mostrar)

    # Verificação do ponto f = 1 contra o Monte Carlo (desta execução e/ou da referência)
    fontes = []
    if "resultados" in dados_c:
        fontes.append(("esta execução", relatorios.metricas_longas(nome_cenario, dados_c["resultados"])))
    if ref_mc is not None:
        arq_ref = ref_mc / nome_cenario / f"metricas_por_repeticao_{nome_cenario}.csv"
        if arq_ref.exists():
            fontes.append((str(ref_mc), pd.read_csv(arq_ref)))
        else:
            log.warning("%s: referência não encontrada (%s)", nome_cenario, arq_ref)
    for origem, metricas_mc in fontes:
        v = aprendizado.verificar_contra_mc(curvas, metricas_mc, nome_cenario)
        v.insert(1, "Referencia", origem)
        consolidacao["verificacao"].append(v)
        if not v["reproduz_mc"].all():
            log.warning("%s: o ponto f = 1 NÃO reproduz o Monte Carlo de %s para %s",
                        nome_cenario, origem, list(v.loc[~v.reproduz_mc, "Modelo"]))

    todas = curvas.assign(Cenario=nome_cenario)
    todas.to_csv(arq_todas, mode="a", header=not arq_todas.exists(), index=False)
    consolidacao["gap"].append(aprendizado.tabela_gap(todas))
    consolidacao["resumo"].append(aprendizado.resumo_por_ponto(todas))


def _consolidar_curvas(base: Path, consolidacao: dict, n_particoes: int, n_treino: int) -> None:
    if consolidacao["gap"]:
        pd.concat(consolidacao["gap"], ignore_index=True).to_csv(
            base / f"curvas_gap_{n_particoes}.csv", index=False)
        pd.concat(consolidacao["resumo"], ignore_index=True).to_csv(
            base / "curvas_resumo_por_ponto.csv", index=False)
    if consolidacao["verificacao"]:
        verif = pd.concat(consolidacao["verificacao"], ignore_index=True)
        verif.to_csv(base / f"verificacao_ponto_{n_treino}_vs_mc.csv", index=False)
        log.info("Ponto f = 1 reproduz o Monte Carlo em todos os casos: %s",
                 bool(verif["reproduz_mc"].all()))


def _publicar_notion(cfg, nome_cenario, dados, agora, n_pop, nomes_modelos):
    from . import notion

    mc, pop = cfg["monte_carlo"], cfg["populacao"]
    try:
        notion.salvar_cenario(
            nome_cenario, dados["features"], dados["pipelines"], dados["tabelas"],
            dados["save_dir"],
            parametros={
                "execução": agora, "alvo": ALVO, "n_repeticoes": mc["n_repeticoes"],
                "test_size": mc["test_size"], "random_state": mc["seed_splits"],
                "população": f"n={n_pop}; modo_dedup={pop['modo_dedup']}; "
                             f"excluir_sem_sf12={pop['excluir_sem_sf12']}",
                "modelos": ", ".join(nomes_modelos), "pasta": str(dados["save_dir"]),
            },
            parent_id=cfg["notion"]["parent_id"],
        )
    except Exception as e:  # uma falha no Notion não interrompe os próximos cenários
        log.warning("Falha ao salvar %s no Notion: %s", nome_cenario, e)
