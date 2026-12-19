"""Orquestração da execução completa (multi-cenário)."""

from __future__ import annotations

import logging
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

from . import aprendizado, cenarios as cen, diagnosticos, graficos, modelos, relatorios
from .dados import ALVO, gerar_splits, preparar_base, preparar_cenario, resumo_balanceamento
from .monte_carlo import avaliar_modelos_monte_carlo

log = logging.getLogger(__name__)


def executar(cfg: dict) -> dict:
    """Executa todas as etapas configuradas. Devolve os resultados por cenário."""
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    etapas, mc = cfg["etapas"], cfg["monte_carlo"]
    mostrar = cfg.get("mostrar_graficos", False)
    n_jobs = mc.get("n_jobs", 1)
    cenarios = cen.selecionar(cfg["cenarios"])
    nomes_modelos = cfg.get("modelos") or modelos.MODELOS

    agora = datetime.now().strftime("%Y%m%d_%H%M%S")
    execucao = agora + cfg["saida"].get("sufixo", "")
    base = Path(cfg["saida"]["diretorio"]) / execucao
    base.mkdir(parents=True, exist_ok=True)
    log.info("Saída: %s", base)

    # ── População e partições (uma vez para todos os cenários) ──────────────────
    _, _, pop = preparar_base(cfg)
    df_base = pop.df_base
    kw_splits = dict(n_splits=mc["n_repeticoes"], test_size=mc["test_size"], seed=mc["seed_splits"])
    splits = gerar_splits(df_base[ALVO], **kw_splits)
    log.info("%d partições | treino = %d | teste = %d | semente = %d",
             len(splits), len(splits[0][0]), len(splits[0][1]), mc["seed_splits"])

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

    # ── Monte Carlo por cenário ──────────────────────────────────────────────────
    todos = {}
    if not etapas.get("monte_carlo"):
        return todos

    for nome_cenario, features in cenarios.items():
        log.info("=" * 60)
        log.info("CENÁRIO %s | %d features: %s", nome_cenario, len(features), features)
        X, y, splits_c = preparar_cenario(df_base, features, splits, ALVO,
                                          cfg["populacao"]["modo_dedup"], **kw_splits)
        log.info(resumo_balanceamento(y))

        if etapas.get("tsne"):
            graficos.tsne(nome_cenario, X, y, caminho_base=base / f"{nome_cenario}-tsne",
                          mostrar=mostrar)

        pipelines = modelos.construir_pipelines(features, nomes_modelos)
        resultados = avaliar_modelos_monte_carlo(X, y, pipelines, splits_c, n_jobs=n_jobs)

        save_dir = base / nome_cenario
        tabelas = relatorios.salvar_tabelas_cenario(nome_cenario, resultados, save_dir)
        log.info("Resultados médios (%%):\n%s",
                 tabelas["medios"].merge(tabelas["extra"], on="Modelo").to_string(index=False))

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

        if etapas.get("curvas_aprendizado"):
            ca = cfg["curva_aprendizado"]
            fracoes = np.linspace(0.1, 1.0, ca["n_fracoes"])
            curvas = aprendizado.curvas_aprendizado_modelos(
                X, y, pipelines, splits_c, fracoes, ca["n_particoes"], ca["seed"], n_jobs)
            curvas.to_csv(save_dir / "curvas_aprendizado.csv", index=False)
            for nome_modelo, d in curvas.groupby("Modelo", sort=False):
                graficos.curva_aprendizado(d, nome_modelo, float(y.mean()), ca["n_particoes"],
                                           save_dir / f"{nome_modelo}-curva-aprendizado.png",
                                           mostrar=mostrar)

        todos[nome_cenario] = {"resultados": resultados, "features": features, "X": X, "y": y,
                               "pipelines": pipelines, "splits": splits_c, "tabelas": tabelas,
                               "save_dir": save_dir}

        if cfg["notion"].get("ativo"):
            _publicar_notion(cfg, nome_cenario, todos[nome_cenario], agora, len(df_base),
                             nomes_modelos)

    if cfg.get("salvar_base_analitica"):
        # Contém dados de participantes: nunca versione este arquivo.
        df_base.to_csv(base / f"dataset-socio-vida-{agora}.csv", index=False)
    log.info("Concluído: %s", base)
    return todos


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
