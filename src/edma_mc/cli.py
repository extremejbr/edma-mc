"""Linha de comando: ``edma-mc --config config.yaml`` (ou ``python -m edma_mc``)."""

from __future__ import annotations

import argparse
import logging

from . import cenarios, config, modelos


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        prog="edma-mc",
        description="Monte Carlo multicenário para predição de episódio depressivo maior (MINI A08).")
    ap.add_argument("-c", "--config", help="arquivo YAML (ver config.exemplo.yaml)")
    ap.add_argument("--cenarios", nargs="+", metavar="NOME",
                    help="cenários ou grupos (padrao, variantes_c8, todos)")
    ap.add_argument("--modelos", nargs="+", metavar="NOME", help="subconjunto de modelos")
    ap.add_argument("--n-repeticoes", type=int, help="partições Monte Carlo")
    ap.add_argument("--n-jobs", type=int, help="processos em paralelo (1 = sequencial)")
    ap.add_argument("--saida", help="diretório de saída")
    ap.add_argument("--listar", action="store_true", help="lista cenários e modelos e sai")
    ap.add_argument("--avaliar", nargs="+", metavar="PASTA",
                    help="só avalia execuções já gravadas (elegibilidade, comparações e "
                         "pergunta iv); aceita várias pastas, p. ex. C0–C8 e subconjuntos")
    ap.add_argument("-q", "--quieto", action="store_true", help="só avisos e erros")
    a = ap.parse_args(argv)

    if a.listar:
        print("Grupos:", ", ".join(cenarios.GRUPOS))
        for nome, feats in cenarios.TODOS.items():
            print(f"  {nome:<28} {len(feats):>2} features")
        print("Modelos:", "; ".join(modelos.MODELOS))
        return

    logging.basicConfig(level=logging.WARNING if a.quieto else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    if a.avaliar:
        from .executar import avaliar_execucao
        avaliar_execucao(*a.avaliar, criterios=config.carregar(a.config)["avaliacao"])
        return

    sobrescritas: dict = {}
    if a.cenarios:
        sobrescritas["cenarios"] = a.cenarios
    if a.modelos:
        sobrescritas["modelos"] = a.modelos
    if a.n_repeticoes is not None:
        sobrescritas.setdefault("monte_carlo", {})["n_repeticoes"] = a.n_repeticoes
    if a.n_jobs is not None:
        sobrescritas.setdefault("monte_carlo", {})["n_jobs"] = a.n_jobs
    if a.saida:
        sobrescritas["saida"] = {"diretorio": a.saida}

    import matplotlib
    matplotlib.use("Agg")
    from .executar import executar

    executar(config.carregar(a.config, **sobrescritas))


if __name__ == "__main__":
    main()
