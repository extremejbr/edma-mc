"""Configuração da execução: valores padrão + arquivo YAML do usuário."""

from __future__ import annotations

import copy
from pathlib import Path

PADRAO: dict = {
    "dados": {
        "socio": {"caminho": "dados/dataset-socioDemografico-13-01-26-com-todos.csv",
                  "sep": ",", "decimal": ","},
        "completo": {"caminho": "dados/dataset-dados-originais.csv", "sep": ";", "decimal": ","},
        "coluna_validacao": "a05idade",
    },
    "saida": {"diretorio": "resultados", "sufixo": "_bal_FIT",
              "retomar_de": None},      # nome da pasta de uma execução interrompida
    "populacao": {"modo_dedup": "registro_completo", "excluir_sem_sf12": True, "n_esperado": None},
    "monte_carlo": {"n_repeticoes": 300, "test_size": 0.3, "seed_splits": 20261029, "n_jobs": -1},
    "cenarios": ["padrao"],
    "modelos": None,   # None = todos
    "etapas": {
        "vif": True, "qui2": False, "correlacao": False, "tsne": True,
        "monte_carlo": True, "matrizes_confusao": True, "curvas_acumuladas": True,
        "curvas_aprendizado": True,
        "sobreposicao": True, "avaliacao": True,
    },
    # Elegibilidade (Seção 5.9.4): Sens.+Esp. (proporção), Esp. (%) e DP do F1 (p.p.)
    "avaliacao": {"sens_esp_min": 1.30, "esp_min": 50.0, "dp_f1_max": 15.0},
    "sobreposicao": {"k": 10, "modo": "primeira_coluna"},   # ou "estrito"
    "curva_aprendizado": {
        "n_particoes": None,          # None = todas as partições do Monte Carlo (300)
        "n_fracoes": 8, "seed": 42,
        "modelos_sequenciais": ["XGBoost", "LightGBM", "CatBoost"],
        "referencia_mc": None,        # pasta de uma execução Monte Carlo anterior, para verificação
    },
    "vif": {"limiar": 10.0, "protegidas": []},
    "notion": {"ativo": False, "parent_id": None},
    "salvar_base_analitica": False,
    "mostrar_graficos": False,
}


def _mesclar(base: dict, novo: dict) -> dict:
    for k, v in novo.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _mesclar(base[k], v)
        else:
            base[k] = v
    return base


def carregar(caminho: str | Path | None = None, **sobrescritas) -> dict:
    """Lê o YAML (opcional) sobre os valores padrão e aplica ``sobrescritas`` (dicts aninhados)."""
    cfg = copy.deepcopy(PADRAO)
    if caminho:
        import yaml
        with open(caminho, encoding="utf-8") as f:
            _mesclar(cfg, yaml.safe_load(f) or {})
    return _mesclar(cfg, sobrescritas)
