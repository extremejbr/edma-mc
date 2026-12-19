# Predição de episódio depressivo maior com Monte Carlo multicenário

Código da dissertação de mestrado *<título da dissertação>*, de Jones Radtke
(<programa>, UCPel, <ano>).

O código treina e compara 11 classificadores de aprendizado de máquina que predizem
**episódio depressivo maior atual** (MINI, módulo A, `miniA08AT`). Os preditores são variáveis
sociodemográficas, variáveis clínicas e os 12 itens do **SF-12**. A avaliação usa **validação
Monte Carlo** com 300 partições treino/teste estratificadas, fixas e **pareadas** entre todos os
modelos e cenários de features.

> **Dados:** os dados dos participantes **não** fazem parte deste repositório e não devem ser
> versionados. O `.gitignore` bloqueia `dados/`, `resultados/` e todo arquivo `*.csv`.

## Estrutura

```
src/edma_mc/
  dados.py         leitura, recodificação do SF-12, população única, partições Monte Carlo
  cenarios.py      cenários C_EAD, C0–C8 e as 57 variantes do C8 (MCS-12)
  modelos.py       pré-processamento, 11 classificadores e hiperparâmetros
  monte_carlo.py   avaliação nas partições pareadas (paralelizável)
  aprendizado.py   curvas de aprendizado sobre as partições Monte Carlo
  diagnosticos.py  Qui-quadrado, correlação de Spearman, VIF
  graficos.py      t-SNE, matrizes de confusão, curvas
  relatorios.py    tabelas por cenário e arquivos de reprodutibilidade
  notion.py        publicação opcional no Notion
  executar.py      orquestração de todas as etapas
  cli.py           linha de comando
notebooks/executar_colab.ipynb   execução no Google Colab
config.exemplo.yaml              todas as opções comentadas
docs/metodologia.md              decisões metodológicas
tests/                           testes com dados sintéticos
```

## Instalação

Requer Python 3.10 ou mais recente.

```bash
git clone https://github.com/<usuario>/<repositorio>.git
cd <repositorio>
python -m venv .venv && source .venv/bin/activate
pip install -e .            # ou: pip install -e ".[notion,dev]"
```

Para reproduzir os números da dissertação com as mesmas versões de bibliotecas:

```bash
pip install -r requirements.txt && pip install -e . --no-deps
```

## Uso

1. Coloque os dois arquivos de entrada em `dados/`, ou aponte para eles no `config.yaml`:
   - arquivo sociodemográfico (com o desfecho `miniA08AT`);
   - banco original completo (com os itens do SF-12).

   Os dois devem ter as mesmas linhas, na mesma ordem.
2. Copie a configuração e ajuste os caminhos:

   ```bash
   cp config.exemplo.yaml config.yaml
   ```
3. Execute:

   ```bash
   edma-mc --config config.yaml                          # cenários padrão (C_EAD, C0–C8)
   edma-mc --config config.yaml --cenarios variantes_c8  # 57 variantes do C8
   edma-mc --config config.yaml --cenarios C3 C7 --modelos "XGBoost" "MLP" --n-repeticoes 50
   edma-mc --listar                                      # cenários e modelos disponíveis
   ```

No Google Colab, use `notebooks/executar_colab.ipynb`.

Também é possível usar o código como biblioteca:

```python
from edma_mc import config, dados, cenarios, modelos
from edma_mc.monte_carlo import avaliar_modelos_monte_carlo

cfg = config.carregar("config.yaml")
_, _, pop = dados.preparar_base(cfg)
splits = dados.gerar_splits(pop.df_base["miniA08AT"])
X, y, splits = dados.preparar_cenario(pop.df_base, cenarios.C7, splits)
res = avaliar_modelos_monte_carlo(X, y, modelos.construir_pipelines(cenarios.C7), splits, n_jobs=-1)
```

## Saídas

Cada execução cria `resultados/<AAAAMMDD_HHMMSS>_bal_FIT/` com:

| Arquivo | Conteúdo |
|---|---|
| `configuracao_execucao.json` | parâmetros, cenários, modelos e versões das bibliotecas |
| `fluxo_amostral.csv` | etapas de exclusão (TRIPOD+AI) |
| `splits_monte_carlo.npz` | índices de treino/teste das 300 partições |
| `vif/` | VIF por cenário e resumo |
| `<cenário>-tsne.png/.pdf` | projeção t-SNE |
| `<cenário>/metricas_por_repeticao_<cenário>.csv` | métricas e VN/FP/FN/VP de cada repetição (para testes pareados) |
| `<cenário>/resultados_medios_<cenário>.csv` | média e dp (%) por modelo |
| `<cenário>/melhor_repeticao_<cenário>.csv` | repetição de maior F1 por modelo |
| `<cenário>/<modelo>-matriz-media.png`, `-matriz-confusao.png` | matrizes de confusão |
| `<cenário>/<modelo>-curva-acumulada.png`, `-curva-aprendizado.png`, `curvas_aprendizado.csv` | curvas |

Os nomes de arquivo e as colunas são os mesmos da versão original em notebook.

## Metodologia resumida

- População única para todos os cenários: 917 → 856 participantes; 61 excluídos por não terem
  nenhum item do SF-12 respondido.
- 300 partições `StratifiedShuffleSplit` 70/30, com semente `20261029`, compartilhadas por modelos
  e cenários.
- Imputação pela moda + z-score, ajustados no treino de cada partição. Pesos de amostra
  `balanced` no ajuste.
- Modelos: Random Forest, XGBoost, Decision Tree, Regressão Logística, SVM (RBF, linear e RBF
  sobre distâncias a 20 centróides K-Means), MLP, LightGBM, CatBoost e Gradient Boosting.

Detalhes em [docs/metodologia.md](docs/metodologia.md).

## Testes

```bash
pip install -e ".[dev]"
pytest
```

Os testes usam dados sintéticos. Eles verificam a recodificação, o fluxo amostral, os 11 modelos e
a equivalência com o laço original do notebook. Também verificam que a execução paralela dá o
mesmo resultado que a sequencial e rodam uma execução completa de ponta a ponta.

## Como citar

```
RADTKE, Jones. <Título da dissertação>. <ano>. Dissertação (Mestrado em <programa>) –
Universidade Católica de Pelotas, Pelotas, <ano>.
```

## Licença

<defina a licença: por exemplo, MIT para o código>
