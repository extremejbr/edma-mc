# edma-mc — Identificação de possíveis casos de EDMA com o SF-12 e validação Monte Carlo

Código da dissertação de mestrado **"Exploração de Técnicas de Aprendizado de Máquina para
Auxílio no Diagnóstico de Transtornos de Humor com Base em Análises Clínicas"**, de Jones Bunilha
Radtke, sob orientação do Prof. Dr. Sérgio José Melo de Almeida (Programa de Pós-Graduação em
Engenharia Eletrônica e Computação — PPGEEC, Universidade Católica de Pelotas, 2026).

> *English summary:* code for a master's dissertation on identifying possible cases of current
> major depressive episode from individual SF-12 items. Eleven classifiers are compared across
> feature scenarios using Monte Carlo validation with 300 stratified, paired splits and sample
> weighting.

O código treina e compara 11 classificadores de aprendizado de máquina para a identificação de
possíveis casos de **episódio depressivo maior atual (EDMA)**, definido pela entrevista
MINI-Plus (módulo A, variável `miniA08AT`). Os preditores são variáveis sociodemográficas,
variáveis clínicas e os 12 itens do **SF-12**, analisados individualmente, e não pelos
escores-sumário. A avaliação usa **validação Monte Carlo** com 300 partições treino/teste
estratificadas, fixas e **pareadas** entre todos os modelos e cenários de variáveis.

Os modelos são uma ferramenta de apoio à identificação de possíveis casos para priorizar a
avaliação clínica. Eles **não** realizam diagnóstico.

> **Dados:** os dados dos participantes pertencem ao banco da pesquisa APESM/UCPel e **não**
> fazem parte deste repositório. O `.gitignore` bloqueia `dados/`, `resultados/`, `config.yaml`
> e arquivos `*.csv`, `*.xlsx`, `*.sav` e `*.npz`. Sem os dados, o pacote pode ser verificado
> pelos testes, que usam dados sintéticos (ver [Testes](#testes)).

## Estrutura

```
src/edma_mc/
  dados.py         leitura, recodificação do SF-12, população única, partições Monte Carlo
  cenarios.py      cenários C_EAD, C0–C8 e as 57 variantes do C8 (componente mental)
  modelos.py       pré-processamento, 11 classificadores e hiperparâmetros
  monte_carlo.py   avaliação nas partições pareadas (paralelizável)
  aprendizado.py   curvas de aprendizado sobre as partições Monte Carlo
  diagnosticos.py  Qui-quadrado, correlação de Spearman, VIF
  sobreposicao.py  sobreposição entre as classes (kNN e perfis de respostas)
  avaliacao.py     elegibilidade, comparação de modelos e cenários, pergunta (iv)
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

Requer Python 3.10 ou mais recente. A execução da dissertação usou o Google Colab com
Python 3.13.

```bash
git clone https://github.com/extremejbr/edma-mc.git
cd edma-mc
python -m venv .venv && source .venv/bin/activate
pip install -e .            # ou: pip install -e ".[notion,dev]"
```

Para reproduzir os números da dissertação com as mesmas versões de bibliotecas:

```bash
pip install -r requirements.txt && pip install -e . --no-deps
```

O `scikit-learn` deve ser 1.7 ou mais recente, pois o `MLPClassifier` só aceita
`sample_weight` a partir dessa versão.

## Dados de entrada

São dois arquivos CSV, com as mesmas linhas na mesma ordem. O alinhamento é conferido pela
coluna `a05idade` antes de qualquer etapa.

| Arquivo | Conteúdo | Formato padrão |
|---|---|---|
| sociodemográfico | desfecho `miniA08AT` e as variáveis sociodemográficas e clínicas já dicotomizadas | `sep=","`, `decimal=","` |
| banco original completo | 12 itens do SF-12 na codificação original e todas as demais colunas (usadas na verificação de duplicatas) | `sep=";"`, `decimal=","` |

Colunas usadas:

- **Desfecho:** `miniA08AT` (1 = presente, 0 = ausente).
- **Sociodemográficas e clínicas (18):** `a05idade`, `a14qtirm`, `SuicidioFam_num`,
  `cordapele_dicot`, `a03sexo_dicot`, `DoencasCroni_dicot`, `DoencasPSIFam_dicot`,
  `situacaoconjugal`, `a20medicpsi`, `a23antideprs`, `a26natur`, `a32caps`, `b00doefam`,
  `a24bzdp`, `a21reghumr`, `a22antipsic`, `a25barb`, `a27moutrs`.
- **SF-12 (12):** `SF1201`, `SF1202a`, `SF1202b`, `SF1203a`, `SF1203b`, `SF1204a`, `SF1204b`,
  `SF1205`, `SF1206a`, `SF1206b`, `SF1206c`, `SF1207`.

### Recodificação do SF-12

Todos os itens são recodificados para o sentido **maior = pior**, no mesmo sentido do desfecho
(`RECODIFICACAO_SF12`, em `src/edma_mc/dados.py`). Um valor fora do mapa de um item interrompe a
execução, para que nenhum erro de codificação vire dado ausente sem aviso.

| Item | Conteúdo | Codificação original | Recodificado |
|---|---|---|---|
| SF1201 | Estado geral de saúde | 1 excelente … 5 ruim | mantido (1–5) |
| SF1202a | Atividades moderadas | 1 dificulta muito, 2 dificulta um pouco, 3 não dificulta | 3 − x (2, 1, 0) |
| SF1202b | Subir vários lances de escada | igual ao SF1202a | 3 − x (2, 1, 0) |
| SF1203a | Realizou menos (saúde física) | 1 sim, 2 não | 1, 0 |
| SF1203b | Limitado no tipo de atividade (saúde física) | 1 sim, 2 não | 1, 0 |
| SF1204a | Realizou menos (problemas emocionais) | 1 sim, 2 não | 1, 0 |
| SF1204b | Menos cuidado (problemas emocionais) | 1 sim, 2 não | 1, 0 |
| SF1205 | Interferência da dor | 1 nada … 5 extremamente | mantido (1–5) |
| SF1206a | Calmo/tranquilo | 1 todo o tempo … 6 nem um pouco do tempo | x − 1 (0–5) |
| SF1206b | Com muita energia | 1 todo o tempo … 6 nem um pouco do tempo | x − 1 (0–5) |
| SF1206c | Desanimado/abatido | 1 todo o tempo … 6 nem um pouco do tempo | 6 − x (5–0) |
| SF1207 | Interferência nas atividades sociais | 1 todo o tempo … 6 nem um pouco do tempo | 6 − x (5–0) |

## Uso

1. Coloque os dois arquivos de entrada em `dados/`, ou aponte para eles no `config.yaml`.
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

   Para aplicar só a elegibilidade e as comparações a execuções já gravadas (por exemplo, a
   dos cenários C0–C8 junto com a dos subconjuntos):

   ```bash
   edma-mc --avaliar resultados/<execução C0–C8> resultados/<execução C8_*>
   ```

   O resultado vai para `avaliacao/` dentro da primeira pasta informada.

   Para gerar só as curvas de aprendizado e conferi-las contra uma execução Monte Carlo anterior,
   use no `config.yaml` `etapas: {monte_carlo: false, vif: false, tsne: false}` e
   `curva_aprendizado: {referencia_mc: resultados/<execução do Monte Carlo>}`. Se a execução for
   interrompida, rode de novo com `saida: {retomar_de: <pasta da execução>}`: os modelos já
   concluídos são reaproveitados.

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

## Cenários

| Cenário | Variáveis | Uso na dissertação |
|---|---|---|
| `C_EAD` | 30 variáveis retidas pela triagem Qui-quadrado da análise exploratória | análise exploratória |
| `C0` | 18 sociodemográficas e clínicas | cenário de referência |
| `C1` | sexo, idade, situação conjugal, medicação psiquiátrica e doença crônica | variáveis clínicas resumidas |
| `C2` | 12 itens do SF-12 | SF-12 isolado |
| `C3` | C2 + C1 | SF-12 com variáveis clínicas |
| `C4`, `C5` | C3 sem `SF1203a` / sem `SF1203b` | redundância entre `SF1203a` e `SF1203b` |
| `C6` | C2 sem `SF1203b` + sexo e idade | contribuição das variáveis clínicas (comparação com C5) |
| `C7` | itens do componente físico + sexo e idade | componente físico |
| `C8` | seis itens do componente mental + sexo e idade | componente mental |
| `C8_*` | combinações de 2 a 6 itens do componente mental + sexo e idade | subconjuntos compactos |

O grupo `variantes_c8` gera as 57 combinações (15 de dois itens, 20 de três, 15 de quatro, 6 de
cinco e 1 de seis). A combinação com os seis itens é idêntica ao `C8` e serve só como
verificação de consistência, e as **56** demais são os subconjuntos compactos analisados na
dissertação. O nome indica os itens incluídos, por exemplo `C8_06c_07` = `SF1206c` + `SF1207` +
sexo e idade.

## Saídas

Cada execução cria `resultados/<AAAAMMDD_HHMMSS>_bal_FIT/` com:

| Arquivo | Conteúdo |
|---|---|
| `configuracao_execucao.json` | parâmetros, cenários, modelos e versões das bibliotecas |
| `fluxo_amostral.csv` | etapas de exclusão (TRIPOD+AI) |
| `splits_monte_carlo.npz` | índices de treino/teste das 300 partições |
| `vif/` | VIF por cenário e resumo |
| `sobreposicao.csv` | por cenário: perfis distintos, % de perfis únicos e em conflito, erro mínimo e proporção de vizinhos (k = 10) da outra classe, com a referência 2p(1 − p) |
| `<cenário>-tsne.png/.pdf` | projeção t-SNE (ilustrativa) |
| `<cenário>/metricas_por_repeticao_<cenário>.csv` | métricas e VN/FP/FN/VP de cada repetição |
| `<cenário>/resultados_medios_<cenário>.csv` | média e DP (%) por modelo |
| `<cenário>/melhor_repeticao_<cenário>.csv` | repetição de maior F1 por modelo (descritiva) |
| `<cenário>/<modelo>-matriz-media.png`, `-matriz-confusao.png` | matrizes de confusão |
| `<cenário>/<modelo>-curva-acumulada.png` | média acumulada das métricas ao longo das repetições |
| `<cenário>/<modelo>-curva-aprendizado.png/.pdf`, `curvas_aprendizado.csv` | curvas de aprendizado nas 300 partições |
| `<cenário>/parciais/` | curva de cada modelo, salva ao terminar (permite retomar) |
| `curvas_aprendizado_todos_cenarios.csv`, `curvas_gap_300.csv`, `curvas_resumo_por_ponto.csv` | consolidação das curvas |
| `verificacao_ponto_<n_treino>_vs_mc.csv` | o ponto de treino completo reproduz o Monte Carlo? |
| `avaliacao/elegibilidade.csv` | Sens.+Esp. e os três critérios de cada modelo × cenário |
| `avaliacao/resumo_cenarios.csv` | elegíveis, pior caso, melhor caso, verificação pelo F1, modelos semelhantes e alternativa mais estável |
| `avaliacao/comparacoes.csv` | comparação entre cenários em cada pergunta de pesquisa |
| `avaliacao/sensibilidade_limiares.csv` | faixa de cada limiar em que as conclusões e os elegíveis não mudam (C0–C8) |
| `avaliacao/subconjuntos.csv`, `subconjunto_indicado.json`, `sensibilidade_subconjunto.csv` | pergunta (iv): subconjuntos semelhantes ao C8, subconjunto indicado e sua dependência dos limiares |

Os nomes de arquivo e as colunas são os mesmos da versão original em notebook.

## Metodologia resumida

- **População única para todos os cenários:** 917 participantes no banco e 856 na amostra
  analítica. Os 61 excluídos não responderam a nenhum item do SF-12. Não há registros
  duplicados no banco original. Prevalência de EDMA de 65,19% (558 com e 298 sem o diagnóstico).
- **Partições:** 300 partições `StratifiedShuffleSplit` 70/30 (599 treino, 257 teste), com
  semente `20261029`, geradas uma vez e compartilhadas por modelos e cenários.
- **Pré-processamento:** imputação pela moda e padronização (z-score), ajustadas apenas no treino
  de cada partição.
- **Desbalanceamento:** ponderação de amostras (`sample_weight` no modo `balanced`), calculada no
  treino de cada partição e aplicada só no ajuste do classificador.
- **Modelos:** Random Forest, XGBoost, Árvore de Decisão, Regressão Logística, SVM Gaussiano
  (RBF), SVM Linear, SVM Gaussiano com K-Means (RBF sobre as distâncias a 20 centróides), MLP,
  LightGBM, CatBoost e Gradient Boosting.
- **Hiperparâmetros:** fixos em `modelos.py`. Foram obtidos na dissertação por `GridSearchCV`
  (5 folds estratificados) no cenário C0 com a amostra analítica, seguido de refinamento manual
  no mesmo cenário (uma repetição, semente 42), pelo F1-score. O pacote **não** refaz essa busca.
- **Comparação:** descritiva, pela média ± DP das 300 partições e pela regra de um desvio
  padrão. A dissertação não aplica testes de hipótese, pois partições e cenários compartilham
  participantes (Nadeau e Bengio, 2003). A "melhor repetição" é descritiva e não estima
  desempenho.
- **Elegibilidade e comparação** (`avaliacao.py`): Sensibilidade + Especificidade ≥ 1,30,
  Especificidade ≥ 50% e DP do F1-score ≤ 15 p.p., calculados sobre as médias das 300
  repetições. O melhor modelo de cada cenário é o elegível de maior Recall médio, com o F1-score
  como verificação; diferenças menores que um desvio padrão do melhor são descritas como
  desempenho semelhante. Os cenários são comparados pelo melhor caso, com a mesma regra. O
  módulo também calcula a faixa de limiares em que as conclusões não mudam e aplica a regra de
  escolha do subconjunto compacto (pergunta iv).
- **Sobreposição entre as classes** (`sobreposicao.py`): medida descritiva, que não entra no
  treinamento nem na avaliação.

Detalhes em [docs/metodologia.md](docs/metodologia.md).

## Correspondência com a dissertação

| Resultado na dissertação | Execução original | Como reproduzir |
|---|---|---|
| Cenários C0–C8 | `20261105_030600_bal_FIT` | `edma-mc --config config.yaml` |
| Subconjuntos `C8_*` | `20261105_033459_bal_FIT` | `edma-mc --config config.yaml --cenarios variantes_c8` |
| Curvas de aprendizado | `20261108_154612_curvas300` | etapa `curvas_aprendizado` (padrão: 300 partições) |
| Elegibilidade, comparações e pergunta (iv) | tabelas do Capítulo 6 e Apêndices B e C | `edma-mc --avaliar <execução C0–C8> <execução C8_*>` |
| Sobreposição entre as classes | Seção 6.6 | etapa `sobreposicao` |

As curvas usam as **300** partições e 8 tamanhos de treino igualmente espaçados entre 10% e
100% do treino (59 a 599 participantes). Cada subamostra é estratificada e sorteada com a
semente 42 + 1000r + j (r = partição, a partir de 1; j = índice do tamanho, a partir de 0), de
modo que a subamostra de cada partição e tamanho é a mesma para todos os modelos e cenários.
Com 100% do treino, o ajuste coincide com o do Monte Carlo. Para uma execução mais rápida,
reduza `curva_aprendizado.n_particoes` (as subamostras das partições mantidas não mudam).

Para conferir a reprodução, use `populacao.n_esperado: 856` (a execução para se a população
final for diferente), as versões de `requirements.txt` e `monte_carlo.n_jobs: 1`. Bibliotecas
com paralelismo interno (LightGBM, CatBoost, XGBoost) podem ter diferenças de ponto flutuante
desprezíveis conforme o número de *threads*.

## Testes

```bash
pip install -e ".[dev]"
pytest
```

Os testes usam dados sintéticos. Eles verificam a recodificação, o fluxo amostral, os 11 modelos e
a equivalência com o laço original do notebook. Também verificam que a execução paralela dá o
mesmo resultado que a sequencial e rodam uma execução completa de ponta a ponta. Nas curvas de
aprendizado, os testes conferem que as subamostras são pareadas entre modelos, que o ponto de
treino completo reproduz o Monte Carlo, que a retomada reaproveita só checkpoints compatíveis e
que uma retomada com partições diferentes é recusada.

## Como citar

```
RADTKE, Jones Bunilha. Exploração de técnicas de aprendizado de máquina para auxílio no
diagnóstico de transtornos de humor com base em análises clínicas. 2026. Dissertação
(Mestrado em Engenharia Eletrônica e Computação) – Universidade Católica de Pelotas,
Pelotas, 2026.
```

## Autor

Jones Bunilha Radtke — [ORCID 0009-0006-4508-1504](https://orcid.org/0009-0006-4508-1504) —
jones.radtke@sou.ucpel.edu.br

Orientador: Prof. Dr. Sérgio José Melo de Almeida (PPGEEC/UCPel).

## Licença

<defina a licença: por exemplo, MIT para o código>
