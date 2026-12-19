# Notas metodológicas

## Variáveis

- **Desfecho:** `miniA08AT`, episódio depressivo maior atual (MINI, módulo A).
  Valores: 1 = presente, 0 = ausente.
- **Sociodemográficas e clínicas:** 3 numéricas (`a05idade`, `a14qtirm`, `SuicidioFam_num`) e
  15 binárias (ver `dados.SOCIO_BINARIAS`).
- **SF-12:** 12 itens, recodificados para o sentido **maior = pior**, conforme a codificação
  do banco APESM/UCPel. Os itens 6a–6c e 7 estão na escala SF12CAL, com 6 categorias, e os
  itens 3a, 3b, 4a e 4b como sim/não:

| Itens | Original | Recodificado |
|---|---|---|
| SF1201, SF1205 | 1–5 | mantido |
| SF1202a, SF1202b | 1 dificulta muito, 2 um pouco, 3 não | 3 − x (2, 1, 0) |
| SF1203a/b, SF1204a/b | 1 sim, 2 não | 1 sim, 0 não |
| SF1206a (calmo), SF1206b (energia) | 1 todo o tempo … 6 nem um pouco do tempo | x − 1 (0–5) |
| SF1206c (desanimado) | 1 todo o tempo … 6 nem um pouco do tempo | 6 − x (5–0) |
| SF1207 (interferência social) | 1 todo o tempo … 6 nem um pouco do tempo | 6 − x (5–0) |

Valores fora dessas faixas interrompem a execução, para que nenhum erro de codificação vire
dado ausente sem aviso. Todos os modelos padronizam as variáveis (z-score) depois da imputação.
Por isso, deslocar a codificação de um item (por exemplo, 1–6 em vez de 0–5) não altera nenhum
resultado. Só a **direção** importa.

## População

Os mesmos critérios valem para todos os cenários:

1. exclusão de quem não tem o desfecho;
2. `modo_dedup='registro_completo'`: exclusão de registros idênticos em **todas** as colunas do
   banco original;
3. `excluir_sem_sf12=True`: exclusão de quem não respondeu nenhum item do SF-12.

O fluxo amostral é salvo em `fluxo_amostral.csv`, para o relato TRIPOD+AI. Na execução da
dissertação foram 917 → 856 participantes: 61 sem SF-12, prevalência de EDMA de 65,19%.

O modo `subespaco_legado` reproduz o comportamento anterior, que deduplicava X + y no subespaço de
cada cenário. Use-o só para comparação.

## Validação Monte Carlo

- 300 partições `StratifiedShuffleSplit` (70/30), com semente `20261029`. São geradas **uma vez**
  e reutilizadas por todos os modelos e cenários. A repetição *i* é a mesma divisão para todos,
  o que torna equitativa a comparação entre modelos e cenários. Os índices ficam em
  `splits_monte_carlo.npz`.
- Comparação descritiva, pela média ± DP das 300 repetições e pela regra de um desvio padrão.
  Não são aplicados testes de hipótese, pois as partições e os cenários compartilham
  participantes e as repetições não são independentes (Nadeau e Bengio, 2003).
- Pré-processamento (imputação pela moda + z-score) ajustado apenas no treino de cada partição.
- Balanceamento por `sample_weight='balanced'`, calculado no treino de cada partição.
- Métricas por repetição: acurácia, F1, precisão, recall, especificidade, acurácia balanceada,
  proporção de positivos previstos e reais, e VN/FP/FN/VP
  (`metricas_por_repeticao_<cenário>.csv`).
- "Melhor repetição" é a de maior F1. Ela é descritiva e não deve ser usada como estimativa de
  desempenho.

## Curvas de aprendizado

Usam as **mesmas 300 partições** do Monte Carlo e 8 frações do treino igualmente espaçadas entre
10% e 100% (59 a 599 participantes). Para cada
partição *r* e fração *f* (de índice *j*):

- *f* < 1: subamostra estratificada do treino da partição, com semente `42 + 1000·r + j`. A
  subamostra (*r*, *f*) é a mesma para todos os modelos e cenários (pareada) e não depende da
  ordem de execução nem do paralelismo;
- *f* = 1: treino completo da partição, isto é, exatamente o ajuste do Monte Carlo na repetição
  *r*.

Os pesos `balanced` são recalculados em cada subconjunto. O modelo é avaliado no próprio
subconjunto e no teste da partição (257 amostras). As linhas de referência são o F1 do
classificador trivial (tudo positivo), 2p / (1 + p), e a acurácia balanceada do acaso (0,5).

**Verificação.** No ponto *f* = 1, as métricas de teste devem coincidir com
`metricas_por_repeticao_<cenário>.csv` (diferença de até ~1e-12). O resultado fica em
`verificacao_ponto_<n_treino>_vs_mc.csv`. A comparação é feita com o Monte Carlo da própria
execução e, se `curva_aprendizado.referencia_mc` estiver definido, também com uma execução
anterior. Nesse caso, as partições são conferidas contra o `splits_monte_carlo.npz` dela, e a
execução para se forem diferentes.

**Consolidação.** `curvas_gap_300.csv` traz treino, teste e diferença (em %) no ponto *f* = 1.
`curvas_resumo_por_ponto.csv` traz média, dp e percentis 2,5–97,5 entre partições para cada ponto.
Os percentis descrevem a dispersão entre partições e **não** são um IC 95% da média, porque as
partições se sobrepõem e não são independentes.

**Execução.** As partições rodam em paralelo. XGBoost, LightGBM e CatBoost já usam todos os
núcleos internamente, então rodam as partições em sequência
(`curva_aprendizado.modelos_sequenciais`); isso muda só o tempo. Ao terminar cada cenário × modelo,
a curva é salva em `<cenário>/parciais/`. Para continuar uma execução interrompida, use
`saida.retomar_de`. Na execução da dissertação (9 cenários × 11 modelos, 8 núcleos), as curvas
levaram 3,7 h; o CatBoost respondeu por 55% desse tempo.

Na execução `20261105_030600_bal_FIT` as curvas usaram só as 30 primeiras partições, com sementes
sequenciais. A execução `20261108_154612_curvas300` refez as curvas com o método acima, e o ponto
*f* = 1 reproduziu o Monte Carlo nas 99 combinações de cenário × modelo.

## Diagnósticos

- **VIF:** com intercepto explícito, só com preditores, sobre `df_base`. Inclui eliminação
  iterativa (limiar 10) como diagnóstico e o número de condição da matriz padronizada.
- **Qui-quadrado:** teste univariado de cada feature com o desfecho, excluindo ausentes par a par.
- **Spearman:** matriz de correlação por cenário, com ausentes imputados pela moda.
- **Sobreposição entre as classes:** no espaço de cada cenário, após imputação pela moda e
  z-score ajustados na amostra completa, a proporção média dos 10 vizinhos mais próximos
  (distância euclidiana) que pertencem à outra classe. Como na dissertação, buscam-se 11
  vizinhos e descarta-se o primeiro; com perfis repetidos, o primeiro pode ser uma cópia do
  participante, e o valor fica um pouco abaixo do obtido com `modo: estrito`, que nunca conta o
  próprio participante (no C1, 39,8% contra 42,5%; nos cenários sem perfis repetidos, iguais). Sem
  relação entre variáveis e desfecho, o valor esperado é 2p(1 − p) = 45,4%. O arquivo traz também
  o número de perfis distintos de respostas, a porcentagem de participantes com perfil único e em
  perfis com as duas classes, e o erro mínimo de qualquer classificador que só veja essas
  variáveis. É descritiva e não participa do treinamento nem da avaliação.

## Elegibilidade e comparação (`avaliacao.py`)

Calculadas sobre as médias e os desvios padrão das 300 repetições, sem testes de hipótese.

1. **Elegibilidade:** Sensibilidade (Recall) + Especificidade ≥ 1,30, Especificidade ≥ 50% e DP do
   F1-score ≤ 15 p.p. Os limiares foram fixados após a análise preliminar do C0. Modelos
   inelegíveis continuam nas tabelas e no pior caso, mas não podem ser indicados.
2. **Comparação no cenário:** melhor modelo = elegível de maior Recall médio, com o F1-score médio
   como verificação. Outro elegível cujo Recall fica a menos de um DP do melhor tem desempenho
   semelhante; entre eles, o de menor DP do Recall é a alternativa mais estável. Pior caso =
   menor Recall e menor F1 entre todos os modelos.
3. **Comparação entre cenários:** pelo melhor caso, com a mesma regra de um DP. Cenário sem
   elegível não atende. Perguntas: (i) C0, C1 × C2 e, como complemento, C5 × C6; (ii) C3 × C4 ×
   C5; (iii) C7 × C8.
4. **Sensibilidade aos limiares:** para cada critério, com os outros fixos, a faixa de valores em
   que não mudam os cenários que atendem e o melhor modelo de cada um, e a faixa em que não muda o
   conjunto de elegíveis. Calculada só sobre C0–C8.
5. **Pergunta (iv):** regra fixada antes da análise. Um subconjunto é semelhante ao C8 quando o
   seu melhor caso de Recall fica a menos de um DP do melhor caso do C8. O indicado é o de menor
   número de itens entre os semelhantes com modelo elegível; empates pelo maior Recall, mais
   elegíveis e menor DP do Recall. A combinação com os seis itens (idêntica ao C8) fica de fora.

## Paralelismo e reprodutibilidade

As repetições são independentes e rodam em paralelo com `joblib` (`monte_carlo.n_jobs`). A
ordem das partições e as sementes não mudam, e os testes garantem que a saída paralela é igual à
sequencial. Bibliotecas com paralelismo interno (LightGBM, CatBoost, XGBoost) podem ter diferenças
de ponto flutuante desprezíveis conforme o número de *threads* disponível. Para reproduzir uma
execução, use as versões de `requirements.txt` e `n_jobs: 1`.
