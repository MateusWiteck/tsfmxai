# Grafo de raciocínio do banner

O template institucional é vertical, com 74,1 × 105,8 cm. Use o cabeçalho e os créditos do PowerPoint original. A área central deve dar largura à pipeline e reservar a maior parte da área de resultados às tabelas.

```text
PROBLEMA
  ├─ Treinar previsores em relações temporais e entre variáveis
  └─ Avaliar explicações com dependências conhecidas
                          ↓
SOLUÇÃO COMUM — gerar séries e guardar as equações
                          ↓
PIPELINE — sistema sintético → estabilização → série multivariada
  ├─ Janelas → Chronos-2 → previsão
  │                ├─ Estudo A → mesma exposição ao treinamento
  │                └─ Estudo B → mesmo tempo de máquina, geração incluída
  │                     ↓
  │           Tabela 1 → erro de previsão nos cinco datasets
  │           Tabela 2 → volume entregue e espera por lotes no Estudo B
  └─ Equação registrada
        ├─ Teacher → alvo para a equation head → supervisão auxiliar
        └─ Dependências diretas → comparar com as atribuições do previsor fixo
                                       ↓
                             Tabela 3 → recuperação no top-k
                          ↓
CONCLUSÃO — ganhos de previsão e entrega; recuperação parcial em XAI
```

## Composição e roteiro de apresentação

| Região | Conteúdo visível | Como usar na apresentação |
|---|---|---|
| Topo, abaixo do cabeçalho | Duas caixas curtas, **Treinar a previsão** e **Avaliar explicações**, convergindo em **Séries sintéticas com equações conhecidas**. | Apresentar os dois problemas e apontar a solução comum. |
| Faixa central superior | [Pipeline completa](../diagrams/png/pipeline.png), em largura ampla. | Seguir primeiro a seta da série até a previsão. Voltar à equação para mostrar de onde vêm o alvo auxiliar e a referência de XAI. |
| Região central de resultados | Tabela 1 em largura ampla. Abaixo, Tabela 2, acompanhada por uma chave curta com os dois orçamentos. | Indicar o que foi igualado e ler as diferenças em erro. Usar a segunda tabela para explicar o custo de alimentar o treinamento. |
| Região inferior | Tabela 3 e um recorte do [diagrama de explicabilidade](../diagrams/png/explainability_benchmark.png), com a grade de atribuições e a referência canal × defasagem. | Explicar o que conta como acerto antes de comentar a recuperação parcial. |
| Fechamento | Uma frase com o resultado e outra com a extensão para influências indiretas, mudanças de regime e patches adaptativos. | Encerrar com o que foi observado e apontar para o próximo experimento. |

## Tabela 1 — Variação de MAE em relação ao LMC-Synth

| Dataset | A · Mesma exposição | B · Mesmo tempo |
|---|---:|---:|
| Ibirapuera | −8,9% | −2,3% |
| Bahia | −7,9% | −2,3% |
| ETTh1 | −9,7% | −3,9% |
| ETTh2 | −8,4% | −2,0% |
| Weather | −7,3% | −4,6% |

Valores negativos indicam erro menor. Valores de Ibirapuera e Bahia calculados a partir dos escores de MAE relativo do relatório. Os demais vêm dos contrastes publicados no relatório. Mesma arquitetura Chronos-2, uma semente por braço.

## Tabela 2 — Entrega de dados no Estudo B

| Em 10 h na mesma máquina | LMC-Synth | Gerador proposto |
|---|---:|---:|
| Janelas consumidas | 4,80 milhões | 5,30 milhões |
| Tempo de treino em espera por lotes | 11,84% | 0,64% |

Destaque visual: **cerca de 18× menos espera por lotes**. A medida é tempo de espera por dados registrado no treino.

## Tabela 3 — Dependências diretas recuperadas no top-k

| Cenário | k | Gradiente | Gradiente × entrada |
|---|---:|---:|---:|
| Univariado, defasagens consecutivas | 7 | 3,06 | 2,13 |
| Univariado, defasagens esparsas | 7 | 1,85 | 1,23 |
| Multivariado, entradas de outros canais | 2 | 0,13 | 0,02 |
| Multivariado, entradas próprias e de outros canais | 2 | 0,40 | 0,31 |

Os números são contagens médias de dependências diretas recuperadas. A referência vem de equações fixas e previsões de um passo.

## Diagramas de apoio

O [desenho dos estudos](../diagrams/png/studies_design.png) pode fornecer as duas chamadas compactas para os orçamentos. O [detalhe do Chronos-2](../diagrams/png/chronos2_modification.png) e o [interior do gerador](../diagrams/png/generator_internals.png) servem como apoio para perguntas técnicas. A pipeline tem prioridade no banner, onde também precisa haver espaço para ler as tabelas a distância.
