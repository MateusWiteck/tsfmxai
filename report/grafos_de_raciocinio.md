# Grafos de raciocínio do relatório

Estrutura argumentativa proposta para o relatório brasileiro, da introdução ao desenvolvimento. As setas indicam progressão. Ramos paralelos ocupam parágrafos próprios e convergem quando sustentam uma conclusão comum.

## 1. Introdução

    Lacuna A: pré-treinar para relações entre canais requer dados variados,
              com fontes e atrasos controláveis.
    Lacuna B: avaliar explicações de uma previsão requer uma referência
              para o alvo e o instante previstos. Um rótulo de classe e
              sua subsequência discriminativa respondem a outra pergunta.
                    ↓
    Solução comum: amostrar, executar e conservar equações multivariadas.
      ├─ Trajetórias → pré-treinamento → transferência para dados reais.
      └─ Equações → pares canal–defasagem → avaliação da explicação.

O parágrafo de avaliação de explicabilidade segue a conexão abaixo.

    Spinnato → geração aleatória para classificação, com padrões conhecidos.
      ↓
    Forecasting → referência para um valor futuro, seus canais e defasagens.
      ↓
    Barić e Hertel → mecanismos conhecidos em cenários predefinidos.
      ↓
    Proposta → amostrar continuamente novos sistemas ou fornecer equações
             → variar dependências temporais e entre variáveis
             → conservar a referência de cada caso para avaliar explicações.

Essa sequência ocupa um único parágrafo na motivação. O mesmo gerador fornece dados de pré-treinamento e casos de benchmark. A supervisão auxiliar deriva da conservação das equações.

A composição do corpus afeta a transferência nos experimentos de *Mix, Don’t Pick*. Coleções predominantemente univariadas oferecem poucas tarefas multivariadas e observações reais raramente incluem a equação geradora. Isso motiva produzir relações controladas, como no pré-treinamento multivariado do Chronos-2. O LMC gera correlação por sinais compartilhados; uma recorrência permite escolher uma leitura dirigida e defasada. Os ajustes AR exploratórios de um passo motivam essa parametrização, e a realimentação explica a necessidade de controle de estabilidade.

### 1.1 Motivação

    Uso industrial → demanda, operação e capacidade.
      ↓
    Amazon, Google e Datadog → interesse declarado em planejamento,
    implantação simplificada e monitoramento de muitas séries.
      ↓
    Reutilizar pesos entre aplicações → Faw mostra ganhos com adaptação
    supervisionada e em contexto em vários datasets.
      ↓
    A composição do corpus afeta a transferência → Mix, Don’t Pick.
      ↓
    Coleções predominantemente univariadas → gerar tarefas multivariadas.

O primeiro parágrafo inclui os motivos industriais e links às empresas. Faw aparece qualitativamente no segundo, com evidência em vários datasets. O ramo de explicabilidade reúne Spinnato, o alvo futuro de forecasting, os cenários de Barić/Hertel e a proposta de amostrar novos sistemas em um único parágrafo. Os dois problemas convergem no gerador comum.

Modelos fundacionais permitem reaproveitar aprendizado em novas aplicações → Faw et al. mostram previsões competitivas em zero-shot e melhora com ajuste supervisionado ou adaptação em contexto → o aprendizado transferido depende dos exemplos de pré-treinamento → tarefas multivariadas precisam expor relações entre canais → como produzir e controlar essas relações nos dados de treinamento?

O exemplo de Faw ocupa um parágrafo, com técnicas e resultado qualitativo. A referência é a Tabela 1 de [Faw et al., ICML 2025](https://proceedings.mlr.press/v267/faw25b.html), chave bibliográfica `faw2025incontext`.

### 1.2 Priors sintéticos para previsão multivariada

Um prior define como amostrar tarefas de treinamento.

    ├─ A. Padrões dentro de cada série
    │     KernelSynth gera padrões variados.
    │     Mix, Don’t Pick fundamenta sua inclusão na receita.
    └─ B. Relações entre séries
          Chronos-2 descreve geração de tarefas multivariadas.
          LMC-Synth fornece uma receita reproduzível com sinais compartilhados.
          Recorrências especificam canais e atrasos utilizados.

A + B → combinar canais KernelSynth com canais governados por equações → usar as séries no pré-treinamento e as equações em tarefas de benchmark com dependências conhecidas.

Dar um parágrafo à diversidade univariada, outro às relações multivariadas e um terceiro à proposta. Delimitar as afirmações de desempenho às condições avaliadas nos trabalhos citados. Explicitar o acesso à descrição publicada e a disponibilidade da implementação multivariada do Chronos-2 no projeto.

### 1.3 Perguntas de pesquisa e objetivos

A composição do corpus determina as dependências que o modelo encontra no
pré-treinamento. O gerador combina padrões univariados com dependências
diretas e defasadas e conserva as equações usadas na simulação.

    Gerador multivariado estável e reproduzível → objetivo técnico comum
      ├─ Trajetórias → janelas de treino → RQ1
      │     O prior com dependências diretas explícitas melhora a previsão
      │     em dados reais? Comparar Chronos-2 treinado com a receita
      │     proposta e com LMC-Synth sob os dois orçamentos.
      └─ Equações registradas
           ├─ Alvo auxiliar → RQ2
           │     Medir recuperação da estrutura geradora a partir do
           │     histórico e efeito da supervisão no erro de previsão.
           └─ Referência conhecida → contribuição da biblioteca
                 Gerar cenários controlados e demonstrar a avaliação
                 de atribuições pós-hoc sem montar cada caso à mão.

### 1.4 Organização do trabalho

A fundamentação define os dois objetos de avaliação. Método e requisitos estabelecem como produzi-los com um gerador comum. Desenvolvimento acompanha a janela até o previsor e a equação até o avaliador. Os resultados respondem às duas perguntas separadamente.

Propriedades dos dados → fundamentação → lógica da comparação → metodologia → entregas necessárias → requisitos → implementação e evidências → desenvolvimento → resposta e limites → considerações finais.

## 2. Fundamentação conceitual

### 2.1 Priors de previsão

O modelo recebe histórico e futuro → a receita determina conteúdo e frequência das janelas.

    ├─ KernelSynth → estrutura temporal individual.
    ├─ LMC-Synth → relações por sinais latentes compartilhados.
    └─ Recorrência → relações explícitas com valores passados.

Junção → cada receita expõe a mesma arquitetura a problemas de previsão diferentes.

### 2.2 Dependências temporais e referências de explicação

Padrão que determina uma classe → máscara de instantes discriminativos. Equação de previsão → escolher variável alvo e horizonte → identificar pares de canal e defasagem na atualização de um passo. A partir daí, distinguir associação e dependência direta.

Duas medições variam juntas.

    ├─ A. Ambas acompanham um ciclo diário compartilhado.
    └─ B. Uma equação lê a outra variável com dois passos de atraso.

A + B → associação pode aparecer nos dois casos → a equação identifica entradas diretas, canais e defasagens → essa estrutura fornece a referência do teste de explicabilidade.

### 2.3 Representação simbólica

Amostrar expressão → atribuir canais, defasagens, operadores e parâmetros → executar no tempo e conservar a estrutura.

    ├─ Estrutura codificada → alvo auxiliar no treinamento.
    └─ Entradas diretas → referência para atribuições.

Os ramos terminam separados porque correspondem a tarefas diferentes.

### 2.4 Estabilidade de geradores recursivos

A saída retorna como entrada → uma equação válida pode produzir trajetória inutilizável.

    ├─ Amplitude → faixa de valores utilizável.
    ├─ Sensibilidade → evolução do efeito da história inicial.
    └─ Estacionariedade → condições para preservar a distribuição.

Junção → declarar garantias de cada família → verificar trajetórias → entender quais exemplos chegam ao treinamento.

## 3. Metodologia

### 3.1 Da simulação univariada ao prior multivariado

Examinar uma recorrência isoladamente.

    ├─ A. Inspecionar equações → cobertura de estruturas e defasagens.
    └─ B. Simular trajetórias → efeito de estabilidade e inicialização.

A + B → critérios para construir e verificar canais → introduzir topologias → incluir KernelSynth → obter família configurável de receitas.

### 3.2 Comparação sob dois orçamentos

Inicializar os modelos do zero faz de cada receita sintética sua exposição completa ao treino. No Estudo B, sortear um sistema novo por janela evita reutilização de trajetórias e permite medir o custo dessa escolha na mesma máquina.

Comparar retrospectivamente P25 e P50 em Ibirapuera, Bahia, ETTh1, ETTh2 e Weather → agregar o MAE relativo ao controle sazonal pela média geométrica, com peso igual por dataset → confirmar P50 por uma margem pequena → comparar a receita usada nos estudos com LMC-Synth usando Chronos-2.

    ├─ Estudo A → igualar atualizações e janelas → comparar aprendizado.
    └─ Estudo B → igualar tempo e incluir geração de lotes
                  → medir espera, volume consumido e previsão.

A + B → mesmas origens e horizontes → verificar direção dos resultados sob os dois controles.

Os cinco datasets entram na comparação retrospectiva das misturas. Reportar os resultados por dataset para mostrar onde a vantagem de P50 se repete e onde P25 fica à frente.

### 3.3 Uso das equações registradas

O desenho do benchmark começa pelo alvo futuro e pela equação que o atualiza. Fixar um sistema → simular observações → obter a previsão de um modelo congelado → confrontar a atribuição com as entradas diretas daquele alvo. Isso operacionaliza a segunda lacuna.

Equação conhecida.

    ├─ Durante o treino → supervisão derivada da equação
    │                     → comparar com e sem alvo → previsão e custo.
    └─ Na avaliação pós-hoc → previsor fixo, equação conhecida pelo avaliador
                             → comparar atribuições com canais e defasagens
                             → recuperação de dependências diretas.

## 4. Requisitos

### 4.1 Requisitos do prior sintético

As duas lacunas compartilham o requisito de reprodução. Para treino, reproduzir uma janela e sua procedência. Para o benchmark, recuperar também a equação executada e verificar a referência do alvo.

Condições para executar os estudos.

    ├─ Gerar → configurar canais, fontes, defasagens e famílias.
    ├─ Validar → janelas numericamente utilizáveis e reproduzíveis.
    ├─ Entregar → corpus preparado ou geração durante o treinamento.
    └─ Avaliar → orçamento, checkpoint e condições registrados.

Cada ramo termina em uma propriedade verificável.

## 5. Desenvolvimento

As setas representam dependencias logicas. Os ramos A-F detalham 5.2 e
os ramos A-D detalham 5.3, sem impor novos titulos ao texto.

```text
5.1 Tecnologias utilizadas
  Python/NumPy -> simulacao
  PyTorch/Chronos-2 -> treino, previsao e atribuicoes
  Notebooks -> configuracoes, resultados e reproducao

5.2 Projeto e implementacao
  Ponto de partida -> mecanismo -> trajetoria -> janela
                    -> distinguir os niveis de reutilizacao
  A. Mecanismo isolado
     Motivacao AR -> evidencia exploratoria de cobertura de um passo
     -> limites da aproximacao -> vocabulario e AST
     -> construir equacao -> executar com historico e inovacoes
     -> reproducao e paralelizacao
     Resultado do ramo -> mecanismo executavel e registrado
  B. Controles de estabilidade
     Realimentacao -> risco de amplificacao
     -> propriedades e diagnosticos
     -> original / contracao no dominio / Shao-Wu / Heaps
     Resultado do ramo -> condicoes matematicas e vocabulario permitido
  C. Inicializacao
     Escolher historicos -> respeitar condicoes de cada familia
     -> controlar aquecimento e janelas de comparacao
     Resultado do ramo -> estado inicial compativel com a simulacao
  D. Sistema multivariado hibrido [depende de A, B e C]
     Configuracao e topologia
       +-> trajetorias KernelSynth
       +-> equacoes recorrentes com fontes e defasagens
     -> atualizacao sincrona a partir do mesmo passado
     Resultado do ramo -> trajetoria multivariada sincronizada
  E. Informacao derivada das equacoes
     Equacao registrada
       +-> suporte canal-defasagem -> referencia de explicacao
       +-> codificacao da estrutura -> alvo auxiliar de treino
     Resultado do ramo -> dois objetos para usos experimentais distintos
  F. Entrega de dados [recebe D e os alvos aplicaveis de E]
     Extrair janela -> separar historico e futuro
     -> verificar validade na precisao de treino -> registrar procedencia
       +-> corpus preparado -> registrar preparacao e reutilizacao
       +-> geracao durante treino -> registrar exemplos novos e espera
     Resultado do ramo -> lotes e registros de exposicao e custo

5.3 Testes e avaliacao
  A. Comportamento e custo dos geradores
     Trajetorias -> validade e caudas
     Inicializacao -> efeito nas observacoes
     Execucao -> custo e throughput
     Resultado do ramo -> comportamento empirico das familias implementadas
  B. Transferencia para series reais
     P25 e P50 nos cinco datasets -> media geometrica com pesos iguais
     -> P50 ligeiramente melhor no agregado (0,9892 vs. 0,9987)
     -> mesma arquitetura, pesos aleatorios -> comparar com LMC-Synth
       +-> Estudo A: mesma exposicao -> erros nos mesmos alvos
       +-> Estudo B: mesmo tempo incluindo geracao
           -> erros + volume consumido + reutilizacao + espera
     Resultado do ramo -> desempenho da receita completa nos dois orcamentos
       -> considerar dados gerados, diversidade e reutilizacao de mecanismos
          e trajetorias, e custo de geracao
  C. Supervisao auxiliar
     Mesmo prior -> treino de previsao / previsao com alvo de equacao
     -> comparar erro, aprendizado auxiliar e custo
     Resultado do ramo -> ganho pequeno nos cinco datasets com a mesma
     exposição no corpus de baixo ruído
     Extensão exploratória do Estudo A
       Diagnóstico de séries dominadas pelo ruído
       → reduzir a escala da inovação e aumentar a proporção de Heaps
       → medir previsão e recuperação do esqueleto separadamente
       → MAE 9% a 15% menor que LMC-Synth nos cinco datasets
       → recuperação top-1 de 6,9% nas amostras do novo gerador
       → controle no mesmo corpus sem cabeça e sem índice de canal
       → cabeça e índice: MAE 0,1% a 2,7% menor nos cinco datasets
  D. Explicacoes pos-hoc
     Sistema conhecido -> alvo de um passo -> suporte direto
     -> Chronos-2 fixo -> gradiente / gradiente vezes entrada
     -> ordenar canal-defasagem -> medir recuperacao
       +-> dependencias diretas
       +-> influencia por variavel intermediaria
     Resultado do ramo -> recuperacao parcial e limites da referencia direta
```

Ligacoes entre os ramos

- Niveis de reutilizacao + 5.2.F -> interpretar exposicao nos Estudos A e B.
- Custo empirico de 5.3.A + registros de 5.2.F -> interpretar o Estudo B.
- Suporte direto de 5.2.E -> referencia usada em 5.3.D.
- Codificacao da expressao de 5.2.E -> supervisao auxiliar em 5.3.C.

A cobertura AR integra a motivacao do projeto em 5.2.A. A comparacao de
5.2.B estabelece condicoes e restricoes, enquanto 5.3.A mede resultados
empiricos. Os tres resultados finais respondem separadamente sobre
transferencia, supervisao auxiliar e recuperacao de dependencias.

## Referências e alvos derivados das equações

Equação instanciada.

    ├─ Ler canais e defasagens → dependências diretas → benchmark sintético.
    └─ Codificar estrutura → representação numérica → alvo auxiliar de treino.

#### Entrega de lotes

Definir conteúdo da janela e alvos auxiliares aplicáveis.

    ├─ A. Preparar corpus antes do treino → Estudo A.
    └─ B. Gerar lotes durante o treino → Estudo B.

A + B → mesma interface de previsão → registrar preparação e espera onde ocorrem.

### 5.3 Testes e avaliação

Responder à RQ1 com a previsão em dados reais sob os dois orçamentos e interpretar a comparação com as medidas de entrega e reutilização. Responder à RQ2 com os contrastes de supervisão auxiliar e a recuperação da estrutura geradora. A avaliação pós-hoc demonstra o uso das equações como referência da biblioteca.

#### Caracterização do gerador

Equações amostradas → cobertura. Séries produzidas → estabilidade e comportamento. Custo até o treinamento → geração e entrega. As três respostas caracterizam a receita efetivamente usada.

#### Previsão em dados reais

Receita selecionada → checkpoints sob condições comuns.

    ├─ A. Mesmo volume de treinamento → erro por dataset.
    └─ B. Mesmo tempo de máquina → erro, volume consumido e espera.

A + B → condições em que a receita superou a referência → interpretar como comparação de receitas completas, incluindo dinâmica e reutilização.

#### Supervisão auxiliar

Mesmo prior.

    ├─ Modelo treinado para prever.
    └─ Modelo também treinado para representar a equação.

Junção → comparar previsão, alvo auxiliar e custo → concluir contribuição da supervisão nas condições testadas.

#### Benchmark de explicabilidade

Retomar a pergunta da introdução: para uma previsão de um passo, quantas entradas diretas conhecidas aparecem entre as mais destacadas? O escore é concordância com o processo gerador; a fidelidade ao comportamento interno do previsor é outra propriedade.

Equação conhecida → identificar dependências → prever com modelo fixo → ordenar entradas por atribuição → contar dependências diretas recuperadas → introduzir variável intermediária.

    ├─ Efeito direto → entrada aparece na equação do alvo.
    └─ Efeito propagado → influência chega por outro canal.

Junção → explicar qual recuperação a métrica recompensa.

O desenvolvimento termina com três conclusões próprias: efeito da receita sobre previsão real, contribuição da supervisão por equações e recuperação de dependências pelas explicações.

## Referências de organização argumentativa

Referência científica para o ramo de classificação: [Spinnato et al., LASTS, seção 5.5](https://doi.org/10.1145/3624480).

- [Mann e Thompson — Rhetorical Structure Theory](https://www.sfu.ca/rst/pdfs/Mann_Thompson_1987.pdf).
- [Mensh e Kording — Ten Simple Rules for Structuring Papers](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005619).


## Retomada das ideias nas demais se??es

| Ideia | Onde retomar | Papel no argumento |
|---|---|---|
| Interesse industrial e escala | Metodologia e or?amento de tempo | Contextualizar por que tempo de gera??o, espera por lotes e volume entregue importam. A declara??o industrial sustenta a relev?ncia da tarefa. O protocolo determina o or?amento experimental. |
| Implanta??o simplificada | Fundamenta??o de zero-shot | Explicar o uso de pesos fixos em um novo hist?rico. As fontes do Google sustentam o motivo aplicado. |
| Faw e adapta??o em v?rios datasets | Fundamenta??o dos modos de uso | Relacionar zero-shot, fine-tuning e exemplos no contexto. A avalia??o real do projeto usa checkpoints fixos. |
| Composi??o do corpus | Sele??o da mistura e discuss?o | Mix, Don?t Pick fundamenta comparar receitas empiricamente. Identificar arquiteturas e condi??es de cada estudo. |
| Sinais compartilhados e leituras defasadas | Fundamenta??o e topologia | Explicar a diferen?a entre LMC e as equa??es executadas, com TimePFN como refer?ncia. |
| Aproxima??o AR de um passo | Motiva??o da recorr?ncia e cobertura | Retomar os resultados explorat?rios e a sele??o de ordem no pr?prio conjunto avaliado. |
| Gera??o cont?nua de casos | Requisitos e implementa??o | Descrever amostragem dentro da gram?tica configurada, seeds, valida??o e distin??o entre mecanismo, trajet?ria e janela. |
| Gera??o aleat?ria para classifica??o | Fundamenta??o e protocolo p?s-hoc | Spinnato permite discutir a refer?ncia discriminativa e chegar ? defini??o da refer?ncia canal?defasagem para previs?o. |
| Cen?rios conhecidos de forecasting | Trabalhos relacionados e avalia??o | Bari? e Hertel situam os precedentes. Justificar casos definidos pelo usu?rio e sistemas amostrados. Indicar quais casos foram efetivamente avaliados. |
| Equa??es como supervis?o auxiliar | M?todo e resultados | Confrontar o custo dos alvos auxiliares com os efeitos observados na previs?o. |
| Duas lacunas e um gerador | Desenvolvimento e conclus?o | Acompanhar trajet?ria at? o treino e equa??o at? o avaliador. Concluir cada ramo com suas pr?prias evid?ncias. |

## 6. Considerações finais

    RQ1: receita completa → previsão em dados reais sob os dois orçamentos.
    RQ2: supervisão pelas equações → erro de previsão e recuperação da estrutura.
    Uso adicional da biblioteca: equações como referência → recuperação parcial
    das dependências diretas pelas atribuições no estudo pós-hoc.

    Limites ? uma semente, intervalos pendentes e fatores combinados.
      ?
    Continuidade ? variar fatores, repetir execu??es e ampliar os casos
                   do benchmark de explicabilidade.

A capacidade de amostrar continuamente novos sistemas deve ser distinguida da extens?o da avalia??o j? executada, que usa um conjunto de equa??es fixas no estudo p?s-hoc. Nas conclus?es, a compara??o entre priors avalia receitas completas, incluindo din?mica e reutiliza??o de trajet?rias.

### Trabalhos futuros a partir dos mecanismos conhecidos

```text
Equacoes registradas
  +-> Desenrolar a dinamica por horizonte
  |   -> rastrear influencias indiretas -> ampliar os testes de explicabilidade
  +-> Simular pares com as mesmas inovacoes e uma intervencao controlada
  |   -> avaliar explicacoes e treinar respostas a intervencoes
  +-> Trocar a equacao em instantes conhecidos
  |   -> testar adaptacao ao novo regime e relevancia do historico longo
  +-> Usar dependencias conhecidas para orientar o treino
      -> aprender quais patches dividir -> refinar apenas trechos selecionados
      -> comparar erro e custo total com patches de tamanho fixo
```

## Fontes para os motivos industriais

- [Amazon ? Chronos-2](https://www.amazon.science/blog/introducing-chronos-2-from-univariate-to-universal-forecasting).
- [Google Research ? TimesFM](https://research.google/blog/a-decoder-only-foundation-model-for-time-series-forecasting/).
- [Datadog ? Toto e monitoramento em escala](https://investors.datadoghq.com/news-releases/news-release-details/datadog-ai-research-launches-new-open-weights-ai-foundation/).
