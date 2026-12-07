# Avaliação de números e fórmulas no relatório Brasil

Data: 3 de dezembro de 2026. Escopo: corpo e apêndices incluídos em `brazil_standard/main.tex`. Este documento recomenda alterações; nenhuma foi aplicada ao LaTeX. Os títulos identificam os segmentos, pois sua numeração muda com a edição.

## Critério

Uma fórmula merece o corpo quando define os exemplos vistos pelo modelo, a intervenção entre braços, o objetivo otimizado ou a medida usada para concluir que houve melhora. Uma relação pode afetar o treinamento sem que sua derivação precise aparecer no corpo. Configurações que alteram o corpus merecem uma tabela central; constantes internas e demonstrações ficam nos apêndices.

A avaliação preserva também a contribuição secundária de benchmark de explicações. Suas definições essenciais podem permanecer no corpo mesmo sem afetar o pré-treinamento. Ganho observado não demonstra que um fator isolado o causou: dinâmica, reutilização, ruído, índice de canal e custo do teacher precisam ser distinguidos.

Cada linha apresenta **estado atual → o que eu faria**. Parágrafos subordinados são agrupados quando tratam do mesmo objeto quantitativo. Seções sem objetos quantitativos relevantes não requerem entrada própria.

## Prioridades: conteúdos dos apêndices que deveriam subir

1. **Objetivo de treinamento:** trazer as perdas auxiliares, máscaras, pesos e normalização do protocolo para a apresentação da supervisão. Uma fórmula compacta do objetivo total é necessária; conferir reduções e denominadores contra a implementação antes de escrevê-la. A proposta editorial é `L = L_forecast + λ_s L_skeleton + λ_σ L_noise`, não uma transcrição já validada da função implementada.
2. **Intervenção arquitetural:** explicitar no corpo que head e índice de canal mudam juntos. Isso delimita a atribuição do ganho à supervisão auxiliar.
3. **Métricas:** definir MAE, WAPE quando usada, e média geométrica das razões de MAE antes da primeira tabela de resultados. Especificar canais, baseline e interpretação da razão.
4. **Seleção da mistura:** trazer a tabela curta de 25%/50% e a natureza retrospectiva da escolha. É uma decisão que determina os braços seguintes.
5. **Configuração executada:** consolidar topologia, fontes, lags, operadores, inicialização, estabilização e ruído em tabela do prior original e da variante. Não misturar defaults, piloto de estabilidade e parâmetros dos corpora treinados.

## Texto principal: capítulos 1–4 e notação

| Seção / objeto | Estado atual → o que eu faria | Motivo |
|---|---|---|
| Lista de símbolos | Notação de geração e de vários artigos → manter no corpo os símbolos recorrentes; deixar símbolos exclusivos da literatura junto de cada revisão. | Ajuda a ler as fórmulas centrais sem criar um catálogo desnecessário. |
| Introdução: motivação e priors | Contagens e resultados publicados, exemplos de atrasos → manter os que justificam problema e baseline; não antecipar tabelas dos resultados próprios. | Motivação não substitui evidência do treinamento realizado. |
| Fundamentos: dependências | `Y_t=aY_(t−1)+bX_(t−2)+ε_t` → manter um exemplo e a identificação dos pares variável–lag. | Define o objeto controlado pelo gerador e o suporte estrutural. |
| Fundamentos: representação e estabilidade | Conceitos de mecanismo, ruído e estacionariedade → manter relações essenciais sem derivações repetidas. | Necessário para interpretar o corpus, não para provar todos os construtores. |
| Fundamentos: Chronos-2 | Capacidades e benchmarks publicados → manter o que explica sua escolha; valores de patch/canais do experimento ficam na configuração do treinamento. | Evita confundir escores publicados com resultados do trabalho. |
| Metodologia: usos das equações e comparações | Exposição, tempo e cinco datasets → manter lógica dos controles; contagens exatas em tabela experimental. | Define quais perguntas as comparações respondem. |
| Requisitos | Exemplos numéricos de atrasos e condições de avaliação → manter um exemplo ilustrativo; não listar hiperparâmetros aqui. | Configuração executada deve ter um único local de referência. |

## Capítulo 5: representação e construção

| Seção / objeto | Estado atual → o que eu faria | Necessidade no corpo |
|---|---|---|
| Motivação AR | Equação linear geral → manter uma fórmula com intercepto, lags, coeficientes e inovação, explicando sua extensão não linear. | Alta: define a família de exemplos. |
| Aproximação AR | 53/33 casos, NMSE e proporções → manter tabela compacta e definição de NMSE; ordens/escores individuais no apêndice. | Justifica explorar AR; não prova reprodução dos GPs ou qualidade recursiva. |
| Vocabulário | Tabela de operadores e gramática completa → manter tabela e exemplo executável; gramática formal no apêndice se duplicar a tabela. | Operadores disponíveis importam; toda a sintaxe não precisa do corpo. |
| AST e binding | Slots e exemplo `0.7x_(t−2)+0.01` → manter um único antes/depois. | Explica a equação executada e o que fica fixo entre trajetórias. |
| Evolução por recorrência | `x_t=x_(t−1)+7` e derivada um → manter exemplo curto de tendência; discussão da fronteira de contração na seção de estabilidade. | Ilustração de expressividade, não evidência de ganho final. |
| Inovações e subconjuntos por método | Drift, ruído e restrições de linguagem → manter separação drift/ruído/histórico; consolidar diferenças das famílias em estabilidade. | São componentes diferentes da distribuição de treinamento. |
| Capacidade do encoder | `2K+1`, `3K+4`, `2K+3`, `4p+1`, limites 22/15/65 e vocabulário `2SL+5` → mover cálculos para apêndice. No corpo, junto da supervisão, explicar cobertura de todas as equações usadas. | Cobertura do teacher importa; aritmética de nós não precisa do corpo. |
| Teacher | 30 milhões, mistura 50/50, split 70/10/20, recuperação de skeleton e coeficientes → levar explicação essencial à supervisão auxiliar; tabela completa no apêndice. | Distinguir qualidade do teacher de recuperação pela head a partir das séries. |
| Teacher: tabela pendente | Resultados do corpus misto ainda vazios → retirar do fluxo dos resultados até existirem medições. | Campos vazios não sustentam a escolha ou os ganhos. |
| Amostragem de árvores | Divisões por contagens de Catalan → manter distribuição de tamanho e uniformidade condicional; algoritmo combinatório no apêndice. | O prior de estruturas importa; sua implementação recursiva não exige demonstração no corpo. |
| Equações fornecidas | Outro exemplo de binding → manter capacidade de fornecer equação e transformação pela família; cortar exemplo repetido. | Contribuição da biblioteca, secundária ao treinamento. |
| Geração de trajetórias | Histórico, ruído e múltiplas realizações → manter distinção mecanismo/trajetória/janela e reutilização. | Diversidade e exposição não são equivalentes. |
| Geração paralela | Jobs e mínimo de skeletons → manter política do pipeline treinado; comportamento histórico distinto no apêndice. | Não vincular diversidade de outro batch builder aos ganhos atuais. |
| Exemplos de transformações | Nove equações em duas tabelas paisagem → manter poucos exemplos representativos no corpo; coleção completa no apêndice. | Mostrar lag, interação e transformação basta para a ideia; nove casos não medem transferência. |

## Capítulo 5: estabilidade e inicialização

| Seção / objeto | Estado atual → o que eu faria | Relação com o treinamento |
|---|---|---|
| Propriedades matemáticas | Boundedness, momentos, contração e estacionariedade → manter distinções, evitando formalizações equivalentes em cada família. | Impede confundir ausência de explosão com estacionariedade. |
| Explosão | Limiar 100 e denominador de todas as tentativas → manter definição operacional junto dos resultados; regras de parada/indexação no protocolo. | Os percentuais dependem dessas escolhas. |
| Banda próxima de zero | 24 valores em ±0.15 com ruído 0.05 → manter janela/escala na legenda; interpretar o fenômeno no texto. | Percentual sem escala não é interpretável. |
| Caudas quase constantes | Fórmula de desvio máximo, persistência 48, redução 50% e categorias → manter definição verbal e escala no corpo; formalização completa no apêndice C. | Diagnóstico auxiliar, não objetivo de treinamento. |
| AST de referência | Histórico ±1 e ruído 0.05 → uma linha na tabela desse estudo. | Não são parâmetros universais do prior. |
| Jacobian: estado aumentado | Recorrência de dois lags e update vetorial → manter um exemplo compacto; derivação coordenada no apêndice. | A memória precisa entrar na condição de estabilidade. |
| Jacobian: contração | Jacobiano explícito, norma ponderada, ganho e esquecimento → manter uma condição compacta e seu efeito; mover cálculo e prova da norma para apêndice. | Pode atenuar lags longos e enfraquecer sinal, mas isso não foi isolado como causa de ganho. |
| Jacobian: invariância | `sup|F|+b≤r` e limites intervalares AST → manter condição resumida para diferenciar ruído limitado/gaussiano; propagação dos limites no apêndice. | Explica o alcance da garantia. |
| Jacobian: exemplo numérico | q=1.25, safety 0.95, ganho 0.8 e contas → mover ao apêndice dos exemplos. | Demonstra funcionamento, não resultado final do modelo. |
| Jacobian: efeito no prior | Peso de lag longo ≈28.42 → manter a consequência qualitativa no corpo; cálculo exato no apêndice. | Relevante à distribuição, sem evidência causal isolada. |
| Shao–Wu: GMC | Desigualdade e hipóteses formais → manter uma relação de esquecimento sob inovações compartilhadas; teorema completo no apêndice A. | Diferencia a propriedade garantida sem exigir a prova no corpo. |
| Shao–Wu: saturação | Produto com tanh e tabela A/D → manter transformação simples; tabela de propagação no apêndice. | A saturação altera o sinal visto pelo modelo. |
| Shao–Wu: escala | Gain 0.8, safety 0.95, teto 0.76 → parâmetros efetivos em tabela do estudo; fórmula do multiplicador no apêndice. | Não confundir default e configuração de cada braço. |
| Shao–Wu: momento em zero | Norma L2 e exemplo 0.285 → demonstração no apêndice; hipótese de momento finito em prosa no corpo. | Não explica diretamente o ganho de forecasting. |
| Shao–Wu: inovações independentes | Convergência em distribuição e distância entre cópias → manter distinção conceitual; fórmulas no apêndice. | Não implica convergência de trajetórias ruidosas para uma constante. |
| Heaps: parameterização | Singular values, mapa PAC e raio espectral → manter uma condição de estabilidade e ideia da construção; mapa completo no apêndice A. | A família importa, a reconstrução não é aprendida pelo foundation model. |
| Heaps: parâmetros amostrados | Ordens 1–12, escala 0.45 e ruído 0.05 → tabela do estudo de estabilidade no apêndice C. | Não apresentar como receita geral do treinamento. |
| Heaps: covariância | Lyapunov, série infinita, residual e Cholesky → manter inicialização conjunta estacionária no corpo; solver e tolerâncias no apêndice. | Inicialização afeta o corpus; detalhes do solver são secundários. |
| Heaps: lags espaçados | 50 pares, 16/15/19 suportes e probabilidades 0.4/0.2/0.4 → manter classes e probabilidades se usadas no corpus; enumeração no apêndice. | Prior de lags é parte substantiva da diversidade. |
| Heaps: integração escalar | Limitação sem fonte externa, sweep 100/600 e raio 0.99991 → manter restrição escalar; retirar contagens de testes do argumento principal. | O Heaps treinado não é um VAR acoplado entre canais. |
| Comparação de garantias | Tabela de famílias e restrições → manter síntese curta, sem outra exposição das desigualdades. | Explica quais dinâmicas cada família exclui. |
| Inicialização: escolhas | Uniforme/estacionária e alternativas → manter políticas executadas; alternativas em trabalho futuro. | Não misturar proposta e condição dos dados treinados. |
| Inicialização: restrições | Box, momentos finitos e estacionariedade inicial → tabela qualitativa no corpo; condições técnicas no apêndice. | Garantias não são intercambiáveis. |
| Inicialização: comparação | Inovações compartilhadas e métricas cedo/tarde → manter lógica; protocolo detalhado no apêndice. | Comparação proposta não pode parecer ablação de pré-treinamento realizada. |

## Capítulo 5: treinamento, resultados e explicabilidade

| Seção / objeto | Estado atual → o que eu faria | Relação com a conclusão |
|---|---|---|
| Sistema híbrido | Fontes j, lags positivos e execução síncrona → manter recorrência multivariada e mistura KernelSynth/equações; tabela da configuração treinada. | Define os exemplos vistos pelo modelo. |
| Referências e supervisão | Suporte e vetor do teacher em prosa → trazer do protocolo a máscara, alvo normalizado e objetivo auxiliar. | Sem isso não fica definido o tratamento extra. |
| Fluxo de dados | Histórico/target e estudos A/B → manter lógica; dimensões 96/96 em uma tabela central. | Evita repetição sem perder definição da tarefa. |
| Estabilidade e throughput | Três tabelas de explosão, tempos e caudas → manter explosões e síntese de custo/variação; tabelas completas de caudas e tempos no apêndice. | Justifica viabilidade; não mede ganho de pré-treinamento. |
| Zero eventos / Wilson | Limite superior 0.077% → frase de que zero observado não prova probabilidade zero; intervalo definido na legenda/apêndice. | Não precisa de desenvolvimento estatístico no corpo. |
| Exposição e entrega | Horas, updates, exemplos, reuse e espera → manter tabelas no corpo, prosa só com contrastes importantes. | Centrais ao orçamento e diversidade. |
| Última validação sintética LMC | Loss/MSE/MAE em 64 exemplos → tabela no apêndice; manter tendência relevante ao overfitting. | Loss em distribuições distintas não compara transferência. |
| Previsão real: agregação | Média geométrica de MAE relativo → fórmula no corpo antes das tabelas, com baseline e denominador. | Define exatamente o resultado comparado. |
| MAE/WAPE por canal | Quatro tabelas brasileiras e checkpoints históricos → resumo por dataset no corpo; detalhamento e históricos no apêndice. | Evita duplicar duas métricas com mesma mudança relativa em origens comuns. |
| ETTh1/ETTh2/Weather | Tabela agregada e mudanças de erro → manter no corpo; período/grid/elegibilidade em tabela resumida, detalhes no apêndice. | Evidência direta de transferência. |
| Mais de seis canais | Índice zero do sétimo em diante e avaliação first-six → manter explícito no corpo e nas tabelas. | Parte da leitura de Weather depende dessa decisão exploratória. |
| Reutilização e overfitting | 204/137 janelas por trajetória, validação +12%/+4%, TimePFN ≈80 → tabela curta no corpo; curvas completas no apêndice. | Explicação alternativa à estrutura das equações, sem isolamento causal. |
| Contrastes pendentes | Quadro vazio de intervalos → retirar como resultado, manter a ausência nas limitações. | Não acrescenta evidência. |
| Diagnóstico da head/permutação | Losses, sigma, cobertura e nove ordens → manter cobertura e sensibilidade resumidas; tabela completa no apêndice. | Índice de canal muda junto da head. |
| Variantes do gerador/loss | Peso 345.6→34.56, Heaps 90%, ruído ×0.05 → tabela dos fatores por braço no corpo. | Define a intervenção e os controles. |
| Retrieval de skeleton | Top-1 6.9%/5.8% e banco de candidatos → manter valor, tarefa e tamanho do banco no corpo; subconjuntos no apêndice. | Ganho de previsão não equivale a identificação da equação. |
| Baixo ruído com tempo fixo | Updates, espera e cinco percentuais na prosa → tabela comparativa, destacando padrão e exceções no texto. | Resultado direto com custo do teacher incluído. |
| Embeddings e decoder | PCA5, BIC, cosines, 21/11/1 compactos e 91–97% vazios → manter limitação do decoder; métricas/controles completos no apêndice. | Diagnóstico auxiliar não deve dominar o argumento de transferência. |
| Curvas e cross-evaluation | Duas figuras de várias métricas → manter a figura necessária à conclusão; cross-evaluation detalhada no apêndice se apenas complementar. | Curvas em corpora distintos não são comparações pareadas. |
| Contraste baixo ruído vs LMC | Tabela base/controle/head → manter no corpo, com contraparte de tempo fixo organizada da mesma forma. | Central para distinguir gerador e configuração auxiliar. |
| Limites das comparações | Uma seed, sobreposição e escolhas retrospectivas → manter uma explicação consolidada. | Limita generalização e força da evidência. |
| Post-hoc: protocolo | 8 trajetórias, 6 janelas, contexto 128 e top-k → manter definição de hit/recall e agregação; contagens na legenda/protocolo. | Contribuição secundária, distinta do pré-treinamento. |
| Post-hoc: recuperação direta | Quatro cenários, gradiente e gradiente×input → manter tabela compacta e score; não expandir novamente derivadas básicas. | Resultado próprio de benchmark. |
| Post-hoc: mediação | Três equações, efeitos d e d+0.8b → manter sistema mínimo e conclusão; grade de parâmetros no apêndice. | Mostra por que suporte direto não mede efeito total. |
| Conclusões do capítulo 6 | Percentuais de previsão, custo e retrieval → manter só os que respondem às perguntas, identificando controle/orçamento. | Nenhum número ou fórmula nova na conclusão. |

## Apêndice A: literatura

Estas fórmulas são referências de desenho, não medições do nosso treinamento. Manter no apêndice não exige reproduzir toda a matemática de cada artigo.

| Seção | Estado atual → o que eu faria |
|---|---|
| SHAPformer | Máscaras, referências e métricas → manter a distinção estrutura/coalizão; reduzir cálculos reproduzidos. Não subir: não treinamos esta estratégia de coalizões. |
| Barić | Sistemas, coeficientes e scores → manter conjunto representativo e suporte; não subir coleção de cenários para o corpo. |
| MDA | Toy1/Toy2 e dinâmica caótica → conservar mecanismos que demonstram relevância; reduzir hiperparâmetros publicados sem função na comparação. |
| CrossScaleNet | Padrões e configuração sintética → conservar definição de relevância temporal e escalas; resultados publicados permanecem separados dos nossos. |
| DCITS | Recorrências e cálculos de recuperação → manter a regra de suporte/recuperação; reduzir aritmética e listas extensas de casos. |
| Síntese de ground truths | Referências de cada benchmark → síntese conceitual no corpo, fórmulas específicas aqui. |
| D’Ascoli | Amostragem de recorrências e scores → manter precedente expression-first e distribuição; no corpo a nossa recorrência, sem repetir notação do artigo. |
| HVAE | Decoder e eficiência → resumir a ideia aproveitada; fórmula do decoder só aqui se necessária à comparação, pois ele não foi treinado neste pipeline. |
| Controllable NSR | Hipóteses e fusão arquitetural → manter como contraste; reduzir detalhes de arquitetura não utilizados. Não subir. |
| ODEFormer | Campo, ruído, Jacobiano e fluxo → manter distinção contínuo/discreto; reduzir derivações de fluxo não usadas. Não subir. |
| KernelSynth/Chronos-2 | GP, kernels, média condicional e gradiente → definição compacta do prior pode subir; gradiente/média condicional continuam aqui ou saem se não avaliados. |
| TempoPFN/Toto | Famílias e equação OU → comparação de diversidade aqui, sem detalhes de todas as famílias não utilizadas. |
| TimePFN/LMC-Synth | Mistura linear e covariância → trazer `x_j(t)=Σ_r w_jr z_r(t)` para explicar o baseline no corpo; derivação da covariância e arquitetura TimePFN permanecem aqui. |
| SymTime/S²Generator | Mapa, ARMA, máscara e Jacobiano → manter contraste contemporâneo/defasado; reduzir referências quantitativas não executadas. Não subir. |
| Tran | Contração formal → resultado e hipóteses aqui, condição suficiente implementada resumida no corpo. |
| Laraba | Estado aumentado/invariância → desenvolvimento aqui, estado mínimo no corpo sem derivação duplicada. |
| Kawano | Contração estocástica → manter distinção do certificado adotado; não desenvolver uma garantia não implementada no corpo. |
| Diaconis | Mapas aleatórios e lei estacionária → teorema aqui; consequência sobre inicialização no corpo. |
| Shao–Wu | Teorema GMC → concentrar formulação completa aqui; não duplicar lista formal de hipóteses no corpo. |
| Heaps | Mapeamento PAC/reconstrução → conservar formalização aqui; ideia de coeficientes estáveis e histórico conjunto no corpo. |
| Síntese de estabilidade | Condições repetidas e estratégias → tabela de hipóteses/limites aqui; síntese curta no corpo, sem terceira demonstração. |

## Apêndice B: proposta e plano originais

| Seção | Estado atual → o que eu faria |
|---|---|
| Detailed rationale | Máscaras, variáveis ocultas e horizontes → manter proposta histórica distinguindo execução e futuro; não subir cenários não testados. |
| Formal comparison criteria | Distâncias de previsão, mecanismo e explicação → conservar apenas as usadas na comparação conceitual; corpo com MAE e score realmente calculados. Não sugerir execução dessas distâncias abstratas. |
| Formula sampler | Esqueletos e limites planejados → histórico reduzido; parâmetros finais têm precedência na tabela do corpo. |
| Series generation and dataset contract | Dimensões e inovações planejadas → detalhe histórico aqui; contrato executado no corpo. |
| Explanation ground truths | Gradientes/Shapley planejados → marcar como extensão, sem apresentar como resultado atual. |
| Model-independent evaluation layer | Interfaces e métricas abstratas → manter desenho da biblioteca, reduzir fórmulas genéricas redundantes. |
| Validation gates | Metas/contagens técnicas → retirar do argumento científico; histórico apenas se necessário. |
| Weekly plan e finalidade da biblioteca | Datas e volumes de entrega → manter como cronograma histórico ou retirar da versão científica. Não explica desempenho final. |

## Apêndice C: protocolos

| Seção | Estado atual → o que eu faria |
|---|---|
| Aproximação AR | Ordens e seleção best-of-grid → grade aqui; NMSE e ressalva de seleção no próprio teste no corpo. |
| Estabilidade de quatro famílias | 5,000 mecanismos, horizontes e ruído → tabela completa aqui; amostra e critérios de leitura dos percentuais no corpo. |
| Timing/repetições | Cinco repetições, threads e hardware → detalhe aqui; comparabilidade e dispersão resumidas no corpo. |
| Patches | 16 passos, contexto 96, 13→193 tokens e custo ×12.5 → trazer escolha de patch e razão de custo ao corpo; ensaio alternativo aqui. |
| Índice de canal | 0–5, equivariância e inidentificabilidade → argumento curto e regra de inserção no corpo; raciocínio de softmax/residual/probes aqui. |
| Braços com índice | Head e índice juntos → tabela de componentes por braço no corpo. É central para interpretar o contraste. |
| Backbone e tarefa | Canais6, contexto96, horizonte96, batch16 e shapes → tabela compacta no corpo; contabilidade dos tensores aqui. |
| Seleção da mistura | p=0.25/0.50 e critério agregado → escolha/critério/comparação curta no corpo; construção detalhada aqui. |
| Study A | 445,433 updates e partição 346,996/98,437, descartes 9/8 → total no corpo; derivação dos totais aqui. |
| Study B | 10h e split 0.7790082908091677 → orçamento e regra de tempo no corpo; ≈77.9% quando necessário à leitura, valor exato aqui. Resumir scheduler no corpo, pois também controla a comparação. |
| Auxiliary equation head | Targets, máscaras, escala e losses → trazer objetivo e termos essenciais ao corpo; floor1e−5, codec e limites do decoder aqui. |
| Contrasts and uncertainty | A/B, seed e blocos → contrastes e limitação de uma seed no corpo; procedimento de blocos aqui, sem fingir intervalos já calculados. |
| Real tasks | 2019, grid24h, 80% observação e histórico DLinear → tabela de avaliação no corpo; fallback de missing aqui. |
| Metrics | MAE/WAPE e média geométrica → fórmulas usadas sobem para antes dos resultados; política de zero e inferência detalhada aqui. |
| Multivariate generation | Recorrência, peso3:1, topologias e tratamentos → recorrência/configuração executada no corpo; alternativas aqui. |
| Parameters of Mechanism Examples | Box, gains, safety, ruído e matching Heaps → manter aqui; notação curta nas legendas. São números ilustrativos, não fatores com efeito isolado no modelo. |

## Apêndice D: seleção preliminar

| Objeto | Estado atual → o que eu faria |
|---|---|
| Tabela p25/p50 | Cinco datasets e agregado 0.9987/0.9892 → trazer tabela curta para escolha da mistura no corpo, explicando ganho ≈0.95% e seleção retrospectiva. |
| WAPE por canal | Tabela detalhada e exceção solar → manter aqui; corpo com resultado agregado e exceção relevante, sem repetir MAE/WAPE. |
| Score de seleção | Média geométrica entre canais e depois datasets → explicitar no corpo a diferença entre agregação usada para escolher a mistura e contrastes reportados por dataset. |

## Apêndice E: desempenho de geração

| Objeto | Estado atual → o que eu faria |
|---|---|
| Profiling | 70% AST/5% KernelSynth e custo de threads → manter aqui; corpo explica apenas gargalo de execução/entrega relevante à comparação. |
| Otimizações | Tabela compilação/threads e speedups → manter completa aqui; se a conclusão discutir custo, resumo operacional no corpo com ressalva de medida exploratória. Não atribuir ganho de forecast sem contraste. |
| BLAS | 16% dos valores diferentes, até 5% relativo em oito batches → manter nuance de versão dos corpora aqui; não confundir com ruído de inovação ou ablação. |
| Mistura híbrida: custo | p0/25/50/75 e tempo/batch → piloto aqui; não subir como throughput dos braços finais, pois versão e carga diferem. |
| Topologias AST: custo | 0.170–0.192s/batch e 1–3 operadores → piloto aqui ou reduzido; não comparar diretamente com treinamento de 1–6 operadores. |

## Conjunto mínimo de fórmulas para o corpo

- Recorrência multivariada com inovação e fontes/lags.
- Mistura linear LMC-Synth que define o baseline.
- Um binding e uma interação não linear ilustrativos.
- Condições compactas necessárias para distinguir garantias das famílias; derivações nos apêndices.
- Objetivo de treinamento e termos auxiliares, conferidos contra o código antes de redação.
- MAE e razão agregada por dataset; WAPE se permanecer discutida no corpo.
- Suporte direto e score top-k da contribuição secundária de explicabilidade.
- Sistema mínimo de mediação, se mantida a discussão de efeito direto/total.

## Ordem de aplicação

1. Consolidar tarefa, corpus, arquitetura e objetivo no corpo.
2. Definir métricas/contrastes antes de resultados.
3. Trazer escolha de mistura e fatores de cada braço dos apêndices.
4. Levar demonstrações, enumerações e exemplos extensos para os apêndices.
5. Reduzir tabelas redundantes e retirar quadros vazios.
6. Conferir cada parâmetro com seu experimento antes de consolidar.

Em toda chamada ao apêndice: apresentar a ideia, explicar sua consequência, e só então encaminhar aos parâmetros e nuances. Não começar anunciando o apêndice.

## Limites da avaliação

Esta é uma recomendação editorial do manuscrito, não uma nova validação dos resultados. Valores citados identificam os objetos avaliados. A influência causal de um fator no treinamento só deve ser afirmada quando um contraste a sustenta. Detalhes científicos das fontes devem continuar vinculados à bibliografia e às notas revisadas do projeto. Nenhuma mudança recomendada foi aplicada ao relatório.
