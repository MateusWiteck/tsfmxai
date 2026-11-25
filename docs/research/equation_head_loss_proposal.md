# Proposta: novo peso da perda da equation head

Status: proposta, 2026-11-25. Nada aqui foi implementado ou treinado.

## 1. O que muda

Uma única mudança em relação aos braços "Ours + equation head" já executados
nos Estudos A e B: o **peso do termo do esqueleto** na perda total deixa de
ser 1,0 constante e passa a variar ao longo do treino.

L = L_prev + w(τ) · L_sk + 1,0 · L_σ

```
w(τ) = 345,6                                              se τ ≤ 0,15
w(τ) = 34,56 + 155,52 · (1 + cos(π · (τ − 0,15) / 0,35))  se 0,15 < τ ≤ 0,5
w(τ) = 34,56                                              se τ > 0,5
```

- τ é a fração do treino: do relógio de 10 h no Estudo B, dos 445.433
  updates no Estudo A.
- L_sk é a perda do esqueleto de hoje (MSE médio por coordenada entre o
  embedding previsto e a raiz do teacher, ambos normalizados, alvo sem
  centrar), e L_σ é a perda de σ de hoje (smooth L1 em log σ). Nenhuma das duas
  muda de forma.

Todo o resto é idêntico aos braços com cabeça já executados: arquitetura
(Chronos-2 com índice de canal de 6 posições, pooling por atenção, saídas de
esqueleto e σ), teacher congelado (revisão HF `9875bc3`, encoder
`6fc52c2d…`), configuração `prior_baseline_frozen_head.json`, gerador, seed
2021, máquina, orçamento, taxa de aprendizado, validação e avaliação em
dados reais.

Os novos braços **substituem "Ours + equation head"** nas tabelas e nos
slides. Os braços com peso 1 continuam registrados como a primeira versão
da cabeça (seção 6).

## 2. Por que mudar

Evidências das runs com cabeça já executadas (validação sintética do próprio
gerador; nenhum erro em dados reais entrou nesta decisão):

- **O termo do esqueleto quase não chega ao backbone.** Na última validação,
  a perda de previsão vale ~7,0 e a do esqueleto 0,0087: uma razão de ~800.
  A perda do esqueleto é um MSE médio sobre 96 coordenadas de vetores
  unitários, igual a (1 − cos)/48; sem aprendizado ela vale 2/96 ≈ 0,0208, e
  mesmo um acerto perfeito mudaria a perda total em ~0,3%. Os parâmetros da
  própria cabeça aprendem (o Adam compensa a escala), mas o backbone recebe
  ~99,5% do gradiente da previsão.
- **A cabeça aprende pouco do esqueleto.** A perda final equivale a cosseno
  médio ≈ 0,58 com o alvo. Na escolha entre AR(1) e AR(1,4), ela escolheu
  sempre o segundo.
- **A previsão não muda.** A cabeça empata com o braço sem cabeça, de −1,6%
  a +1,4% nos cinco datasets, nos dois estudos.
- **A cabeça de σ já aprende com peso 1**: R² em log σ de 0,84–0,91.

A pergunta do braço com cabeça é se aprender a equação ajuda a prever. Com
peso 1, o backbone mal recebe esse sinal, então o braço atual mede pouco
mais que uma cabeça passiva.

## 3. Decisões e justificativas

| Decisão | Por quê |
|---|---|
| Mudar só o peso do esqueleto | É o termo que não chega ao backbone. O σ já aprende com peso 1, e mais peso nos canais quase ruído (onde o R² do σ é ≈ 0) só empurraria o modelo a ajustar ruído. |
| Manter a forma da perda (MSE) | 1 − cos é o mesmo objetivo multiplicado por 48; o efeito se obtém pelo peso, sem mexer no código da perda, e as perdas registradas continuam comparáveis às das runs anteriores. |
| Manter o alvo sem centrar | Centrar muda o que a cabeça aprende, e não só quanto ela pesa. Fazer as duas coisas juntas misturaria dois efeitos. Fica para depois. |
| w(0) = 345,6 | = c_prev / c_sk = 7,2 / 0,0208. Faz o termo do esqueleto, sem aprendizado, valer tanto quanto a perda de previsão. c_prev = 7,2 é a perda de previsão de validação na segunda metade do estágio independente das duas runs com cabeça (7,26 → 7,10 no A; 7,37 → 7,14 no B); c_sk = 2/96 é o MSE do esqueleto sem aprendizado. |
| Peso fixo por τ, e não média móvel | Com média móvel, o peso cresceria à medida que a perda cai, e o termo dominaria justamente quando já não tem o que aprender. |
| w alto até τ = 0,15 | Nas runs anteriores, o esqueleto chega a 10% do valor final aos 21–26% do estágio independente, ou seja, 16–20% do treino. O peso fica alto durante essa janela. |
| Descida em cosseno até 34,56 em τ = 0,5 | Aos 50% do treino, previsão e σ já estabilizaram nas runs anteriores. O desfecho do estudo é a previsão, então o peso cai depois que a estrutura teve sua janela. |
| Patamar de 34,56, e não 0 | A cabeça é o produto de explicabilidade e precisa continuar treinada no fim. Nas condições observadas, o termo do esqueleto fica em ~4% da perda total, contra ~0,1% hoje. |

Ordem de grandeza de cada termo com as perdas das runs anteriores (no treino
novo elas vão diferir, porque o esqueleto passa a influenciar o backbone):

| Momento | L_prev | w · L_sk | L_σ |
|---|---|---|---|
| Início (cabeça ao acaso) | ~11 | ≈ 7,2 | ≈ 0,1 |
| τ ≈ 0,01 (L_sk ≈ 0,0113 nas runs anteriores) | ~11 | ≈ 3,9 | ≈ 0,09 |
| Fim (L_sk ≈ 0,0087, w = 34,56) | ~7 | ≈ 0,30 | ≈ 0,02 |

## 4. Verificação antes de treinar: feita, aprovada

Regra: com acerto top-1 ≥ 0,5, o alvo distingue esqueletos e os treinos
seguem; abaixo disso, aumentar o peso só empurraria o backbone para a
direção média dos alvos.

Executada em 2026-11-25, em CPU local, com o teacher congelado (encoder
`6fc52c2d…`) e o amostrador do gerador na configuração dos braços com cabeça
(`scripts/check_teacher_skeleton_retrieval.py`, sementes 0 e 2026). Para
5.000 esqueletos canônicos distintos, cada equação foi codificada como
gerada e com cada coeficiente multiplicado por um fator independente em
[0,5; 1,5]; a raiz perturbada procura, por cosseno, a raiz original entre
todas.

| | Raiz crua (alvo do treino) | Centrada (só informação) |
|---|---|---|
| Acerto top-1 | **1,000** | 1,000 |
| Cosseno, mesmo esqueleto (mediana) | 1,000 | 1,000 |
| Cosseno entre esqueletos diferentes, mediana | **0,11** | −0,01 |
| Cosseno entre esqueletos diferentes, percentil 95 | 0,51 | 0,44 |

O acerto é 1,000 em todos os tratamentos (Shao–Wu 3.758, Jacobian 961, Heaps
281) e faixas de operadores. **A raiz distingue esqueletos e quase não
depende dos coeficientes.** O cosseno 0,91 entre AR(1) e AR(1,4) visto no
notebook 10 era um par atípico, e não uma propriedade do alvo; a premissa de
um cone estreito não se sustenta. Com cosseno ~0,58, a cabeça de peso 1 está
aprendendo mal um alvo bom, que é o cenário em que aumentar o peso faz
sentido.

## 5. Treinos

| Run | Máquina | Dados | Duração |
|---|---|---|---|
| Estudo A, cabeça com w(τ) | VM02 | **reaproveita o corpus do A-own+H** (48 GB, já com os alvos do teacher, na VM02); o runner só compara os campos que definem o corpus, e o peso é argumento do treino | ~12,8 h, sem preparação |
| Estudo B, cabeça com w(τ) | VM03, sozinha na GPU, cache frio | gerados durante o treino, como no B-own + cabeça | 10 h |

As duas podem rodar em paralelo, uma em cada VM. A avaliação segue a dos
braços anteriores: 2019, ETTh1/ETTh2/Weather (completo, com índice zero a
partir do 7º canal, e só com os 6 primeiros canais) e sensibilidade à ordem
dos canais.

Diagnósticos sintéticos a registrar, além dos que já existem: o cosseno
médio entre o embedding previsto e o alvo, e a escolha entre AR(1) e AR(1,4)
do notebook 10, para comparar com a cabeça de peso 1.

## 6. O que acontece com os resultados atuais

- Os braços com peso 1 (A-own+H e B-own+H) **não são apagados**: registros,
  modelos no Hugging Face e números ficam como estão, identificados como a
  primeira versão da cabeça.
- Nas tabelas e nos slides, a linha "Ours + equation head" passa a mostrar os
  braços novos. A versão com peso 1 vai para uma nota ou linha secundária.
- O texto do relatório registra que o braço com cabeça foi redefinido
  **depois** de observar, nos diagnósticos sintéticos, que o termo do
  esqueleto pesava ~0,1% da perda. Por isso os contrastes da cabeça nova são
  **exploratórios**, ainda que nenhum erro em dados reais tenha entrado na
  decisão.

## 7. O que precisa ser implementado

- No runner: o peso do esqueleto como função de τ (hoje é a constante
  `embedding_weight`), com τ pelo relógio no Estudo B e pelos updates no
  Estudo A, e o valor de w registrado na telemetria e na validação.
- Uma configuração nova, sem alterar `prior_baseline_frozen_head.json`; o
  cronograma fica gravado na assinatura do run.
- Testes em `tests/` para w(τ) (valores nos pontos 0, 0,15, 0,5 e 1, e
  continuidade).
- Lançadores derivados dos usados no A-own+H e no B-own+H.

## 8. Riscos

- **w alto no início pode atrasar a previsão.** Com o peso caindo até τ = 0,5
  e a segunda metade com o esqueleto em ~4% da perda, o efeito líquido sobre a
  previsão é justamente o que o contraste mede.
- **O peso pode não bastar.** A verificação da seção 4 mostra que o alvo
  distingue esqueletos; se, mesmo com o novo peso, o cosseno da cabeça com o
  alvo continuar perto de 0,58, o limite está na capacidade da cabeça ou no
  que o backbone representa, e não no alvo.
- **Uma seed por braço.** Diferenças de ~1–2% ficam dentro do que outra seed
  poderia mudar.
- **Disco da VM02:** 20 GB livres com o corpus de 48 GB guardado; a run
  precisa de espaço para checkpoints (~3 GB).
