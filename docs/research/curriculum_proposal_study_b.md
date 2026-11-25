# Proposta: currículo de aprendizado no Estudo B

Status: **adiada para trabalho futuro** (2026-11-25). Nada aqui foi
implementado ou treinado. A mudança de peso da cabeça descrita na seção 4.4
segue antes, sozinha, em
[`equation_head_loss_proposal.md`](equation_head_loss_proposal.md); o
currículo por sinal/ruído e a calibração da seção 5 ficam registrados aqui
para quando o currículo for retomado. Os parâmetros marcados como
**calibrados na Etapa 0** só são fixados depois das medições da seção 5, e
antes de qualquer treino.

Este documento lista só o que muda em relação ao Estudo B já executado.
Todo o resto (máquina, orçamento de 10 h, cache frio, Chronos-2 aleatório,
seed, janela, gerador, taxa de aprendizado, arquitetura da cabeça, funções de
perda, teacher, validação e avaliação em dados reais) segue o B-own e o
B-own + cabeça.

## 1. Resumo

Os braços do Estudo B já executados mostraram três coisas que mudam o
desenho do currículo:

1. **A maior parte das séries do nosso gerador é quase ruído.** Em cerca de
   70% dos canais AST, o ruído do passo seguinte responde por mais de 64% da
   variância da série. A dificuldade dos dados está na relação sinal/ruído, e
   não, até onde sabemos, no número de operadores da equação.
2. **A perda do esqueleto quase não influencia o backbone.** Com peso 1, ela
   é ~800 vezes menor que a perda de previsão.
3. **A cabeça de σ já aprende** com o peso atual.

A proposta muda duas coisas ao longo do treino: a **mistura de dificuldade
dos sistemas vistos** (sinal/ruído e, se a calibração justificar,
complexidade) e o **peso da perda do esqueleto**.

## 2. O que muda

| Item | Estudo B atual | Proposta |
|---|---|---|
| Eixo de dificuldade | número máximo de operadores AST: 2, 4, 6 | relação sinal/ruído do sistema; operadores só como eixo secundário (seção 4.1) |
| Onde o currículo atua | dentro de cada fase do otimizador, nas duas fases | uma única rampa nos primeiros 50% do relógio (seção 4.3) |
| Ordem | estratos em ordem fixa, do fácil ao difícil | mistura inclinada para o fácil que volta suavemente à natural (seção 4.2) |
| Mistura total de dificuldade | igual à do controle, só a ordem muda | levemente inclinada para o fácil na primeira metade, limitada pela vazão; registrada (seção 4.2) |
| Controle do currículo | braço pareado com os estratos intercalados | o B-own já executado (seção 6) |
| Peso do esqueleto | 1,0, constante | w(τ) = 345,6 até 15% do relógio, descendo em cosseno até 34,56 aos 50%, constante depois (seção 4.4) |
| Braços | own + curriculum; own + head + curriculum | own + currículo; own + cabeça balanceada + currículo; **novo**: own + cabeça balanceada sem currículo (seção 6) |

"Cabeça balanceada" é a mesma cabeça do B-own + cabeça, com a mesma perda,
treinada com o peso w(τ) no termo do esqueleto.

## 3. Evidências que motivam a proposta

Todas vêm dos braços já executados e de suas validações sintéticas. Nenhum
parâmetro foi escolhido olhando erro em dados reais.

### 3.1 Relação sinal/ruído do gerador

Para cada canal AST, r = σ da inovação ÷ desvio padrão da série. Nos ~195
canais com alvo de cada estágio da validação do A-own+H:

| Medida | Mediana | r > 0,8 | r ≤ 0,5 |
|---|---|---|---|
| σ ÷ dp do contexto (96 passos) | 0,93–0,95 | 66–72% | 14–20% |
| σ ÷ dp da janela (192 passos) | 0,96 | 70–73% | 12–18% |
| resíduo de um AR(16) ajustado ÷ dp (sem usar o gerador) | 0,93 | 71–76% | 9–13% |

As três medidas concordam (correlação 0,88–0,92 entre a primeira e a
terceira). Com r = 0,93, o ruído responde por 87% da variância. A amplitude do
ruído sorteada é pequena (0,01 a 0,1), então o r alto vem de dinâmica fraca
(coeficientes pequenos, contração do Jacobian, saturação do tanh), e não de
ruído grande.

### 3.2 Escala das perdas

Na última validação das duas runs com cabeça:

| Termo | A + cabeça | B + cabeça | Razão previsão / termo |
|---|---|---|---|
| Previsão | 6,99 | 7,04 | 1 |
| Esqueleto | 0,0087 | 0,0088 | ~800 |
| log σ | 0,0228 | 0,0278 | ~250–300 |

A perda do esqueleto é um MSE médio sobre 96 coordenadas de vetores
unitários: MSE = (1 − cos)/48. Seu valor sem aprendizado (cosseno ≈ 0) é
2/96 ≈ 0,0208, e mesmo um acerto perfeito mudaria a perda total em ~0,3%. Os
parâmetros da própria cabeça aprendem (o Adam compensa a escala), mas o
backbone recebe ~99,5% do gradiente da previsão.

### 3.3 O que a cabeça aprendeu

- **Esqueleto:** perda 0,0087 equivale a cosseno médio ≈ 0,58 com o alvo. Na
  escolha entre AR(1) e AR(1,4), a cabeça escolheu sempre o segundo.
- **σ:** R² em log σ de 0,84–0,91 e erro relativo mediano de ~6%.
- **Previsão:** a cabeça empata com o braço sem cabeça (de −1,6% a +1,4% nos
  cinco datasets) nos Estudos A e B.

### 3.4 Quando cada perda estabiliza

Fração do estágio independente em que cada termo chega a 10% do seu valor
final:

| Termo | A + cabeça | B + cabeça |
|---|---|---|
| Esqueleto | 21% | 26% |
| MAE de previsão | 32% | 36% |
| log σ | 41% | 66% |

O estágio independente ocupa 77,9% do relógio, então esses pontos caem entre
16% e 51% do relógio total.

### 3.5 Vazão na VM03

- Geração com p = 0,5: 31,0 batches/s com 16 workers (benchmark de vazão).
  Com os 12 workers do Estudo B, supondo escala linear, ≈ 23 batches/s
  ≈ 370 sistemas/s.
- Consumo do treino: 9,2 updates/s no B-own e 8,5 no B-own + cabeça, ou seja,
  ~147 e ~136 sistemas/s.
- Folga: ~2,5×.

## 4. Decisões e justificativas

### 4.1 Eixo de dificuldade: sinal/ruído

**Decisão.** A dificuldade de um sistema é dada pelo seu escore s = r̄, a
média de r sobre seus canais AST. O número de operadores entra como eixo
secundário somente se a Etapa 0 mostrar que ele carrega informação própria
(regra na seção 5.1). Sistemas sem canal AST (1/64 dos sistemas) vão para o
estrato do meio.

**Por quê.**
- O que torna a equação visível nos dados é a parte da variância que ela
  explica (3.1). Uma equação de seis operadores com dinâmica forte é mais
  fácil de aprender que uma de dois operadores quase ruído.
- O gerador conhece σ e a série, então r sai exato e sem custo extra.
- Não há, nos treinos que vimos, evidência de que o número de operadores
  afete o aprendizado.

**Por que não reduzir a amplitude do ruído.** Num sistema linear,
multiplicar o ruído por k multiplica a série inteira por k, e r não muda. Só
os termos tanh quebram essa invariância. Por isso o currículo seleciona
sistemas pelo r medido.

**Por que não inclinar o gerador** (por exemplo, sortear coeficientes
maiores no início). Isso mudaria o tipo de mecanismo que o modelo vê, e não
só a ordem.

### 4.2 Estratos e mistura ao longo do tempo

**Decisão.**
- Três estratos por tercis de s na distribuição natural: fácil, médio,
  difícil. Os pontos de corte saem da Etapa 0.
- Seja τ ∈ [0, 1] a fração do relógio de 10 h. A fração de sistemas de cada
  estrato consumida no tempo τ é:

  | τ | Fácil | Médio | Difícil |
  |---|---|---|---|
  | 0 | 0,60 | 0,30 | 0,10 |
  | 0,5 em diante | 1/3 | 1/3 | 1/3 (natural) |

  com interpolação linear entre τ = 0 e τ = 0,5.
- Implementação: os workers geram sistemas naturais, calculam s e os
  colocam em três filas limitadas (por exemplo 20.000 sistemas cada, ~140 MB).
  O treino sorteia o estrato de cada sistema segundo a tabela e retira da fila
  correspondente. Excedentes são descartados e contados.

**Por quê.**
- **Tercis, e não quintis:** a maior fração possível de um estrato é
  ≈ folga × frequência natural = 2,5 × 1/3 ≈ 0,83. Com quintis, o fácil
  chegaria a no máximo 0,5.
- **0,60 no início, e não 1,0:** deixa margem sobre o limite de 0,83 para o
  custo do teacher e variações de vazão, e mantém exemplos difíceis desde o
  começo.
- **Mistura suave, e não estratos em sequência:** uma sequência pura exigiria
  ~100% de sistemas fáceis no início; o fácil sai a no máximo ~123
  sistemas/s, abaixo do consumo de ~147/s.
- **Consequência registrada:** a primeira metade consome mais sistemas
  fáceis que a natural (em média ~47% contra 33%). As contagens por estrato
  são registradas e entram no resultado do pipeline completo.

### 4.3 Uma rampa só, terminando na metade do relógio

**Decisão.** O currículo atua de τ = 0 a τ = 0,5. Depois disso, os dados são
exatamente os do B-own.

**Por quê.**
- No nosso gerador, as duas fases do otimizador usam a mesma distribuição
  de dados; só a taxa de aprendizado muda. Repetir o currículo na segunda fase
  não teria motivo nos dados.
- Aos 50% do relógio (≈ 64% do estágio independente), as três perdas já
  passaram do ponto em que chegam a 10% do valor final, exceto o σ do B, que
  chega lá aos 66% do estágio (3.4).
- Terminar na distribuição natural evita que o modelo termine ajustado a uma
  distribuição mais fácil que a da avaliação, e deixa a última metade igual à
  do controle.

### 4.4 Peso do esqueleto ao longo do treino

**Decisão.**

L = L_prev + w(τ) · L_sk + 1,0 · L_σ

```
w(τ) = 345,6                                              se τ ≤ 0,15
w(τ) = 34,56 + 155,52 · (1 + cos(π · (τ − 0,15) / 0,35))  se 0,15 < τ ≤ 0,5
w(τ) = 34,56                                              se τ > 0,5
```

w(0) = c_prev / c_sk = 7,2 / (2/96) = 345,6, com:

| Constante | Valor | Origem |
|---|---|---|
| c_prev | 7,2 | perda de previsão de validação na segunda metade do estágio independente das duas runs com cabeça (7,26 → 7,10 no A; 7,37 → 7,14 no B) |
| c_sk | 2/96 ≈ 0,0208 | MSE do esqueleto sem aprendizado (cosseno ≈ 0) |

Ordem de grandeza de cada termo, usando as perdas das runs anteriores (no
treino novo elas vão diferir, porque o esqueleto passa a influenciar o
backbone):

| Momento | L_prev | w · L_sk | L_σ |
|---|---|---|---|
| Início (cabeça ao acaso) | ~11 | ≈ 7,2 | ≈ 0,1 |
| Update 2.500 (L_sk ≈ 0,0113 nas runs anteriores) | ~11 | ≈ 3,9 | ≈ 0,09 |
| Fim (L_sk ≈ 0,0087, w = 34,56) | ~7 | ≈ 0,30 (~4% do total) | ≈ 0,02 |

**Por quê.**
- **Igualar a ordem de grandeza só no esqueleto:** é o termo que não
  influencia o backbone (3.2). Com w(0) = 345,6, ele vale tanto quanto a
  perda de previsão enquanto ainda não aprendeu. O σ já aprende com peso 1
  (3.3); mais peso nos canais quase ruído só empurraria o modelo a ajustar
  ruído.
- **Constante fixa, e não média móvel:** com média móvel, o peso cresceria à
  medida que a perda cai, e o termo passaria a dominar justamente quando já
  não tem o que aprender.
- **w alto até 15% do relógio:** o esqueleto chega perto do valor final entre
  16% e 20% do relógio (3.4). O peso fica alto durante essa janela, que
  coincide com a parte mais inclinada para o fácil do currículo.
- **Descida até 10% do valor inicial, e não até 0:** o desfecho do estudo é a
  previsão, então o peso cai; mas a cabeça é o produto de explicabilidade e
  precisa continuar treinada no fim. Com w = 34,56, o termo do esqueleto fica
  em ~4% da perda total nas condições observadas, contra ~0,1% hoje.
- **Mesma rampa do currículo (até τ = 0,5):** estrutura é aprendida quando
  os dados a mostram melhor; depois, previsão e dados naturais dominam.
- **Correção (2026-11-25):** a verificação de
  `equation_head_loss_proposal.md`, seção 4, mostrou que a raiz do teacher
  distingue esqueletos (acerto top-1 1,000; cosseno mediano 0,11 entre
  esqueletos diferentes). A frase seguinte, escrita antes, não se sustenta:
  ~~o alvo do esqueleto fica num cone estreito (cosseno
  0,91 entre AR(1) e AR(1,4)), e prever a direção média já rende boa parte da
  recompensa. O novo peso aumenta a influência do termo sobre o backbone, mas
  não muda esse limite.~~

## 5. Etapa 0: medições de calibração (antes de qualquer treino)

Nenhuma delas usa dados reais nem treina o Chronos-2. Tempo estimado: menos
de uma hora de CPU local.

### 5.1 Distribuição de sinal/ruído do gerador

- Amostra de 100.000 sistemas do gerador natural (configuração do B-own).
- Para cada canal AST: r. Para cada sistema: s = r̄ e o número de operadores.
- Saídas: tercis de s; distribuição de r por tratamento (Shao–Wu, Jacobian,
  Heaps) e por número de operadores; taxa de geração por estrato.
- **Regra para o eixo secundário:** se a correlação de Spearman entre s e o
  número de operadores tiver |ρ| ≥ 0,3, o número de operadores é redundante e
  fica de fora; se |ρ| < 0,3, o escore passa a 0,75 · posto(s) + 0,25 ·
  posto(operadores), e os tercis são refeitos sobre ele.
- **Regra de viabilidade:** se a maior fração do estrato fácil sustentável
  pela vazão medida, com 20% de margem, for menor que 0,60, o ponto inicial da
  tabela 4.2 desce até esse valor.

### 5.2 O alvo do teacher distingue esqueletos?

- 5.000 esqueletos distintos do gerador, cada um com dois sorteios
  independentes de coeficientes. A raiz de um sorteio procura, por cosseno,
  o mesmo esqueleto entre as raízes do outro sorteio.
- **Regra:** se o acerto top-1 for menor que 0,5, o alvo do esqueleto não é
  discriminativo, e aumentar o peso não tem o que amplificar. Nesse caso, a
  cabeça balanceada não é treinada e a decisão é revista antes de qualquer
  run.

## 6. Braços e contrastes

Novos braços, todos na VM03, em sequência, nas mesmas condições do B-own:

| Braço | Currículo (4.1–4.3) | Cabeça | Peso do esqueleto |
|---|---|---|---|
| B-own + currículo | sim | não | – |
| B-own + cabeça balanceada | não | sim | w(τ) (4.4) |
| B-own + cabeça balanceada + currículo | sim | sim | w(τ) (4.4) |

Referências já executadas: B-LMC, B-own (controle do currículo e da cabeça
balanceada) e B-own + cabeça (peso 1).

| Contraste | Pergunta |
|---|---|
| own + currículo ÷ own | ordenar por sinal/ruído ajuda a previsão? |
| own + cabeça balanceada ÷ own | uma cabeça que influencia o backbone ajuda a previsão? |
| own + cabeça balanceada + currículo ÷ own + cabeça balanceada | o currículo ajuda quando há cabeça? |
| diferença das diferenças | currículo e cabeça interagem? |
| own + cabeça balanceada ÷ own + cabeça | descritivo: o efeito só do peso |

Os novos contrastes são **secundários e exploratórios**, porque este desenho
foi feito depois de ver os resultados dos braços anteriores. Os parâmetros
usaram só diagnósticos sintéticos e medidas do gerador; os erros em dados
reais dos braços anteriores não entraram em nenhuma decisão.

**Por que um braço a mais.** Sem a cabeça balanceada sem currículo, não daria
para separar o efeito do novo peso do efeito da ordem dos dados.

## 7. O que precisa ser implementado

- No gerador: devolver r por canal (σ e série já existem).
- No dataset online: as três filas por estrato, o sorteio pela tabela de
  mistura indexada por τ e a contagem de sistemas consumidos e descartados por
  estrato.
- No treino: o peso w(τ) do esqueleto, registrado na telemetria.
- Configurações novas, sem alterar as congeladas:
  `configs/experiments/prior_baseline_curriculum_*.json`.
- Testes em `tests/` para o cálculo de r, a mistura por τ e w(τ).

## 8. Riscos

- **A vazão pode não sustentar a rampa** com o teacher no processo
  principal. A regra de viabilidade (5.1) reduz a inclinação inicial antes do
  treino, e a espera por dados é registrada.
- **w alto no início pode atrasar a previsão.** A rampa termina em τ = 0,5, e
  a segunda metade fica igual à do controle; o efeito sobre a previsão é
  justamente o que o contraste mede.
- **Uma seed por braço.** Diferenças de ~1–2% ficam dentro do que outra seed
  poderia mudar; os intervalos pareados por blocos temporais ainda precisam
  ser calculados.
- **Amostra pequena nas evidências de 3.1 e 3.3** (~195 canais por estágio).
  A Etapa 0 mede r numa amostra de 100.000 sistemas antes de fixar qualquer
  limiar.

## 9. Custo

- Etapa 0: < 1 h de CPU local.
- Implementação e testes: a estimar.
- Treinos: três runs de 10 h na VM03, em sequência (30 h), mais a avaliação
  local em CPU de cada uma.
