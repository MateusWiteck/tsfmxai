# Estudo B: equation head com peso balanceado do esqueleto

## Pergunta e hipótese

Este braço repete o "nosso + cabeça" do Estudo B
([`prior_own_head_study_b_20261125.md`](prior_own_head_study_b_20261125.md)),
com 10 h de máquina e dados gerados durante o treino. Só uma coisa muda: o
peso do termo do esqueleto na perda segue o cronograma balanceado de
[`docs/research/equation_head_loss_proposal.md`](../../../docs/research/equation_head_loss_proposal.md).
O peso fica em 345,6 até τ = 0,15, decai em cosseno até 34,56 em τ = 0,5 e
fica em 34,56 até o fim; aqui τ = relógio ativo / 10 h. A pergunta e a
hipótese são as mesmas do braço do Estudo A
([`prior_own_head_balanced_study_a_20261126.md`](../offline_experiments/prior_own_head_balanced_study_a_20261126.md)).
O braço foi redefinido depois de diagnósticos sintéticos, por isso os
contrastes são **exploratórios**.

## Configuração e proveniência

- **Configuração:** [`configs/experiments/prior_baseline_frozen_head.json`](../../../configs/experiments/prior_baseline_frozen_head.json), SHA-256 `35cc4edb3f139422893e3e9a2b8726ed95041085e644e290f697733777a495cf`.
- **Treino:** braço `own`, estudo `time`, `--equation-head --embedding-schedule balanced`. Seed 2021, batch 16, contexto 96, horizonte 96.
- **Teacher:** o mesmo release dos outros braços com cabeça (encoder `6fc52c2d…`, revisão HF `9875bc3`).
- **Código:** `tsfmxai` commit `4643dddf911a5dfef7676183d54f9bdad5b37d31`, sem arquivos rastreados modificados. Chronos `10afa9eb…`, TimePFN `e11d5c29…`.
- **Máquina:** VM03, RTX 4070 (driver 560.35.03), i5-13400F, Python 3.11.18.
- **Primeira tentativa, descartada:** começou em 2026-11-26 02:00Z e dividiu a GPU a noite toda com o processo de outro usuário (`flexiblePruningCKAValues.py`, ~7 GB). Chegou a ~153 mil updates em 8,9 h e foi parada por nós. Ela fica só na VM03, como `..._20261126_contended`, com o motivo no STATUS.
- **Run válida:** esperou 15 minutos seguidos de GPU livre e treinou de 2026-11-26 13:58:46Z a 23:59Z. O `contention.log` não mostra nenhum outro processo na GPU.
- **Artefatos:** `outputs/prior_baseline/studyB_own_head_balanced_seed2021_20261126/`, ignorado pelo Git. Os 27 arquivos de `SHA256SUMS.remote` conferem localmente, inclusive o `latest.pt`.

## Resultados observados

| Medida | Peso balanceado | Peso 1 |
|---|---:|---:|
| Parada | `budget_elapsed` | `budget_elapsed` |
| Updates independente / correlacionado | 237.658 / 66.531 | 237.599 / 67.408 |
| Espera por batches | 9,2% do relógio | 9,2% |
| Pico de VRAM alocada | 2,80 GiB | 2,80 GiB |

**Validação sintética** (64 exemplos), médias por trecho do relógio. O cosseno é 1 − 48 × a perda do esqueleto.

| τ | Cosseno, balanceado | Cosseno, peso 1 | Previsão, balanceado | Previsão, peso 1 | log σ, balanceado | log σ, peso 1 |
|---|---:|---:|---:|---:|---:|---:|
| 0–0,15 | 0,548 | 0,496 | 8,933 | 8,718 | 0,0544 | 0,0514 |
| 0,15–0,5 | 0,600 | 0,542 | 7,536 | 7,503 | 0,0233 | 0,0291 |
| 0,5–0,78 | 0,617 | 0,575 | 7,235 | 7,198 | 0,0136 | 0,0197 |
| 0,78–1 | 0,606 | 0,575 | 7,111 | 7,074 | 0,0247 | 0,0281 |
| Final | **0,607** (update 302.500) | 0,578 (update 305.000) | 7,075 | 7,041 | 0,0239 | 0,0278 |

O padrão repete o do Estudo A:
- o cosseno com o alvo fica ~0,03–0,06 acima;
- a perda de previsão sintética fica 0,4–2,5% acima;
- a perda de σ fica menor a partir de τ ≈ 0,15.

## Avaliação zero-shot

O protocolo e as origens são os do braço de peso 1, com a métrica de sempre (média geométrica, entre os canais, do MAE dividido pelo MAE do seasonal naive de 24 h). As saídas:

- **2019:** `outputs/prior_baseline/studyB_head_balanced_real_2019_exploratory.json`, SHA-256 `60a25d1bdc63f70aa39e280bc4ce029c5f85add4e7a223372b2dff76b52c7323`.
- **Benchmarks com índice zero a partir do 7º canal:** `benchmark_studyB_head_balanced_zero_shot.json`, SHA-256 `c47059ec2ccfcb7b2d6d153ac10d06abdeacbaff142a92aea4e35eebb1c72c48`.
- **Só os 6 primeiros canais:** `benchmark_first6_studyB_head_balanced.json`, SHA-256 `b1806959b5d6126f5085bff0b2a752016b063fa3c07f64d4950d5ea54b695c2f`.
- **Ordem dos canais:** `channel_permutations_studyB_head_balanced.json`, SHA-256 `0aaaecebc8dee68392f4f1dc59ca6768019e78bae19326b3e6609acd90260bde`.

Na tabela abaixo, os números entre parênteses ao lado do modelo balanceado contam os canais que batem o seasonal naive.

| Modelo (Estudo B) | Ibirapuera (5) | Bahia (4) | ETTh1 (7) | ETTh2 (7) | Weather (21) |
|---|---:|---:|---:|---:|---:|
| LMC | 0,9584 | 1,1800 | 1,025 | 0,985 | 1,022 |
| Nosso | 0,9364 | 1,1529 | 0,985 | 0,966 | 0,975 |
| Nosso + cabeça, peso 1 | 0,9497 | 1,1344 | 0,979 | 0,960 | 0,983 |
| **Nosso + cabeça, peso balanceado** | 0,9338 (4) | **1,1156** (2) | 0,9789 (5) | 0,9649 (6) | 0,9736 (16) |

Com só os 6 primeiros canais, o braço balanceado dá 0,990 no ETTh1, 0,956 no
ETTh2 e 0,929 no Weather.

A tabela seguinte mostra a variação do MAE do braço balanceado (média
geométrica das razões por canal). Entre parênteses, quantos canais têm erro
menor:

| Contra | Ibirapuera | Bahia | ETTh1 | ETTh2 | Weather |
|---|---:|---:|---:|---:|---:|
| Cabeça de peso 1 | −1,7% (2/5) | −1,7% (4/4) | −0,0% (4/7) | +0,5% (3/7) | −1,0% (16/21) |
| Nosso sem cabeça | −0,3% (2/5) | −3,2% (4/4) | −0,6% (6/7) | −0,1% (2/7) | −0,2% (11/21) |
| LMC | −2,6% (4/5) | −5,5% (3/4) | −4,5% (6/7) | −2,1% (6/7) | −4,8% (20/21) |

**Ordem dos canais (2019).** Nas 9 ordens, o resultado varia de 0,9338 a
0,9359 no Ibirapuera e de 1,1143 a 1,1157 na Bahia.

## Recuperação de esqueletos por nível de ruído

O protocolo é o do Estudo A: `scripts/check_head_skeleton_retrieval.py`,
split 7, 4.760 canais AST e 4.174 esqueletos distintos. A saída está em
`outputs/equation_head_diagnostics/head_skeleton_retrieval_studyB.json`. Na
tabela, r é a razão entre o σ da inovação e o desvio do contexto.

| r | Canais | Top-1, peso 1 | Top-1, balanceado | Top-5, balanceado | Rank mediano, balanceado |
|---|---:|---:|---:|---:|---:|
| < 0,5 | 880 | 2,6% | 5,2% | 21,6% | 32 |
| 0,5–0,8 | 738 | 0,7% | 3,4% | 12,5% | 128 |
| 0,8–0,95 | 959 | 0,0% | 1,0% | 3,5% | 314 |
| ≥ 0,95 | 2.183 | 0,5% | 0,6% | 2,5% | 161 |
| Todos | 4.760 | 0,8% | 2,0% | 7,8% | 142 |

Para comparação, o acaso acerta 0,02%, e escolher sempre o esqueleto mais
frequente acerta 0,2%. **A cabeça não identifica o esqueleto**, como no Estudo
A.

## Interpretação

O resultado sintético repete o do Estudo A. O cosseno com o alvo fica um
pouco maior, mas a cabeça continua sem recuperar o esqueleto: acerta 2,0% dos
esqueletos, e 5,2% nos canais pouco ruidosos. Como explicação, este braço
**não é uma melhora**.

Na previsão, o braço balanceado ficou à frente do braço sem cabeça nos cinco
datasets do Estudo B, mas por pouco: de 0,1% a 0,6% nos três benchmarks, 0,3%
no Ibirapuera e 3,2% na Bahia. No Estudo A, o mesmo contraste piorou de 0,1% a
1,6% nos benchmarks. Com uma seed por braço, o sinal não se repete entre os
estudos, e diferenças desse tamanho estão dentro da variação esperada. Contra
o LMC do Estudo B, o braço é 2% a 6% melhor.

**Limites**
- Uma seed e nenhum intervalo pareado.
- O braço foi redefinido depois dos diagnósticos sintéticos.
- 2019 é desenvolvimento.
- A regra de índice zero para mais de 6 canais é exploratória.
- A primeira tentativa foi descartada por concorrência na GPU.

## Reprodução

Use a revisão acima e rode a partir da raiz. O lançador usado foi
`experiments_local/main_studies/launch_studyB_head_balanced.sh`.

```bash
python scripts/run_prior_baseline.py train \
  --config configs/experiments/prior_baseline_frozen_head.json --study time \
  --arm own --upstream experiments_local/TimePFN --output outputs/b_head_balanced/train \
  --device cuda --equation-head --teacher-source TEACHER_MODELS_DIR --embedding-schedule balanced
```

Para a avaliação, defina `M=outputs/prior_baseline/studyB_own_head_balanced_seed2021_20261126/train/model_final`
e rode os mesmos quatro comandos do registro do Estudo A, trocando o nome do
modelo para `own_head_bal_b=$M` e o sufixo das saídas de `studyA` para
`studyB`. O teste de recuperação foi:

```bash
python scripts/check_head_skeleton_retrieval.py outputs/equation_head_diagnostics/head_skeleton_retrieval_studyB.json \
  weight1_b=outputs/prior_baseline/studyB_own_head_seed2021_20261125/train \
  balanced_b=outputs/prior_baseline/studyB_own_head_balanced_seed2021_20261126/train
```

Modelo publicado: [Chronos-2 + equation head, peso balanceado, Estudo B](https://huggingface.co/mateuswiteck/tsfmxai-chronos2-own-head-balanced-study-b-seed2021), em repositório privado, commit Hugging Face `a9f02fa21bba4f6fef72c945cb25e0226c6656bf`; os SHA-256 LFS dos pesos e das cabeças coincidem com os locais. Na raiz ficam os pesos finais, `auxiliary_heads.pt`, `result.json`, `validation.jsonl`, a configuração e as quatro avaliações; `independent_end/` contém o checkpoint de fim do primeiro estágio.
