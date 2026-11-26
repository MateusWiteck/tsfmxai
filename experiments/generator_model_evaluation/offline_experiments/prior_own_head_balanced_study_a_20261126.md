# Estudo A: equation head com peso balanceado do esqueleto

## Pergunta e hipótese

Este braço repete o "nosso + cabeça" do Estudo A
([`prior_own_head_study_a_20261124.md`](prior_own_head_study_a_20261124.md))
com uma única mudança: o peso do termo do esqueleto na perda deixa de ser 1
constante e segue o cronograma balanceado de
[`docs/research/equation_head_loss_proposal.md`](../../../docs/research/equation_head_loss_proposal.md).
O cronograma é 345,6 até τ = 0,15, decai em cosseno até 34,56 em τ = 0,5 e
fica em 34,56 até o fim, com τ = update/445.433.

Pergunta: dar ao esqueleto um peso comparável ao da previsão faz a cabeça
aprender melhor a equação e muda a previsão zero-shot? Hipótese: o cosseno com
o alvo do teacher sobe e o MAE fica menor que o da cabeça de peso 1.

O braço foi redefinido depois de observar, nos diagnósticos sintéticos, que o
termo do esqueleto pesava ~0,1% da perda total. Nenhum erro em dados reais
entrou nessa decisão, mas os contrastes deste braço são **exploratórios**.

## Configuração e proveniência

- Configuração: [`configs/experiments/prior_baseline_frozen_head.json`](../../../configs/experiments/prior_baseline_frozen_head.json), SHA-256 `35cc4edb3f139422893e3e9a2b8726ed95041085e644e290f697733777a495cf`. É a mesma do braço de peso 1.
- Treino: braço `own`, estudo `controlled`, `--equation-head --embedding-schedule balanced`, peso de σ 1,0. A assinatura do run grava o cronograma (`start` 345,6, `end` 34,56, `hold` 0,15, `ramp_end` 0,5). Seed `2021`, batch 16, seis canais, contexto 96, horizonte 96, Chronos-2 iniciado com pesos aleatórios.
- **Corpus:** é o corpus do braço de peso 1, reaproveitado. As janelas e os alvos do teacher são os mesmos, e o SHA-256 do manifesto é `5c5f68a48719cdbcd9358e8e812759d562dd9baf88c2afc7a4adadc18ac2bfb2`, igual ao do run de peso 1. O tempo de preparação gravado (20.099 s) é o desse corpus.
- **Teacher:** o mesmo release local, com encoder SHA-256 `6fc52c2d…6181f` e revisão HF `9875bc3`.
- **Código e ambiente:** `tsfmxai` commit `d71f606b591da892989fd679ac508e7a2582ab97`, sem arquivos rastreados modificados. Chronos `10afa9ebe016e514f9d7dc1aa873f66af57e116b`.
- **Máquina:** VM02, RTX 4070, i5-12400F, Python 3.11.18. Antes do treino houve um teste rápido de 5.000 updates, aprovado contra o run de peso 1 nos updates 2.500 e 5.000. Os critérios foram perda finita, previsão até 10% acima, esqueleto abaixo e ≤ 0,115 s/update.
- **Período:** de 2026-11-25 19:10Z a 2026-11-26 07:59Z. O `contention.log` não mostra nenhum outro processo na GPU.
- **Artefatos:** ficam em `outputs/prior_baseline/studyA_own_head_balanced_seed2021_20261125/`, ignorados pelo Git. Os 26 arquivos de `SHA256SUMS.remote` foram recalculados localmente e conferem. O `latest.pt` foi copiado à parte para os notebooks; o SHA-256 `6c8f4132…7608` é o mesmo na VM02.

## Resultados observados

| Medida | Peso balanceado | Peso 1 |
|---|---:|---:|
| Parada | `data_exhausted` | `data_exhausted` |
| Updates independente / correlacionado | 346.996 / 98.437 | 346.996 / 98.437 |
| Tempo de treino | 46.129 s (12,81 h) | 45.987,5 s (12,77 h) |
| Espera por batches | 32,4 s | 32,4 s |
| Pico de VRAM alocada | 2,80 GiB | 2,80 GiB |

**Validação sintética (64 exemplos do gerador, mesmos updates).** O cosseno é calculado como 1 − 48 × perda do esqueleto.

| Trecho | Cosseno, balanceado | Cosseno, peso 1 | Previsão, balanceado | Previsão, peso 1 | log σ, balanceado | log σ, peso 1 |
|---|---:|---:|---:|---:|---:|---:|
| Updates 1–25 mil | 0,534 | 0,482 | 9,731 | 9,440 | 0,0663 | 0,0606 |
| 25–75 mil | 0,567 | 0,518 | 7,983 | 7,834 | 0,0365 | 0,0381 |
| 75–150 mil | 0,601 | 0,541 | 7,534 | 7,479 | 0,0235 | 0,0272 |
| 150 mil até o fim do independente | 0,620 | 0,579 | 7,243 | 7,202 | 0,0159 | 0,0210 |
| Correlacionado | 0,612 | 0,580 | 7,089 | 7,027 | 0,0215 | 0,0232 |
| Final (update 445.000) | **0,613** | 0,582 | 7,066 | 6,991 | 0,0204 | 0,0228 |

O cosseno ficou acima do run de peso 1 em todos os pontos de validação, e a
perda de σ ficou menor a partir de ~90 mil updates. A perda de previsão
sintética ficou 0,6–3% acima durante todo o treino, terminando 1,1% acima. No
estágio independente, o mínimo da perda de previsão foi 7,1217, no update
315.000. O gráfico está em
`outputs/equation_head_diagnostics/head_loss_balanced_vs_weight1.png`.

**Cabeça de σ, conferência pareada.** Os dois runs usam o mesmo corpus de
validação (o SHA-256 dos arquivos concatenados é igual). Por canal AST, comparamos o erro |log σ̂ − log σ| dos dois
checkpoints finais (teste de Wilcoxon pareado):

| Estágio | Canais | R² em log σ, peso 1 → balanceado | Mediana de \|σ̂/σ − 1\| | Balanceado melhor em | p |
|---|---:|---:|---:|---:|---:|
| Independente | 192 | 0,912 → 0,935 | 0,056 → 0,049 | 57% | 0,07 |
| Correlacionado | 197 | 0,868 → 0,879 | 0,063 → 0,055 | 61% | 0,007 |

A melhora se concentra nos canais com componente previsível (σ ≤ 0,8 no
correlacionado: mediana 0,163 → 0,098, melhor em 71%, p = 0,012). Nos canais
quase ruído (σ > 0,8), o erro já era pequeno (~4–5%) e o R² continua ≈ 0 ou
negativo nas duas cabeças: nenhuma ordena o σ dentro desse grupo. São 64
exemplos sintéticos e uma seed. Predições em
`outputs/equation_head_diagnostics/noise_pred_Abal_{independent,correlated}.npz`.

A curva de validação do esqueleto também oscila menos: o desvio entre pontos
consecutivos do cosseno cai de 0,0126 para 0,0028 entre 150 mil updates e o fim
do estágio independente, e de 0,0055 para 0,0013 no estágio correlacionado.

## Avaliação zero-shot

O protocolo, as origens e a métrica são os do braço de peso 1: avaliação local
em CPU, média geométrica, entre os canais, do MAE dividido pelo MAE do seasonal
naive de 24 h. As saídas são:

- **2019 (exploratório):** `outputs/prior_baseline/studyA_head_balanced_real_2019_exploratory.json`, SHA-256 `4f065c96423e9a0e0193d84912edd7b2441ce9bd9304a5421a0abcc681e3d72a`.
- **ETTh1, ETTh2 e Weather, com índice zero a partir do 7º canal (exploratório):** `outputs/prior_baseline/benchmark_studyA_head_balanced_zero_shot.json`, SHA-256 `3d24f50315d07b58781962b8c8427514e6a8b48f97dfc5b7754903a552997f4d`.
- **Só os 6 primeiros canais:** `outputs/prior_baseline/benchmark_first6_studyA_head_balanced.json`, SHA-256 `9c7ed4512dfe3de4aba7cce793deb0cdfc2341eea60a63fb424e93100975cf1b`.
- **Ordem dos canais:** a ordem fornecida e as mesmas 8 permutações, com seed 2021. Saída `outputs/prior_baseline/channel_permutations_studyA_head_balanced.json`, SHA-256 `e0622b9ab4fbf50a2ef200c19a8aa700b7b29e0f726c875082105b88b08f3720`.

Resultados com todos os canais. Entre parênteses, quantos canais batem o seasonal naive:

| Modelo (Estudo A) | Ibirapuera (5) | Bahia (4) | ETTh1 (7) | ETTh2 (7) | Weather (21) |
|---|---:|---:|---:|---:|---:|
| LMC | 1,0175 | 1,2390 | 1,0801 | 1,0398 | 1,0408 |
| Nosso (P50) | 0,9265 | 1,1417 | 0,9752 | 0,9522 | 0,9645 |
| Nosso + cabeça, peso 1 | 0,9184 | 1,1321 | 0,9743 | 0,9620 | 0,9707 |
| **Nosso + cabeça, peso balanceado** | **0,9111** (5) | **1,1293** (2) | 0,9764 | 0,9670 | 0,9745 |

Só com os 6 primeiros canais, o braço balanceado tem 0,988 no ETTh1, 0,963 no
ETTh2 e 0,930 no Weather. A cabeça de peso 1 tem 0,986, 0,957 e 0,930.

Variação do MAE (média geométrica das razões por canal). Entre parênteses,
canais com erro menor:

| Contra | Ibirapuera | Bahia | ETTh1 | ETTh2 | Weather |
|---|---:|---:|---:|---:|---:|
| Cabeça de peso 1 | −0,8% (4/5) | −0,2% (3/4) | +0,2% (3/7) | +0,5% (2/7) | +0,4% (9/21) |
| Nosso sem cabeça (P50) | −1,7% | −1,1% | +0,1% (3/7) | +1,6% (1/7) | +1,0% (5/21) |
| LMC | −10,5% | −8,9% | −9,6% (7/7) | −7,0% (6/7) | −6,4% (20/21) |

**Sensibilidade à ordem dos canais (2019):** nas 9 ordens, o resultado vai de
0,9107 a 0,9114 no Ibirapuera e de 1,1282 a 1,1306 na Bahia. A amplitude é de
até 0,2%, um pouco maior que a da cabeça de peso 1 (0,08%).

## Diagnósticos da cabeça (notebooks 10b e 11b)

Os notebooks
[`10b_equation_head_diagnostics_balanced.ipynb`](../online_techniques/10b_equation_head_diagnostics_balanced.ipynb)
e
[`11b_equation_head_skeleton_frequencies_balanced.ipynb`](../online_techniques/11b_equation_head_skeleton_frequencies_balanced.ipynb)
repetem os notebooks 10 e 11 com este checkpoint. O registro completo e a
interpretação estão neles.

- **Canais com cluster compacto:** 11 de 46, contra 21 de 46 com peso 1. As representações estão menos colapsadas.
- **AR(1) contra AR(1,4):** a cabeça acerta AR(1) em 14% das janelas (contra 0%) e AR(1,4) em 100%. Ela ainda escolhe quase sempre o segundo. No teacher, os dois têm cosseno 0,91 entre si.
- **Decodificação de esqueletos:** o decoder adaptado a uma raiz falha até com a raiz verdadeira do teacher. Por isso esse teste não valida nenhuma das duas cabeças, e as duas decodificam quase tudo como o esqueleto vazio.

## Recuperação de esqueletos por nível de ruído

`scripts/check_head_skeleton_retrieval.py` amostra sistemas novos do gerador,
na configuração dos braços com cabeça (split 7, que não é usado nem no treino
nem na validação). São 50 batches por estágio: 4.760 canais AST com 4.174
esqueletos distintos.

Para cada canal, a cabeça prevê a raiz a partir do contexto. A galeria tem uma
raiz do teacher por esqueleto distinto, e o acerto top-1 conta quando o
esqueleto mais próximo, por cosseno, é o verdadeiro. Os resultados estão
separados por r = σ da inovação / desvio do contexto, que é o σ que a cabeça
aprende a prever. Nesta amostra, 66% dos canais têm r > 0,8. Saída:
`outputs/equation_head_diagnostics/head_skeleton_retrieval_studyA.json`.

| r (fração de ruído) | Canais | Top-1, peso 1 | Top-1, balanceado | Top-5, balanceado | Rank mediano, balanceado (de 4.174) | Cosseno com o alvo, balanceado |
|---|---:|---:|---:|---:|---:|---:|
| < 0,5 | 880 | 2,8% | **6,2%** | 23,5% | 27 | 0,79 |
| 0,5–0,8 | 738 | 0,8% | 4,3% | 15,6% | 120 | 0,67 |
| 0,8–0,95 | 959 | 0,1% | 0,9% | 4,3% | 318 | 0,54 |
| ≥ 0,95 | 2.183 | 0,3% | 0,6% | 2,7% | 157 | 0,57 |
| Todos | 4.760 | 0,8% | 2,3% | 8,9% | 139 | 0,62 |

Referências: o acaso dá 0,02%, e responder sempre o esqueleto mais frequente
dá 0,2%. A raiz do próprio teacher acerta 100%, mas esse teto é trivial,
porque a galeria é feita dessas raízes.

**A cabeça não recupera o esqueleto.** O acerto top-1 é de 2,3%, e o melhor
caso, com canais pouco ruidosos, fica em 6,2%. O ruído é parte da explicação: o
acerto cai de 6,2% (r < 0,5) para 0,6% (r ≥ 0,95), e dois terços dos canais do
gerador têm r > 0,8. Nesses canais, a série observada carrega pouca informação
sobre a equação. Mesmo nos canais pouco ruidosos, porém, a cabeça erra 94% das
vezes. O ruído não explica tudo.

## Interpretação

**O peso balanceado não tornou a cabeça útil para explicar.** O cosseno
sintético com o alvo subiu de 0,58 para 0,61, as representações em dados
reais ficaram menos colapsadas e o σ ficou um pouco mais preciso. Mas o
objetivo da cabeça é identificar o esqueleto, e ela continua sem fazer isso:
no controle AR(1) contra AR(1,4), acerta AR(1) em só 14% das janelas. Um
cosseno maior com o alvo, sem recuperação correta, não conta como melhora da
explicação.

Na previsão, a mudança é pequena e de sinal misto:
- **2019:** melhora de 0,2% a 0,8% sobre a cabeça de peso 1 e de 1,1% a 1,7% sobre o braço sem cabeça;
- **benchmarks:** piora de 0,2% a 0,5% sobre a cabeça de peso 1 e de 0,1% a 1,6% sobre o braço sem cabeça.

Essas diferenças estão dentro do que uma seed poderia mudar. Os dados de 2019
foram usados durante o desenvolvimento, e os benchmarks não, de modo que o
padrão não sustenta um ganho de previsão. O braço continua 6% a 11% melhor que
o LMC nos cinco datasets.

**Limites**
- Uma seed, sem intervalos pareados.
- O braço foi redefinido depois de diagnósticos sintéticos, por isso é exploratório.
- A regra de índice zero para mais de 6 canais é exploratória.
- O contraste com o P50 mede cabeça e índice juntos.

## Reprodução

Na revisão acima, a partir da raiz. O lançador usado foi
`experiments_local/main_studies/launch_studyA_head_balanced.sh`, e o corpus é
o do braço de peso 1:

```bash
python scripts/run_prior_baseline.py train \
  --config configs/experiments/prior_baseline_frozen_head.json --study controlled \
  --arm own --corpus outputs/a_head/corpus --output outputs/a_head_balanced/train --device cuda \
  --equation-head --teacher-source TEACHER_MODELS_DIR --embedding-schedule balanced
```

Avaliação local, com `M=outputs/prior_baseline/studyA_own_head_balanced_seed2021_20261125/train/model_final`:

```bash
python scripts/evaluate_real_2019.py --air outputs/real_world_evaluation/ibirapuera.tsv \
  --energy outputs/real_world_evaluation/brazil_power.zip --model own_head_bal_a=$M \
  --output outputs/prior_baseline/studyA_head_balanced_real_2019_exploratory.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir outputs/real_world_evaluation \
  --model own_head_bal_a=$M --pad-channel-index \
  --output outputs/prior_baseline/benchmark_studyA_head_balanced_zero_shot.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir outputs/real_world_evaluation \
  --model own_head_bal_a=$M --first-channels 6 \
  --output outputs/prior_baseline/benchmark_first6_studyA_head_balanced.json --device cpu
python scripts/evaluate_channel_permutations.py --air outputs/real_world_evaluation/ibirapuera.tsv \
  --energy outputs/real_world_evaluation/brazil_power.zip --model own_head_bal_a=$M \
  --output outputs/prior_baseline/channel_permutations_studyA_head_balanced.json --device cpu
```

Os notebooks 10b e 11b foram executados a partir da raiz do repositório, com
`PYTHONPATH=src`, pelo `ExecutePreprocessor` do nbconvert com `path` igual à
raiz. Os caminhos relativos dos notebooks pressupõem essa pasta de trabalho.

Modelo publicado: [Chronos-2 + equation head, peso balanceado, Estudo A](https://huggingface.co/mateuswiteck/tsfmxai-chronos2-own-head-balanced-study-a-seed2021), em repositório privado, commit Hugging Face `55b45bb64e918fa4f22bb372ea88994a3b8b2bf3`; os SHA-256 LFS dos pesos e das cabeças coincidem com os locais. Na raiz ficam os pesos finais, `auxiliary_heads.pt`, `result.json`, `validation.jsonl`, `corpus_manifest.json`, a configuração e as quatro avaliações; `independent_end/` contém o checkpoint de fim do primeiro estágio.
