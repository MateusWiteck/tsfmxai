# Estudo B: controle sem equation head no gerador Heaps 90% e ruído ×0,05

> **Este braço foi treinado SEM equation head e sem índice de canal** (Chronos-2
> sem modificação), no gerador Heaps 90% + ruído ×0,05, com 10 h de máquina e
> dados gerados durante o treino. É o controle do
> [braço com cabeça balanceada no Estudo B](prior_own_head_heaps90_noise005_study_b_20261201.md)
> e separa, sob orçamento de tempo, o efeito do gerador do efeito da cabeça.

## Pergunta e hipótese

No Estudo A, o controle sem cabeça mostrou que a maior parte do ganho do
gerador Heaps 90% + ruído ×0,05 vem do gerador
([registro](../offline_experiments/prior_own_heaps90_noise005_nohead_study_a_20261201.md)).
No Estudo B, o braço com cabeça nesse gerador foi melhor que os braços do
gerador original, mas o contraste com "Nosso" misturava gerador e cabeça.
Perguntas: (1) sob orçamento de tempo, o gerador novo sem cabeça melhora o
gerador original sem cabeça? (2) quanto muda com a cabeça, quando a cabeça
custa updates no relógio? Hipóteses, definidas antes da avaliação deste braço:
(1) sim, como no Estudo A; (2) a diferença para o braço com cabeça fica
pequena, porque o braço com cabeça faz menos updates.

O braço foi definido depois dos diagnósticos sintéticos e dos resultados do
Estudo A, e os dados de 2019 foram usados no desenvolvimento: os contrastes
são **exploratórios**.

## Configuração e proveniência

- **Configuração:** [`configs/experiments/prior_baseline_heaps90_noise005.json`](../../../configs/experiments/prior_baseline_heaps90_noise005.json), a mesma do controle do Estudo A (`backbone_channel_embedding: false`), SHA-256 `37e1c4a8b60badf17f1ae15c8f9f235537afa022cfac186b5808edb949d25cf8` (finais de linha LF), `time_hours` 10.
- **Treino:** braço `own`, estudo `time`, sem `--equation-head`. Seed 2021, batch 16, seis canais, contexto 96, horizonte 96, 12 workers de geração, Chronos-2 com pesos aleatórios, 119.477.664 parâmetros.
- **Código:** `tsfmxai` commit `e84539da1671849a84795f595b5c9f3cc361e3e3`, sem arquivos rastreados modificados. Chronos `10afa9ebe016e514f9d7dc1aa873f66af57e116b`, TimePFN `e11d5c2982b0e49b87873cbddcb7712641861268`, Python 3.11.18, torch 2.6.0+cu124.
- **Máquina:** VM03, RTX 4070 (driver 560.35.03), i5-13400F. O `contention.log` (600 amostras) só mostra o nosso processo na GPU.
- **Período:** lançado em 2026-12-01 13:26Z; esperou 15 min de GPU livre (a GPU estava ocupada pelo job de outro usuário) e treinou de 14:10:03Z a 2026-12-02 00:10:12Z, sem interrupção.
- **Artefatos:** `outputs/prior_baseline/studyB_own_heaps90_noise005_nohead_seed2021_20261201/`, ignorado pelo Git. Os 23 arquivos de `SHA256SUMS.remote` conferem localmente.

## Resultados observados

| Medida | Sem cabeça (este) | Com cabeça balanceada | Gerador original, sem cabeça | LMC |
|---|---:|---:|---:|---:|
| Parada | `budget_elapsed` | `budget_elapsed` | `budget_elapsed` | `budget_elapsed` |
| Updates independente / correlacionado | 261.758 / 74.120 | 232.341 / 66.388 | 258.109 / 73.329 | — |
| Updates totais | **335.878** | 298.729 | 331.438 | 299.991 |
| Janelas vistas | 5.374.048 | 4.779.664 | 5.303.008 | 4.799.856 |
| Espera por batches | 236,3 s (0,66%) | 3.478,4 s (9,7%) | 231,9 s (0,64%) | 4.264,2 s (11,8%) |
| Pico de VRAM alocada | 2,80 GiB | 2,80 GiB | — | — |

Famílias de canal: 16.121.814 AST e 16.122.474 KernelSynth.

**Velocidade.** O gerador novo não custa updates: este braço fez 1,3% mais
updates que o gerador original sem cabeça e esperou 18 vezes menos por dados
que o LMC. O braço com cabeça fez 11,1% menos updates que este. Essa diferença
vem do teacher, que calcula os alvos em série no laço de treino
(`src/tsfmxai/pipelines/prior_baselines.py`, entre o pedido do batch e o passo
de otimização), e não do gerador: descontada a espera, o passo custa cerca de
107 ms nos dois braços.

**Validação sintética** no corpus de validação deste run (64 exemplos por
estágio; difere dos corpora dos outros runs). Perda de previsão (quantis):
5,037 no fim do estágio independente (update 261.758) e 5,057 no último ponto
do correlacionado (update 335.000).

## Avaliação zero-shot

Protocolo de sempre: CPU local, média geométrica entre canais do MAE dividido
pelo MAE do seasonal naive de 24 h. Sem índice de canal, os datasets com mais
de seis canais entram inteiros. Saídas:

- **2019:** `outputs/prior_baseline/studyB_nohead_heaps90_real_2019_exploratory.json`, SHA-256 `c454c5196c459f7e2e0eb0f7324811093a6be7b8f03a1f956d72c722c43424cf`.
- **Todos os canais:** `benchmark_studyB_nohead_heaps90_zero_shot.json`, SHA-256 `f8a08dcf1c02967ab4d1185e524fe326d2721aaf99d6b6966c1b7b8f174e2339`.
- **Só os 6 primeiros canais:** `benchmark_first6_studyB_nohead_heaps90.json`, SHA-256 `c5131143bf13fabf2ac5ef4af0930d8c69d5f0beecfbf6dcee7b5e3c1a66b177`.
- **Ordem dos canais:** `channel_permutations_studyB_nohead_heaps90.json`, SHA-256 `b6069209c6b0a46aea3ddd32d9da47197df57501d6d53644309d63dc5178370e`.

**Só os 6 primeiros canais.** Ibirapuera e Bahia têm no máximo 6 canais, então
valem para as duas tabelas. Entre parênteses, quantos canais batem o seasonal
naive:

| Modelo (Estudo B) | Ibirapuera (5) | Bahia (4) | ETTh1 (6) | ETTh2 (6) | Weather (6) |
|---|---:|---:|---:|---:|---:|
| LMC | 0,9584 | 1,1800 | 1,043 | 0,989 | 0,967 |
| Nosso, sem cabeça | 0,9364 | 1,1529 | 0,998 | 0,963 | 0,928 |
| Nosso + cabeça, balanceada | 0,9338 | **1,1156** | 0,990 | 0,956 | 0,929 |
| Heaps 90% + cabeça balanceada | **0,8744** (5) | 1,1487 (2) | **0,984** (4) | **0,929** (6) | 0,932 (6) |
| **Heaps 90%, sem cabeça** | 0,9025 (5) | 1,1315 (2) | 0,994 (4) | **0,929** (6) | **0,927** (6) |

**Todos os canais** (índice zero a partir do 7º canal no braço com cabeça):

| Modelo (Estudo B) | ETTh1 (7) | ETTh2 (7) | Weather (21) |
|---|---:|---:|---:|
| LMC | 1,025 | 0,985 | 1,022 |
| Nosso, sem cabeça | 0,985 | 0,966 | 0,975 |
| Nosso + cabeça, balanceada | 0,979 | 0,965 | 0,974 |
| Heaps 90% + cabeça balanceada | **0,972** (5) | **0,938** (7) | **0,917** (18) |
| **Heaps 90%, sem cabeça** | 0,977 (5) | **0,938** (7) | 0,938 (18) |

Variação do MAE deste braço (média geométrica das razões por canal; entre
parênteses, canais com erro menor). Arquivo
`outputs/equation_head_diagnostics/comparison/real_data_contrasts_heaps90_nohead_studyB.txt`,
SHA-256 `8d768e3cbf23dbf029d52e6d979a051044fa9802199f1dc704aef17b92494ec7`.

| Contra | Ibirapuera | Bahia | ETTh1 (6 / todos) | ETTh2 (6 / todos) | Weather (6 / todos) |
|---|---:|---:|---:|---:|---:|
| Mesmo gerador, com cabeça | +3,2% (0/5) | −1,5% (2/4) | +1,0% / +0,5% | +0,0% / −0,0% | −0,5% / +2,3% (3/21) |
| Gerador original, sem cabeça | −3,6% (3/5) | −1,9% (4/4) | −0,4% / −0,8% | −3,5% / −2,9% | −0,1% / −3,8% (13/21) |
| LMC | −5,8% (5/5) | −4,1% (3/4) | −4,7% / −4,7% | −6,0% / −4,8% | −4,1% / −8,2% (16/21) |
| Mesmo braço no Estudo A | +1,6% (0/5) | −1,7% (4/4) | +0,2% / −0,1% | −0,4% / −0,2% | +0,4% / +1,4% |

**Ordem dos canais (2019):** sem índice de canal, o modelo é invariante à ordem; as nove ordens dão o mesmo valor (0,9025 no Ibirapuera, 1,1315 na Bahia) a menos de 10⁻⁸.

## Interpretação

**(1) O gerador novo ajuda também sob orçamento de tempo.** Sem cabeça nos dois
lados, o gerador novo reduz o erro do gerador original nos cinco datasets: 3,6%
no Ibirapuera, 1,9% na Bahia, 2,9–3,5% no ETTh2, 0,4–0,8% no ETTh1 e 3,8% no
Weather com todos os canais (0,1% com os 6 primeiros). Faz isso sem custo de
velocidade. A hipótese (1) se confirma.

**(2) Com a cabeça, o resultado depende do dataset.** O braço com cabeça, mesmo
com 11% menos updates, tem erro 3,2% menor no Ibirapuera e 2,3% menor no
Weather com todos os canais; este controle é 1,5% melhor na Bahia; no ETTh1 e
no ETTh2 os dois ficam a menos de 1% um do outro. Com só os 6 primeiros canais
o Weather empata (−0,5% a favor do controle), então a vantagem da cabeça no
Weather vem dos canais 7 a 21, que entram com índice zero no braço com cabeça.
A hipótese (2) se confirma em parte: a diferença é pequena em três datasets,
mas não no Ibirapuera.

**Contra o mesmo braço no Estudo A** (445.433 updates), o controle do Estudo B
fica 1,6% pior no Ibirapuera e 1,7% melhor na Bahia; nos benchmarks, a menos de
1,5%.

**Contra o LMC do Estudo B**, é melhor nos cinco datasets: 4,1% a 6,0% com os 6
primeiros canais e 4,7% a 8,2% nos benchmarks com todos os canais.

**Limites**
- Uma seed e nenhum intervalo pareado; diferenças abaixo de ~1% estão dentro do que outras seeds podem mudar.
- O contraste com a cabeça muda cabeça, índice de canal e número de updates ao mesmo tempo; o número de updates depende de o teacher rodar em série.
- O braço foi definido depois dos diagnósticos e do resultado do Estudo A; 2019 é desenvolvimento.

## Reprodução

Na revisão `e84539d`, a partir da raiz. Lançador usado:
`experiments_local/main_studies/launch_studyB_nohead_heaps90.sh` (o lançador do
Estudo B com a configuração trocada; espera 15 min de GPU livre antes de
começar).

```bash
python scripts/run_prior_baseline.py train \
  --config configs/experiments/prior_baseline_heaps90_noise005.json --study time \
  --arm own --upstream experiments_local/TimePFN --output outputs/b_nohead_h90/train --device cuda
```

Avaliação local, com `M=outputs/prior_baseline/studyB_own_heaps90_noise005_nohead_seed2021_20261201/train/model_final`
e `D=outputs/real_world_evaluation`:

```bash
python scripts/evaluate_real_2019.py --air $D/ibirapuera.tsv --energy $D/brazil_power.zip \
  --model own_h90_nohead_b=$M --output outputs/prior_baseline/studyB_nohead_heaps90_real_2019_exploratory.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir $D --model own_h90_nohead_b=$M \
  --output outputs/prior_baseline/benchmark_studyB_nohead_heaps90_zero_shot.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir $D --model own_h90_nohead_b=$M --first-channels 6 \
  --output outputs/prior_baseline/benchmark_first6_studyB_nohead_heaps90.json --device cpu
python scripts/evaluate_channel_permutations.py --air $D/ibirapuera.tsv --energy $D/brazil_power.zip \
  --model own_h90_nohead_b=$M --output outputs/prior_baseline/channel_permutations_studyB_nohead_heaps90.json --device cpu
```

As variações por canal foram calculadas a partir dos MAE por canal desses
arquivos e dos arquivos dos outros braços, com a média geométrica das razões
por canal.

Modelo publicado: [Chronos-2 sem cabeça, Heaps 90% e ruído ×0,05, Estudo B](https://huggingface.co/mateuswiteck/tsfmxai-chronos2-own-heaps90-noise005-nohead-study-b-seed2021), repositório privado, commit Hugging Face `25900bed8da89e6b7fd8217254e2895a24720a7a`; os SHA-256 LFS dos pesos coincidem com os locais. Na raiz ficam os pesos finais, `result.json`, `validation.jsonl`, a configuração (versão LF) e as quatro avaliações; `independent_end/` contém o checkpoint de fim do primeiro estágio.
