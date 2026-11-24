# Estudo B: Chronos-2 treinado com o nosso gerador sob 10 horas de máquina

## Pergunta e hipótese

Este é o braço do nosso gerador no Estudo B (tempo de máquina igual), pareado
com o LMC de [`prior_lmc_study_b_20261118.md`](prior_lmc_study_b_20261118.md).
Hipótese: com as mesmas 10 horas ativas na mesma VM03, contando a geração dos
dados no relógio, o nosso pipeline entrega um Chronos-2 com MAE menor que o do
LMC nos cinco datasets reais. É um experimento de treino por script, não um
notebook executado.

## Configuração e proveniência

- Configuração: [`configs/experiments/prior_baseline_frozen.json`](../../../configs/experiments/prior_baseline_frozen.json), SHA-256 `8260c8f719aad724436b4f026edd9c85e74603adc20437ed052b370580f1cb4c`, igual ao gravado em `launch_info.txt`. É a mesma configuração do braço A (P50, `own_kernel_probability` 0,5), escolhida em [`../offline_experiments/preliminary_hybrid_20261121.md`](../offline_experiments/preliminary_hybrid_20261121.md).
- Braço `own`, estudo `time`, sem equation head e sem currículo (`own_difficulty_policy` `none`). Chronos-2 sem modificações, iniciado com pesos aleatórios, 119.477.664 parâmetros.
- Seed global `2021`, batch 16, seis canais, contexto 96, horizonte 96. Os estágios independente e correlacionado recebem 77,9008% e 22,0992% do tempo; a taxa de aprendizado é indexada pelo tempo decorrido.
- Orçamento de **10 horas ativas**, com geração, espera, treino, validação e checkpoints dentro do relógio. 12 workers de CPU geram cada batch durante o treino, sem corpus em disco.
- `tsfmxai` commit `6a48e779a62852a8e743c15acc0f4447d463a440`, clone limpo `~/mateus_witeck/tsfmxai_main` (zero arquivos rastreados modificados). TimePFN `e11d5c2982b0e49b87873cbddcb7712641861268`, usado só pelos canais KernelSynth; Chronos `10afa9ebe016e514f9d7dc1aa873f66af57e116b`.
- VM03: RTX 4070 (12 GB), driver 560.35.03, i5-13400F, 64 GB RAM; Python 3.11.18, PyTorch 2.6.0+cu124. É a mesma máquina do braço LMC, rodado antes e sozinho. A GPU ficou livre por 15 minutos antes do início (2026-11-24 03:44:31Z). As 600 amostras de `contention.log` não mostram nenhum processo de terceiros na GPU.
- Artefatos locais ignorados pelo Git: `outputs/prior_baseline/studyB_own_seed2021_20261124/`. Os 23 arquivos de `SHA256SUMS.remote` foram recalculados localmente: 23 correspondências, zero falhas.

## Resultados observados

| Medida | Nosso gerador | LMC (mesma VM03) |
|---|---:|---:|
| Parada | `budget_elapsed` | `budget_elapsed` |
| Updates independente / correlacionado | 258.109 / 73.329 | 241.898 / 58.093 |
| Updates totais | **331.438** | 299.991 |
| Janelas expostas | 5.303.008 | 4.799.856 |
| Trajetórias distintas | 5.303.008 (uma por janela) | 34.998 |
| Tempo ativo | 36.005,7 s (10,002 h) | 36.012,3 s (10,003 h) |
| Espera observada por batches | 231,9 s (**0,64%**) | 4.264,2 s (11,84%) |
| Pico de VRAM alocada | 3.006.546.944 bytes (2,80 GiB) | 3.006.546.432 bytes |

Os canais gerados se dividem em 15.908.676 de AST e 15.909.372 de KernelSynth
(`channel_families` em `result.json`). A última validação sintética do estágio
independente, no update 258.109, teve loss 7,1182, MSE 0,2882, MAE 0,2668; o
mínimo foi 7,1086, no update 242.500 (alta de 0,13%). A última do estágio
correlacionado, no update 330.000, teve loss 7,0427, MSE 0,2483, MAE 0,2455.
São 133 registros em `train/validation.jsonl`, cada um com 64 exemplos do
**próprio gerador**: não são comparáveis às validações do LMC. O checkpoint
principal é o do update 331.438.

## Avaliação zero-shot

O checkpoint final foi avaliado localmente em CPU, sem ajuste em dados reais,
com 96 h de contexto e 96 h de previsão, nas mesmas origens dos outros braços.
Os JSONs registram o caminho de uma cópia temporária `_b_own_final`, baixada
antes do resto da pasta; ela tinha o mesmo SHA-256 de `train/model_final` e
foi removida. Métrica: média geométrica, entre os canais de cada dataset, do MAE dividido
pelo MAE do seasonal naive de 24 h; abaixo de 1 é melhor. Os datasets não são
agregados. Entre parênteses, os canais em que o modelo bate o seasonal naive.

- **2019 (exploratório):** `scripts/evaluate_real_2019.py`, 255 origens no Ibirapuera e 357 na Bahia. O ano foi inspecionado durante o desenvolvimento. O mesmo comando reavaliou o LMC Estudo B e reproduziu exatamente 0,9584 e 1,1800. Saída `outputs/prior_baseline/studyB_real_2019_exploratory.json`, SHA-256 `0e36ac8beba7800449f1a1bd244ea62e8330c5dbeb1094996cf94e1c6c0119ba`.
- **ETTh1, ETTh2, Weather (nunca inspecionados antes da avaliação de 22/11):** `scripts/evaluate_benchmark_datasets.py`, com o protocolo de [`../offline_experiments/benchmark_datasets_zero_shot_20261122.md`](../offline_experiments/benchmark_datasets_zero_shot_20261122.md), 117, 117 e 70 origens. O seasonal naive coincide com o da avaliação anterior. Saída `outputs/prior_baseline/benchmark_studyB_own_zero_shot.json`, SHA-256 `d20b637cec8f918a1c3f917dd0e690043a53f30c5862f075144b566a9f7e474f`.

| Modelo | Ibirapuera (5) | Bahia (4) | ETTh1 (7) | ETTh2 (7) | Weather (21) |
|---|---:|---:|---:|---:|---:|
| LMC Estudo B | 0,9584 (4) | 1,1800 (2) | 1,0246 (4) | 0,9852 (4) | 1,0222 (14) |
| **Nosso, Estudo B** | **0,9364** (4) | **1,1529** (2) | **0,9846** (5) | **0,9656** (6) | **0,9753** (17) |
| Nosso, Estudo A (P50) | 0,9265 (4) | 1,1417 (2) | 0,9752 (5) | 0,9522 (6) | 0,9645 (18) |

Variação do MAE do nosso Estudo B (média geométrica das razões por canal) e
canais com erro menor:

| Contra | Ibirapuera | Bahia | ETTh1 | ETTh2 | Weather |
|---|---:|---:|---:|---:|---:|
| LMC Estudo B (mesmo tempo) | −2,3% (4/5) | −2,3% (3/4) | −3,9% (5/7) | −2,0% (6/7) | −4,6% (16/21) |
| Nosso Estudo A (34% mais updates) | +1,1% (1/5) | +1,0% (2/4) | +1,0% (1/7) | +1,4% (2/7) | +1,1% (8/21) |

MAE por canal, em unidades originais: Ibirapuera O3 11,9530 ppbv, NO 10,2082
ppbv, NO2 8,0277 ppbv, CO 0,2126 ppmv, PM2.5 7,6944 µg/m³; Bahia demanda
220,6678 MW, vento 0,0924, solar 0,0416, afluência 104,7301 MWh. WAPE e RMSE
por canal estão nos JSONs e nas tabelas do relatório.

## Interpretação

No desenho principal, o nosso pipeline vence o LMC nos cinco datasets, por 2%
a 5% de MAE. A vantagem vem em parte da vazão: na mesma máquina e no mesmo
tempo, fez 10,5% mais updates e esperou dados 0,64% do tempo, contra 11,84% do
LMC, cujo banco é gerado sob demanda. A margem é menor que no Estudo A (7% a
10%), onde o LMC passa cada trajetória cerca de 204 vezes; aqui o LMC reusa
cerca de 137. O nosso braço B fica cerca de 1% atrás do nosso braço A, que teve
34% mais updates, o que é coerente com o orçamento menor.

**Limites**
- Uma seed por braço; os intervalos pareados por blocos temporais do contraste pré-especificado ainda não foram calculados.
- 2019 é desenvolvimento, não teste confirmatório.
- O ETTh1 e o ETTh2 compartilham o período de teste; o Weather foi agregado a horas.
- A vazão depende da CPU da VM03; a espera por batch é medida no consumidor, não é stall direto da GPU.

## Reprodução

Na revisão e ambiente acima, com GPU livre, a partir da raiz:

```bash
python scripts/run_prior_baseline.py train \
  --config configs/experiments/prior_baseline_frozen.json \
  --study time --arm own --upstream experiments_local/TimePFN \
  --output outputs/prior_b_own --device cuda
```

Avaliação local:

```bash
python scripts/evaluate_real_2019.py \
  --air outputs/real_world_evaluation/ibirapuera.tsv \
  --energy outputs/real_world_evaluation/brazil_power.zip \
  --model lmc_b=outputs/prior_baseline/studyB_lmc_seed2021_20261118/train/model_final \
  --model own_b=outputs/prior_baseline/studyB_own_seed2021_20261124/train/model_final \
  --output outputs/prior_baseline/studyB_real_2019_exploratory.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir outputs/real_world_evaluation \
  --model own_b=outputs/prior_baseline/studyB_own_seed2021_20261124/train/model_final \
  --output outputs/prior_baseline/benchmark_studyB_own_zero_shot.json --device cpu
```

Modelo publicado: [Chronos-2, nosso gerador, Estudo B](https://huggingface.co/mateuswiteck/tsfmxai-chronos2-own-study-b-seed2021), em repositório privado, commit Hugging Face `7db2f2397620b1cfef67b8def5bd531a8f1265c5`; os SHA-256 LFS dos dois `model.safetensors` coincidem com os locais. Na raiz ficam os pesos finais, `result.json`, `validation.jsonl`, a configuração e as duas avaliações; `independent_end/` contém o checkpoint de fim do primeiro estágio. `latest.pt`, a telemetria completa e o corpus de validação ficam apenas na pasta local ignorada.
