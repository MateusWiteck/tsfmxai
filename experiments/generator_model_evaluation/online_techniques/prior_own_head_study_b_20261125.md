# Estudo B: Chronos-2 com equation head, nosso gerador, 10 horas de máquina

## Pergunta e hipótese

Este é o braço "nosso + cabeça" do Estudo B (tempo de máquina igual), o
contraste principal da cabeça. Ele roda o mesmo pipeline de
[`prior_own_study_b_20261124.md`](prior_own_study_b_20261124.md), mas o
modelo também aprende a prever o embedding da equação de cada canal AST, dado
por um teacher congelado que roda **dentro do relógio**. Pergunta: com as
mesmas 10 horas na mesma VM03, aprender a equação melhora a previsão
zero-shot, apesar do custo do teacher? Hipótese: MAE menor que o do braço sem
cabeça. O contraste mede a cabeça e o índice de canal juntos. É um experimento
de treino por script, não um notebook executado.

## Configuração e proveniência

- Configuração: [`configs/experiments/prior_baseline_frozen_head.json`](../../../configs/experiments/prior_baseline_frozen_head.json), SHA-256 `35cc4edb3f139422893e3e9a2b8726ed95041085e644e290f697733777a495cf`, igual ao gravado em `launch_info.txt`. É a mesma do braço A com cabeça ([`../offline_experiments/prior_own_head_study_a_20261124.md`](../offline_experiments/prior_own_head_study_a_20261124.md)).
- Braço `own`, estudo `time`, `--equation-head`, pesos auxiliares 1,0 e 1,0. Seed global `2021`, batch 16, seis canais, contexto 96, horizonte 96; estágios com 77,9008% e 22,0992% do tempo.
- **Teacher:** cópia do release local `teacher_release_six_series_mixed/models` da VM02 para a VM03; os hashes de todos os arquivos coincidem nas duas máquinas. Variante `transformer_skeleton`, encoder SHA-256 `6fc52c2d826f3d48025e31e7e546999ae240cc9d5ddc03f51401bdda4de6181f`. Publicado depois, com os mesmos pesos, em [`mateuswiteck/tsfmxai-canonicalization-encoder-decoder`](https://huggingface.co/mateuswiteck/tsfmxai-canonicalization-encoder-decoder/tree/9875bc3aa47d22fdbdc85abe93020578f4783aa1), revisão `9875bc3aa47d22fdbdc85abe93020578f4783aa1`.
- Antes do lançamento, um teste de fumaça em CPU (`--tiny`, 0,01 h, diretório temporário apagado depois) confirmou o caminho tempo + cabeça.
- `tsfmxai` commit `6a48e779a62852a8e743c15acc0f4447d463a440`, clone limpo `~/mateus_witeck/tsfmxai_main`; lançador `~/mateus_witeck/launchers/launch_studyB_head.sh` (cópia local em `experiments_local/main_studies/`), que difere de `launch_studyB_main.sh` só na configuração e nas flags da cabeça.
- VM03: RTX 4070 (12 GB), driver 560.35.03, i5-13400F; Python 3.11.18, PyTorch 2.6.0+cu124, 12 workers. Rodou depois do braço sem cabeça e sozinha na GPU: 15 minutos livres antes do início (2026-11-25 00:43:03Z), e as 600 amostras de `contention.log` não mostram processo de terceiros.
- Artefatos locais ignorados pelo Git: `outputs/prior_baseline/studyB_own_head_seed2021_20261125/`. Os 25 arquivos de `SHA256SUMS.remote` foram recalculados localmente: 25 correspondências, zero falhas.

## Resultados observados

| Medida | Nosso + cabeça | Nosso sem cabeça | LMC |
|---|---:|---:|---:|
| Parada | `budget_elapsed` | `budget_elapsed` | `budget_elapsed` |
| Updates independente / correlacionado | 237.599 / 67.408 | 258.109 / 73.329 | 241.898 / 58.093 |
| Updates totais | **305.007** | 331.438 | 299.991 |
| Janelas expostas | 4.880.112 | 5.303.008 | 4.799.856 |
| Tempo ativo | 36.003,6 s | 36.005,7 s | 36.012,3 s |
| Espera observada por batches | 3.319,1 s (**9,22%**) | 231,9 s (0,64%) | 4.264,2 s (11,84%) |
| Pico de VRAM alocada | 3.003.643.392 bytes | 3.006.546.944 bytes | 3.006.546.432 bytes |

O teacher roda no processo principal e entra no relógio, por isso a espera
sobe de 0,64% para 9,22% e a run faz 8% menos updates que o braço sem cabeça.
Ela ainda faz 1,7% mais updates que o LMC. Alvos do teacher em **100%** dos
canais AST: Shao–Wu 9.762.041, Jacobian 2.438.343, Heaps 2.439.448, nenhum
mascarado. Canais gerados: 14.639.832 AST e 14.640.840 KernelSynth.

Última validação sintética (64 exemplos do próprio gerador):

| Estágio | Update | Loss | MAE | Perda do esqueleto | Perda de log σ | \|σ̂/σ − 1\| |
|---|---:|---:|---:|---:|---:|---:|
| Independente | 237.599 | 7,1442 | 0,2700 | 0,0088 | 0,0187 | 0,1091 |
| Correlacionado | 305.000 | 7,0414 | 0,2475 | 0,0088 | 0,0278 | 0,1522 |

O mínimo do estágio independente foi 7,1435, no update 232.500 (alta de 0,01%).
São 123 registros em `train/validation.jsonl`.

## Avaliação zero-shot

Avaliação local em CPU, sem ajuste em dados reais, nas mesmas origens dos
outros braços. Métrica: média geométrica, entre os canais, do MAE dividido pelo
MAE do seasonal naive de 24 h; abaixo de 1 é melhor. Entre parênteses, canais
que batem o seasonal naive. Os protocolos são os do braço A com cabeça: 2019
com a ordem fornecida; benchmarks com `--pad-channel-index` (a partir do 7º
canal, embedding de índice zero, exploratório) e com `--first-channels 6`;
ordem dos canais com as mesmas 9 ordens (fornecida + 8 sorteadas, seed 2021).

| Saída em `outputs/prior_baseline/` | SHA-256 |
|---|---|
| `studyB_head_real_2019_exploratory.json` | `1106ee8f4298fe27b9a52db1ae41049f2f45604f36d5754e4535a4160305e432` |
| `benchmark_studyB_head_zero_shot.json` | `746a75499a3d2aa24fdac3e7be42032393ec1981c83957cd99ad6ba8409b2613` |
| `benchmark_first6_studyB_head.json` | `b1849e423ac953c6bac26f380276612f80aa90013a92bc544f077ed51bbb5adc` |
| `channel_permutations_studyB_head.json` | `17b8de88ce92577395bff64d1c18aa1fd43ec21b790b472df9391a6fc7fe53a7` |

| Modelo (Estudo B) | Ibirapuera (5) | Bahia (4) | ETTh1 (7) | ETTh2 (7) | Weather (21) |
|---|---:|---:|---:|---:|---:|
| LMC | 0,9584 (4) | 1,1800 (2) | 1,0246 (4) | 0,9852 (4) | 1,0222 (14) |
| Nosso | **0,9364** (4) | 1,1529 (2) | 0,9846 (5) | 0,9656 (6) | **0,9753** (17) |
| **Nosso + cabeça** | 0,9497 (4) | **1,1344** (2) | **0,9792** (5) | **0,9597** (6) | 0,9832 (16) |

Com só os seis primeiros canais: ETTh1 0,9926, ETTh2 0,9519 e Weather 0,9379,
contra 0,9980, 0,9625 e 0,9283 do braço sem cabeça e 1,0431, 0,9888 e 0,9670
do LMC (ver o adendo de
[`../offline_experiments/benchmark_datasets_zero_shot_20261122.md`](../offline_experiments/benchmark_datasets_zero_shot_20261122.md)).

Variação do MAE do braço com cabeça (média geométrica das razões por canal) e
canais com erro menor:

| Contra | Ibirapuera | Bahia | ETTh1 | ETTh2 | Weather |
|---|---:|---:|---:|---:|---:|
| Nosso sem cabeça (principal) | +1,4% (3/5) | −1,6% (3/4) | −0,6% (6/7) | −0,6% (2/7) | +0,8% (6/21) |
| LMC | −0,9% (4/5) | −3,9% (3/4) | −4,4% (6/7) | −2,6% (7/7) | −3,8% (19/21) |

**Ordem dos canais (2019):** nas 9 ordens, 0,9491 a 0,9503 no Ibirapuera e
1,1337 a 1,1348 na Bahia, amplitude de até 0,13%.

MAE por canal no 2019: Ibirapuera O3 11,9728 ppbv, NO 11,4109 ppbv, NO2 7,8333
ppbv, CO 0,2100 ppmv, PM2.5 7,6519 µg/m³; Bahia demanda 218,1983 MW, vento
0,0928, solar 0,0402, afluência 102,2453 MWh. O NO do Ibirapuera é o canal que
mais piora em relação ao braço sem cabeça (10,2082 ppbv). WAPE e RMSE estão
nos JSONs.

## Interpretação

No contraste principal, a cabeça empata com o braço sem cabeça: os sinais se
dividem (melhor na Bahia, no ETTh1 e no ETTh2; pior no Ibirapuera e no
Weather), sempre dentro de 1,6%. O mesmo padrão aparece no Estudo A. O custo do
teacher dentro do relógio (8% menos updates) não se traduz numa perda clara, e
o ganho de aprender a equação também não aparece na previsão. O braço com
cabeça continua melhor que o LMC nos cinco datasets, por 0,9% a 4,4%. A cabeça
aprende o alvo no sintético (perda do esqueleto 0,009, como no Estudo A), e a
ordem dos canais reais quase não muda a previsão.

**Limites**
- Uma seed; os intervalos pareados por blocos temporais não foram calculados.
- 2019 é desenvolvimento; a regra de índice zero acima de 6 canais é exploratória.
- O contraste mede a cabeça e o índice de canal juntos, e no Estudo B também o custo do teacher no relógio.

## Reprodução

Na revisão e ambiente acima, com GPU livre, a partir da raiz:

```bash
python scripts/run_prior_baseline.py train \
  --config configs/experiments/prior_baseline_frozen_head.json \
  --study time --arm own --upstream experiments_local/TimePFN \
  --output outputs/prior_b_own_head --device cuda \
  --equation-head --teacher-source TEACHER_MODELS_DIR
```

Avaliação local, com `M=outputs/prior_baseline/studyB_own_head_seed2021_20261125/train/model_final`:

```bash
python scripts/evaluate_real_2019.py --air outputs/real_world_evaluation/ibirapuera.tsv \
  --energy outputs/real_world_evaluation/brazil_power.zip --model own_head_b=$M \
  --output outputs/prior_baseline/studyB_head_real_2019_exploratory.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir outputs/real_world_evaluation \
  --model own_head_b=$M --pad-channel-index \
  --output outputs/prior_baseline/benchmark_studyB_head_zero_shot.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir outputs/real_world_evaluation \
  --model own_head_b=$M --first-channels 6 \
  --output outputs/prior_baseline/benchmark_first6_studyB_head.json --device cpu
python scripts/evaluate_channel_permutations.py --air outputs/real_world_evaluation/ibirapuera.tsv \
  --energy outputs/real_world_evaluation/brazil_power.zip --model own_head_b=$M \
  --output outputs/prior_baseline/channel_permutations_studyB_head.json --device cpu
```

Modelo publicado: [Chronos-2 + equation head, Estudo B](https://huggingface.co/mateuswiteck/tsfmxai-chronos2-own-head-study-b-seed2021), em repositório privado, commit Hugging Face `14dc6187add83a85896cad64450c224db1898459`; os SHA-256 LFS dos pesos e das cabeças coincidem com os locais. Na raiz ficam os pesos finais, `auxiliary_heads.pt`, `result.json`, `validation.jsonl`, a configuração e as quatro avaliações; `independent_end/` contém o checkpoint de fim do primeiro estágio. `latest.pt`, a telemetria e o corpus de validação ficam só na pasta local.
