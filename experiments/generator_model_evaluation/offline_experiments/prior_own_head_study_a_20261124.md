# Estudo A: Chronos-2 com equation head, treinado com o nosso gerador

## Pergunta e hipótese

Este é o braço "nosso + cabeça" do Estudo A (mesma exposição). Ele recebe as
mesmas 7.126.928 janelas do braço sem cabeça (o P50 de
[`preliminary_hybrid_20261121.md`](preliminary_hybrid_20261121.md)) e, além
da previsão, aprende a prever o embedding da equação de cada canal AST, dado
por um teacher congelado. Pergunta: aprender a equação melhora a previsão
zero-shot? Hipótese: o MAE fica menor que o do P50. O contraste mede a cabeça e
o índice de canal juntos. É um experimento de treino por script, não um
notebook executado.

## Configuração e proveniência

- Configuração: [`configs/experiments/prior_baseline_frozen_head.json`](../../../configs/experiments/prior_baseline_frozen_head.json), SHA-256 `35cc4edb3f139422893e3e9a2b8726ed95041085e644e290f697733777a495cf`, igual ao gravado em `launch_info.txt`. Ela difere do braço sem cabeça só pelo índice de canal (`backbone_channel_embedding`, 6 posições).
- Braço `own`, estudo `controlled`, `--equation-head`, pesos das perdas auxiliares 1,0 e 1,0. Seed global `2021`, batch 16, seis canais, contexto 96, horizonte 96, Chronos-2 iniciado com pesos aleatórios.
- **Teacher:** o release local `teacher_release_six_series_mixed/models` (variante `transformer_skeleton`, encoder SHA-256 `6fc52c2d826f3d48025e31e7e546999ae240cc9d5ddc03f51401bdda4de6181f`, `on_overflow` `raise`). É o canonicalizador treinado no corpus misto. Em 2026-11-25 ele foi publicado, com os mesmos pesos, em [`mateuswiteck/tsfmxai-canonicalization-encoder-decoder`](https://huggingface.co/mateuswiteck/tsfmxai-canonicalization-encoder-decoder/tree/9875bc3aa47d22fdbdc85abe93020578f4783aa1), revisão `9875bc3aa47d22fdbdc85abe93020578f4783aa1`; o SHA-256 LFS do encoder publicado é o mesmo, e o teacher carrega dessa revisão com a verificação do codec. Só os READMEs do release foram corrigidos antes da publicação (links e título).
- Corpus preparado antes do treino (CPU, 20.099 s = 5,58 h, fora do relógio): 445.433 batches; 21.382.625 canais AST e 21.378.943 KernelSynth (fração 0,49996). Alvos do teacher em **100%** dos canais AST: Shao–Wu 14.255.481, Jacobian 3.563.761, Heaps 3.563.383, nenhum mascarado (`corpus_manifest.json`). As janelas são as do P50, exceto pelos últimos bits dos canais KernelSynth nos lotes que o P50 gerou antes de sua retomada (ver o registro do P50).
- `tsfmxai` commit `6a48e779a62852a8e743c15acc0f4447d463a440`, clone limpo `~/mateus_witeck/tsfmxai_main` (zero arquivos rastreados modificados); Chronos `10afa9ebe016e514f9d7dc1aa873f66af57e116b`.
- VM02: RTX 4070 (12 GB), driver 550.144.03, i5-12400F; Python 3.11.18. A GPU ficou livre por 15 minutos antes do treino (início 2026-11-24 09:42Z).
- Artefatos locais ignorados pelo Git: `outputs/prior_baseline/studyA_own_head_seed2021_20261124/` (sem o corpus de 48 GB, que ficou na VM02). Os 27 arquivos de `SHA256SUMS.remote` foram recalculados localmente: 27 correspondências, zero falhas.

## Resultados observados

| Medida | Valor |
|---|---:|
| Parada | `data_exhausted` |
| Updates independente / correlacionado | 346.996 / 98.437 |
| Janelas expostas | 7.126.928 |
| Tempo de treino | 45.987,5 s (12,77 h), contra 12,97 h do P50 |
| Espera observada por batches | 32,4 s |
| Pico de VRAM alocada | 3.005.798.912 bytes (2,80 GiB) |

Última validação sintética (64 exemplos do próprio gerador):

| Estágio | Update | Loss | MAE | Perda do esqueleto | Perda de log σ | \|σ̂/σ − 1\| |
|---|---:|---:|---:|---:|---:|---:|
| Independente | 346.996 | 7,0961 | 0,2648 | 0,0085 | 0,0197 | 0,1058 |
| Correlacionado | 445.000 | 6,9910 | 0,2425 | 0,0087 | 0,0228 | 0,1366 |

No estágio independente, o mínimo da loss foi 7,0897 no update 302.500 (alta
de 0,09% até o fim). São 179 registros em `train/validation.jsonl`.

## Avaliação zero-shot

Avaliação local em CPU, sem ajuste em dados reais, 96 h de contexto e 96 h de
previsão, nas mesmas origens dos outros braços. Métrica: média geométrica,
entre os canais de cada dataset, do MAE dividido pelo MAE do seasonal naive de
24 h; abaixo de 1 é melhor. Entre parênteses, canais que batem o seasonal naive.

- **2019 (exploratório):** `scripts/evaluate_real_2019.py`, 255 origens no Ibirapuera e 357 na Bahia, canais na ordem fornecida. Saída `outputs/prior_baseline/studyA_head_real_2019_exploratory.json`, SHA-256 `273a339ba62ab8f533f7c577f95b287d3c6c4745ba3032833181433ebdef6f83`.
- **ETTh1, ETTh2, Weather:** `scripts/evaluate_benchmark_datasets.py --pad-channel-index`, protocolo de [`benchmark_datasets_zero_shot_20261122.md`](benchmark_datasets_zero_shot_20261122.md). O índice tem só 6 posições treinadas, e esses datasets têm 7 e 21 canais. Como nos outros modelos, todos os canais entram num único grupo; a partir do 7º, o canal recebe embedding de índice zero, isto é, entra sem índice, como no Chronos-2 sem modificação (`pad_channel_index`). Esta regra foi decidida só depois de o modelo recusar grupos maiores que 6, e é **exploratória**. Saída `outputs/prior_baseline/benchmark_studyA_head_zero_shot.json`, SHA-256 `68dc7bceac4bc1976729723673f766858498013feea3706f4fd3d081811f4a1b`.
- **Ordem dos canais:** `scripts/evaluate_channel_permutations.py`, ordem fornecida mais 8 permutações sorteadas com seed 2021 (fixadas antes de ver o resultado), nos dois datasets de 2019. O P50 entrou como controle sem índice. Saída `outputs/prior_baseline/channel_permutations_studyA_head.json`, SHA-256 `8bf4d84f79cfb9d560e1fdd437920fbaeff74f3c0e7779ed5a8742a9450c5455`.

| Modelo (Estudo A) | Ibirapuera (5) | Bahia (4) | ETTh1 (7) | ETTh2 (7) | Weather (21) |
|---|---:|---:|---:|---:|---:|
| LMC | 1,0175 (3) | 1,2390 (1) | 1,0801 (2) | 1,0398 (1) | 1,0408 (15) |
| Nosso (P50) | 0,9265 (4) | 1,1417 (2) | 0,9752 (5) | 0,9522 (6) | 0,9645 (18) |
| **Nosso + cabeça** | **0,9184** (5) | **1,1321** (2) | **0,9743** (5) | 0,9620 (6) | 0,9707 (16) |

Variação do MAE do braço com cabeça (média geométrica das razões por canal) e
canais com erro menor:

| Contra | Ibirapuera | Bahia | ETTh1 | ETTh2 | Weather |
|---|---:|---:|---:|---:|---:|
| Nosso sem cabeça (P50) | −0,9% (4/5) | −0,8% (3/4) | −0,1% (4/7) | +1,0% (1/7) | +0,6% (10/21) |
| LMC | −9,7% | −8,6% | −9,8% (7/7) | −7,5% (6/7) | −6,7% (21/21) |

**Sensibilidade à ordem dos canais (2019):** nas 9 ordens, o braço com cabeça
vai de 0,9181 a 0,9188 no Ibirapuera e de 1,1321 a 1,1330 na Bahia, uma
amplitude de até 0,08%. O controle sem índice varia só na oitava casa decimal
(arredondamento numérico).

MAE por canal no 2019: Ibirapuera O3 11,9200 ppbv, NO 9,5207 ppbv, NO2 7,9307
ppbv, CO 0,2099 ppmv, PM2.5 7,6976 µg/m³; Bahia demanda 217,5237 MW, vento
0,0931, solar 0,0397, afluência 102,6855 MWh. WAPE e RMSE estão nos JSONs.

## Interpretação

Com a mesma exposição, aprender a equação de cada canal deixa a previsão
praticamente igual à do braço sem cabeça: melhora menos de 1% nos dois datasets
de 2019 e empata, com sinais mistos, nos três benchmarks (de −0,1% a +1,0%).
Diferenças dessa ordem estão dentro do que uma seed diferente poderia mudar, e
ainda não há intervalo. O braço com cabeça continua 7% a 10% melhor que o LMC
nos cinco datasets. A cabeça aprende o alvo no sintético (perda do esqueleto
0,009) e o índice de canal quase não torna a previsão dependente da ordem dos
canais reais.

**Limites**
- Uma seed; os intervalos pareados por blocos temporais não foram calculados.
- 2019 é desenvolvimento; a regra de índice zero para mais de 6 canais é exploratória.
- O contraste mede a cabeça e o índice de canal juntos.
- O run usou a cópia local do teacher; a revisão publicada `9875bc3` tem o mesmo encoder (SHA-256 igual).

## Reprodução

Na revisão e ambiente acima, a partir da raiz (o lançador usado foi
`experiments_local/main_studies/launch_studyA_head.sh`):

```bash
python scripts/run_prior_baseline.py prepare \
  --config configs/experiments/prior_baseline_frozen_head.json --arm own \
  --corpus outputs/a_head/corpus --equation-head --teacher-source TEACHER_MODELS_DIR
python scripts/run_prior_baseline.py train \
  --config configs/experiments/prior_baseline_frozen_head.json --study controlled \
  --arm own --corpus outputs/a_head/corpus --output outputs/a_head/train --device cuda \
  --equation-head --teacher-source TEACHER_MODELS_DIR
```

Avaliação local, com `M=outputs/prior_baseline/studyA_own_head_seed2021_20261124/train/model_final`:

```bash
python scripts/evaluate_real_2019.py --air outputs/real_world_evaluation/ibirapuera.tsv \
  --energy outputs/real_world_evaluation/brazil_power.zip --model own_head_a=$M \
  --output outputs/prior_baseline/studyA_head_real_2019_exploratory.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir outputs/real_world_evaluation \
  --model own_head_a=$M --pad-channel-index \
  --output outputs/prior_baseline/benchmark_studyA_head_zero_shot.json --device cpu
python scripts/evaluate_channel_permutations.py --air outputs/real_world_evaluation/ibirapuera.tsv \
  --energy outputs/real_world_evaluation/brazil_power.zip --model own_head_a=$M \
  --model p50_control=outputs/prior_baseline/preliminary_p50_seed2021_20261121/train/model_final \
  --output outputs/prior_baseline/channel_permutations_studyA_head.json --device cpu
```

Modelo publicado: [Chronos-2 + equation head, Estudo A](https://huggingface.co/mateuswiteck/tsfmxai-chronos2-own-head-study-a-seed2021), em repositório privado, commit Hugging Face `a2937d52ac24a6790f24159fd57923d902b7d0d9`; os SHA-256 LFS dos pesos e das cabeças coincidem com os locais. Na raiz ficam os pesos finais, `auxiliary_heads.pt`, `result.json`, `validation.jsonl`, `corpus_manifest.json`, a configuração e as três avaliações; `independent_end/` contém o checkpoint de fim do primeiro estágio.
