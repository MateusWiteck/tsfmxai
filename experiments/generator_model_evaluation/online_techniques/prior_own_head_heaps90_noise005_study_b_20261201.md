# Estudo B: equation head balanceada com gerador Heaps 90% e ruído ×0,05

> **Este braço foi treinado COM a equation head** (cronograma balanceado) e com
> o índice de canal, no gerador Heaps 90% + ruído ×0,05, com 10 h de máquina e
> dados gerados durante o treino. Não há braço sem cabeça com este gerador no
> Estudo B.

## Pergunta e hipótese

No Estudo A, o gerador Heaps 90% + ruído ×0,05 com a cabeça balanceada foi o
melhor braço nos cinco datasets
([registro](../offline_experiments/prior_own_head_heaps90_noise005_study_a_20261130.md)),
e o controle sem cabeça mostrou que a maior parte do ganho vem do gerador
([registro](../offline_experiments/prior_own_heaps90_noise005_nohead_study_a_20261201.md)).
Pergunta: o ganho se mantém com orçamento de tempo (Estudo B), em que a
geração entra no relógio? Hipótese: sim, porque o gerador novo não é mais caro
por janela que o original.

O braço foi definido depois dos diagnósticos sintéticos e do resultado do
Estudo A, por isso os contrastes são **exploratórios**. O contraste com os
outros braços do Estudo B muda gerador e cabeça ao mesmo tempo, exceto contra
a cabeça balanceada, que difere só no gerador.

## Configuração e proveniência

- **Configuração:** [`configs/experiments/prior_baseline_head_heaps90_noise005.json`](../../../configs/experiments/prior_baseline_head_heaps90_noise005.json), SHA-256 `e0ea11d3cbe06764ac38bd6a1038b2733b212c3997c8ded065229248c25681da` (a mesma do braço do Estudo A), `time_hours` 10.
- **Treino:** braço `own`, estudo `time`, `--equation-head --embedding-schedule balanced` (τ = relógio ativo / 10 h). Seed 2021, batch 16, seis canais, contexto 96, horizonte 96, Chronos-2 com pesos aleatórios e índice de canal.
- **Teacher:** o mesmo release dos outros braços com cabeça (encoder `6fc52c2d…`, revisão HF `9875bc3`), cópia em `~/mateus_witeck/teacher_release_six_series_mixed/models` na VM03.
- **Código:** `tsfmxai` commit `e84539da1671849a84795f595b5c9f3cc361e3e3`, sem arquivos rastreados modificados. Chronos `10afa9eb…`, TimePFN `e11d5c29…`, Python 3.11.18.
- **Máquina:** VM03, RTX 4070 (driver 560.35.03), i5-13400F. O `contention.log` (600 amostras) só mostra o nosso processo na GPU.
- **Período:** lançado em 2026-12-01 02:00Z. A espera de 15 min de GPU livre foi pulada a pedido do usuário (a GPU estava sem processos desde o lançamento; registrado no `STATUS`). Treino de 02:01:12Z a 12:01:22Z, sem interrupção.
- **Artefatos:** `outputs/prior_baseline/studyB_own_head_balanced_heaps90_noise005_seed2021_20261130/`, ignorado pelo Git. Os 26 arquivos de `SHA256SUMS.remote` conferem localmente, inclusive o `latest.pt` (o hash do próprio `SHA256SUMS.remote`, listado nele por engano, não confere).

## Resultados observados

| Medida | Heaps 90% + ruído ×0,05 | Balanceado (gerador original) |
|---|---:|---:|
| Parada | `budget_elapsed` | `budget_elapsed` |
| Updates independente / correlacionado | 232.341 / 66.388 | 237.658 / 66.531 |
| Updates totais | 298.729 | 304.189 |
| Janelas vistas | 4.779.664 | 4.867.024 |
| Espera por batches | 9,7% do relógio | 9,2% |
| Pico de VRAM alocada | 2,80 GiB | 2,80 GiB |

Alvos do teacher: Shao–Wu 9.561.137, Heaps 4.298.399, Jacobiano 479.079
canais, nenhum mascarado.

**Validação sintética** no corpus de validação deste run (64 exemplos por
estágio; difere do corpus de validação do braço do Estudo A, então os números
não se comparam diretamente):

| Último ponto do estágio | Cosseno | Previsão | log σ | \|σ̂/σ − 1\| |
|---|---:|---:|---:|---:|
| Independente (update 232.341) | 0,647 | 5,146 | 0,0973 | 0,264 |
| Correlacionado (update 297.500) | 0,648 | 5,064 | 0,0991 | 0,448 |

## Recuperação de esqueletos

`scripts/check_head_skeleton_retrieval.py --config configs/experiments/prior_baseline_head_heaps90_noise005.json`,
split 7, 4.760 canais AST do gerador novo, 3.568 esqueletos distintos
(acaso 0,03%, esqueleto mais frequente 0,27%). Saída
`outputs/equation_head_diagnostics/head_skeleton_retrieval_studyB_heaps90gen.json`,
SHA-256 `675c8ac37903e54394359f58dd3503a451be76fc1148fffd61a5de9112970f00`.

| Cabeça | Top-1, todos | Top-5, todos | Rank mediano | Top-1, r < 0,5 (3.419 canais) |
|---|---:|---:|---:|---:|
| Estudo B, balanceada (gerador original) | 3,4% | 13,0% | 249,5 | 4,1% |
| **Estudo B, Heaps 90%** | 5,8% | 18,5% | 93 | 7,6% |
| Estudo A, Heaps 90% (registro do Estudo A) | 6,9% | 20,5% | 85 | 8,9% |

Como no Estudo A, a cabeça continua sem identificar o esqueleto.

## Avaliação zero-shot

Protocolo de sempre: CPU local, média geométrica entre canais do MAE dividido
pelo MAE do seasonal naive de 24 h. Saídas:

- **2019:** `outputs/prior_baseline/studyB_head_heaps90_real_2019_exploratory.json`, SHA-256 `28c7ad1e761e977bbdd6c03a749fe1f32dd0746a99724b0bca5e16209f573eb5`.
- **Todos os canais, índice zero a partir do 7º:** `benchmark_studyB_head_heaps90_zero_shot.json`, SHA-256 `edeae884832442055644f5c4b7a94259834fe19c96dc68ce051a30a55e60ca31`.
- **Só os 6 primeiros canais:** `benchmark_first6_studyB_head_heaps90.json`, SHA-256 `c372f22a4ab9b2c3ef230f75c941aa1ee47d9ba9c47fdae8dda3970705d925d6`.
- **Ordem dos canais:** `channel_permutations_studyB_head_heaps90.json`, SHA-256 `ddcb3435aa3725f31233158affeb8e62b66675bbf4199dbea2f6bd1d2e4db6c0`.

**Só os 6 primeiros canais** (todo canal tem índice treinado). Ibirapuera e
Bahia têm no máximo 6 canais, então valem para as duas tabelas:

| Modelo (Estudo B) | Ibirapuera (5) | Bahia (4) | ETTh1 (6) | ETTh2 (6) | Weather (6) |
|---|---:|---:|---:|---:|---:|
| LMC | 0,9584 | 1,1800 | 1,043 | 0,989 | 0,967 |
| Nosso | 0,9364 | 1,1529 | 0,998 | 0,963 | **0,928** |
| Nosso + cabeça, peso 1 | 0,9497 | 1,1344 | 0,993 | 0,952 | 0,938 |
| Nosso + cabeça, balanceada | 0,9338 | **1,1156** | 0,990 | 0,956 | 0,929 |
| **Heaps 90% + cabeça balanceada** | **0,8744** (5) | 1,1487 (2) | **0,984** (4) | **0,929** (6) | 0,932 (6) |

**Todos os canais** (índice zero a partir do 7º canal no braço com cabeça):

| Modelo (Estudo B) | ETTh1 (7) | ETTh2 (7) | Weather (21) |
|---|---:|---:|---:|
| LMC | 1,025 | 0,985 | 1,022 |
| Nosso | 0,985 | 0,966 | 0,975 |
| Nosso + cabeça, peso 1 | 0,979 | 0,960 | 0,983 |
| Nosso + cabeça, balanceada | 0,979 | 0,965 | 0,974 |
| **Heaps 90% + cabeça balanceada** | **0,972** (5) | **0,938** (7) | **0,917** (18) |

Variação do MAE deste braço (média geométrica das razões por canal; entre
parênteses, canais com erro menor). Arquivo
`outputs/equation_head_diagnostics/comparison/real_data_contrasts_heaps90_studyB.txt`,
SHA-256 `b87eb2aedab5afd1d71e3548453aad42312560edf48c49b80fbd5937dc27abd0`.

| Contra | Ibirapuera | Bahia | ETTh1 (6 / todos) | ETTh2 (6 / todos) | Weather (6 / todos) |
|---|---:|---:|---:|---:|---:|
| Cabeça balanceada, gerador original | −6,4% (4/5) | +3,0% (0/4) | −0,7% / −0,7% | −2,9% / −2,8% | +0,3% (2/6) / −5,8% (16/21) |
| Nosso sem cabeça | −6,6% (4/5) | −0,4% (2/4) | −1,4% / −1,3% | −3,5% / −2,8% | +0,4% (2/6) / −6,0% (18/21) |
| LMC | −8,8% (5/5) | −2,7% (3/4) | −5,7% / −5,1% | −6,1% / −4,8% | −3,7% (5/6) / −10,3% (19/21) |
| Mesmo braço no Estudo A | +1,2% (1/5) | +1,9% (0/4) | −0,2% / −0,2% | +1,1% / +1,3% | −1,5% / −0,8% |

**Ordem dos canais (2019):** nas 9 ordens, de 0,8741 a 0,8781 no Ibirapuera e de 1,1477 a 1,1506 na Bahia, amplitude de até 0,5%.

## Interpretação

**O ganho do gerador novo se mantém no Estudo B, com exceção da Bahia.**
Contra a cabeça balanceada do gerador original, que difere só no gerador, o
erro cai 6,4% no Ibirapuera, 2,8–2,9% no ETTh2 e 0,7% no ETTh1, e sobe 3,0% na
Bahia (nenhum dos 4 canais melhora). No Weather depende da tabela: com só os 6
primeiros canais fica empatado (+0,3%); com todos os canais cai 5,8%, ou seja,
o ganho vem dos canais 7 a 21, que entram com índice zero.

**O custo do gerador novo no relógio é pequeno.** O run fez 1,8% menos updates
que o balanceado do gerador original (298.729 contra 304.189) e esperou por
dados 9,7% do tempo, contra 9,2%.

**Contra o LMC do Estudo B**, o braço é melhor nos cinco datasets: 2,7% a 8,8%
na tabela de 6 canais e 4,8% a 10,3% nos benchmarks com todos os canais.

**Contra o mesmo braço no Estudo A**, com menos updates, fica 1,1–1,9% pior no
Ibirapuera, na Bahia e no ETTh2, e 0,2–1,5% melhor no ETTh1 e no Weather.

**Limites**
- Uma seed e nenhum intervalo pareado.
- Não há braço sem cabeça com este gerador no Estudo B; os contrastes com "Nosso" misturam gerador e cabeça.
- O braço foi definido depois dos diagnósticos e do resultado do Estudo A; 2019 é desenvolvimento.
- A regra de índice zero para mais de 6 canais é exploratória.
- A espera de GPU livre antes do início foi pulada; a GPU não tinha outro processo no lançamento nem durante o treino.

## Reprodução

Na revisão `e84539d`, a partir da raiz. Lançador usado:
`experiments_local/main_studies/launch_studyB_head_heaps90.sh` (o lançador do
Estudo B balanceado com a configuração trocada).

```bash
python scripts/run_prior_baseline.py train \
  --config configs/experiments/prior_baseline_head_heaps90_noise005.json --study time \
  --arm own --upstream experiments_local/TimePFN --output outputs/b_head_h90/train \
  --device cuda --equation-head --teacher-source TEACHER_MODELS_DIR --embedding-schedule balanced
```

Avaliação local, com `M=outputs/prior_baseline/studyB_own_head_balanced_heaps90_noise005_seed2021_20261130/train/model_final`
e `D=outputs/real_world_evaluation`:

```bash
python scripts/evaluate_real_2019.py --air $D/ibirapuera.tsv --energy $D/brazil_power.zip \
  --model own_head_h90_b=$M --output outputs/prior_baseline/studyB_head_heaps90_real_2019_exploratory.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir $D --model own_head_h90_b=$M --pad-channel-index \
  --output outputs/prior_baseline/benchmark_studyB_head_heaps90_zero_shot.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir $D --model own_head_h90_b=$M --first-channels 6 \
  --output outputs/prior_baseline/benchmark_first6_studyB_head_heaps90.json --device cpu
python scripts/evaluate_channel_permutations.py --air $D/ibirapuera.tsv --energy $D/brazil_power.zip \
  --model own_head_h90_b=$M --output outputs/prior_baseline/channel_permutations_studyB_head_heaps90.json --device cpu
PYTHONPATH=src python scripts/check_head_skeleton_retrieval.py --config configs/experiments/prior_baseline_head_heaps90_noise005.json \
  outputs/equation_head_diagnostics/head_skeleton_retrieval_studyB_heaps90gen.json \
  balanced_b=outputs/prior_baseline/studyB_own_head_balanced_seed2021_20261126/train \
  heaps90_b=outputs/prior_baseline/studyB_own_head_balanced_heaps90_noise005_seed2021_20261130/train
```

As variações por canal foram calculadas a partir dos MAE por canal desses
arquivos e dos arquivos dos outros braços, com a média geométrica das razões
por canal.

Modelo publicado: [Chronos-2 + equation head, Heaps 90% e ruído ×0,05, Estudo B](https://huggingface.co/mateuswiteck/tsfmxai-chronos2-own-head-heaps90-noise005-study-b-seed2021), repositório privado, commit Hugging Face `8976b7c03f20ab6bd12879e085f07d1b0a4e94aa`; os SHA-256 LFS dos pesos e das cabeças coincidem com os locais. Na raiz ficam os pesos finais, `auxiliary_heads.pt`, `result.json`, `validation.jsonl`, a configuração (versão LF) e as quatro avaliações; `independent_end/` contém o checkpoint de fim do primeiro estágio.
