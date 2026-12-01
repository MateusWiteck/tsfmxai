# Estudo A: controle sem equation head no corpus Heaps 90% e ruído ×0,05

> **Este braço foi treinado SEM equation head e sem índice de canal** (Chronos-2
> sem modificação), no mesmo corpus do
> [braço com cabeça balanceada](prior_own_head_heaps90_noise005_study_a_20261130.md).
> É o controle que separa o efeito do gerador do efeito da cabeça.

## Pergunta e hipótese

O braço Heaps 90% + ruído ×0,05 com cabeça foi o melhor do Estudo A nos cinco
datasets, mas mudou o gerador e manteve a cabeça. Pergunta: quanto do ganho
vem do gerador e quanto da cabeça (com o índice de canal)? Hipótese, definida
antes da avaliação deste braço: se o ganho for do gerador, este controle fica
próximo do braço com cabeça e melhor que o braço sem cabeça do gerador
original (P50).

O contraste é exploratório, pelos mesmos motivos do braço com cabeça: o
gerador foi definido depois dos diagnósticos sintéticos e os dados de 2019
foram usados no desenvolvimento.

## Configuração e proveniência

- Configuração: [`configs/experiments/prior_baseline_heaps90_noise005.json`](../../../configs/experiments/prior_baseline_heaps90_noise005.json). É a configuração do braço com cabeça sem o índice de canal (`backbone_channel_embedding: false`), como nos outros braços sem cabeça. SHA-256 na VM `37e1c4a8b60badf17f1ae15c8f9f235537afa022cfac186b5808edb949d25cf8` (finais de linha LF).
- Treino: braço `own`, estudo `controlled`, sem `--equation-head`. Seed `2021`, batch 16, seis canais, contexto 96, horizonte 96, Chronos-2 com pesos aleatórios, 119.477.664 parâmetros.
- **Corpus:** o mesmo do braço com cabeça, reaproveitado sem nova preparação (7.126.928 janelas, manifesto SHA-256 `6d3aa984350be5e63578bf9a1c969fa8a361eee5687d94af2094316aebe7f283`). Os alvos do teacher gravados no corpus são ignorados. A assinatura registra `corpus_equation_head: true` (permitido a partir do commit `e84539d`). As janelas e a ordem dos batches são as mesmas dos dois braços.
- **Código e ambiente:** `tsfmxai` commit `e84539da1671849a84795f595b5c9f3cc361e3e3`, sem arquivos rastreados modificados. Chronos `10afa9ebe016e514f9d7dc1aa873f66af57e116b`. Python 3.11.18, torch 2.6.0+cu124.
- **Máquina:** VM02, RTX 4070, i5-12400F. O `contention.log` (758 amostras) só mostra o nosso processo na GPU.
- **Período:** lançado em 2026-11-30 14:29Z, treino de 14:44Z a 2026-12-01 03:21Z, sem interrupção.
- **Artefatos:** `outputs/prior_baseline/studyA_own_heaps90_noise005_nohead_seed2021_20261130/`, ignorado pelo Git, sem o corpus (48 GB, na VM02); `corpus_manifest.json` copiado. Os 24 arquivos de `SHA256SUMS.remote` foram recalculados localmente e conferem.

## Resultados observados

| Medida | Sem cabeça (este) | Com cabeça balanceada |
|---|---:|---:|
| Parada | `data_exhausted` | `data_exhausted` |
| Updates independente / correlacionado | 346.996 / 98.437 | 346.996 / 98.437 |
| Tempo de treino | 45.448,3 s (12,62 h) | 46.040,6 s (12,79 h) |
| Espera por batches | 28,6 s | 32,9 s |
| Pico de VRAM alocada | 2,80 GiB | 2,79 GiB |

**Validação sintética, mesmo corpus de validação nos dois braços** (64
exemplos por estágio). Perda de previsão (quantis):

| Último ponto do estágio | Sem cabeça | Com cabeça |
|---|---:|---:|
| Independente (update 346.996) | 5,002 | 5,036 |
| Correlacionado (update 445.000) | 4,982 | 4,987 |

No dado sintético a cabeça não melhora a previsão.

## Avaliação zero-shot

Mesmo protocolo dos outros braços: CPU local, média geométrica entre canais do
MAE dividido pelo MAE do seasonal naive de 24 h. Sem índice de canal, os
datasets de mais de seis canais entram inteiros, sem ajuste. Saídas:

- **2019 (exploratório):** `outputs/prior_baseline/studyA_nohead_heaps90_real_2019_exploratory.json`, SHA-256 `5ee4c82c7775ff25e4270515dd75fe5be4ac2ce2781624d243eeaf13698a62fd`.
- **ETTh1, ETTh2 e Weather:** `outputs/prior_baseline/benchmark_studyA_nohead_heaps90_zero_shot.json`, SHA-256 `ed86b9c43c52f240ee13327326f0695aec336c9653e916abdf188776c2f1e1ea`.
- **Só os 6 primeiros canais:** `outputs/prior_baseline/benchmark_first6_studyA_nohead_heaps90.json`, SHA-256 `91683c6574b6d1ef2b559cd299454ea6c1460ab525c22cf4c0e3d0a1f4cd1e4d`.
- **Ordem dos canais** (ordem fornecida + 8 permutações, seed 2021): `outputs/prior_baseline/channel_permutations_studyA_nohead_heaps90.json`, SHA-256 `4ed7fe5d5a398b73ca93bb98c7d038945b25a278a5d764c2c8f2858c5af1aed0`.

Todos os canais. Entre parênteses, quantos canais batem o seasonal naive:

| Modelo (Estudo A) | Ibirapuera (5) | Bahia (4) | ETTh1 (7) | ETTh2 (7) | Weather (21) |
|---|---:|---:|---:|---:|---:|
| LMC | 1,0175 (3) | 1,2390 (1) | 1,0801 (2) | 1,0398 (1) | 1,0408 (15) |
| Nosso (P50), gerador original, sem cabeça | 0,9265 (4) | 1,1417 (2) | 0,9752 (5) | 0,9522 (6) | 0,9645 (18) |
| **Heaps 90% + ruído ×0,05, sem cabeça** | 0,8882 (5) | 1,1510 (2) | 0,9778 (5) | 0,9402 (7) | 0,9252 (18) |
| Heaps 90% + ruído ×0,05, cabeça balanceada | **0,8645** (5) | **1,1278** (2) | **0,9742** (5) | **0,9259** (7) | **0,9243** (18) |

Só com os 6 primeiros canais: 0,992 no ETTh1, 0,933 no ETTh2 e 0,923 no
Weather. O braço com cabeça tem 0,986, 0,918 e 0,946.

Variação do MAE deste braço (média geométrica das razões por canal; entre
parênteses, canais com erro menor). Arquivo
`outputs/equation_head_diagnostics/comparison/real_data_contrasts_heaps90_nohead.txt`,
SHA-256 `d744e5db294180d13c53ce6209abbd8366b25a0871aa416d54d52aa606e99a6d`:

| Contra | Ibirapuera | Bahia | ETTh1 | ETTh2 | Weather |
|---|---:|---:|---:|---:|---:|
| Mesmo gerador, com cabeça | +2,7% (2/5) | +2,1% (0/4) | +0,4% (3/7) | +1,5% (2/7) | +0,1% (14/21) |
| Gerador original, sem cabeça (P50) | −4,1% (5/5) | +0,8% (2/4) | +0,3% (2/7) | −1,3% (3/7) | −4,1% (17/21) |
| LMC | −12,7% (5/5) | −7,1% (3/4) | −9,5% (7/7) | −9,6% (6/7) | −11,1% (20/21) |

**Ordem dos canais (2019):** sem índice de canal, o modelo é invariante à
ordem; as nove ordens dão o mesmo valor (0,8882 no Ibirapuera, 1,1510 na
Bahia) a menos de 10⁻⁸.

## Interpretação

**O gerador explica a maior parte do ganho no Ibirapuera, no ETTh2 e no
Weather.** Sem cabeça, o gerador novo reduz o erro em relação ao gerador
original (P50) em 4,1% no Ibirapuera e no Weather e 1,3% no ETTh2. Na Bahia e
no ETTh1 fica 0,3–0,8% pior que o P50.

**A cabeça com índice de canal acrescenta um ganho pequeno e consistente no
sinal.** Com o mesmo corpus, o braço com cabeça tem erro menor nos cinco
datasets: 2,7% no Ibirapuera, 2,0% na Bahia, 1,5% no ETTh2, 0,4% no ETTh1 e
0,1% no Weather. No Weather só 7 dos 21 canais melhoram, e com só os 6
primeiros canais o braço sem cabeça é melhor (0,923 contra 0,946). Esse
contraste mede cabeça e índice de canal juntos, e a perda sintética de
previsão é praticamente igual nos dois braços.

**Hipótese:** confirmada em parte. O controle fica entre o P50 e o braço com
cabeça. O ganho sobre o LMC continua grande sem a cabeça (7–13%).

**Limites**
- Uma seed, sem intervalos pareados; diferenças de 0,1–0,4% estão dentro do que outras seeds podem mudar.
- O contraste com cabeça muda cabeça e índice de canal ao mesmo tempo.
- O gerador foi definido depois dos diagnósticos, e os dados de 2019 foram usados no desenvolvimento.

## Reprodução

Na revisão `e84539d`, a partir da raiz, com o corpus do braço com cabeça
(`outputs/a_head_h90/corpus` no exemplo do registro daquele braço). Lançador
usado: `experiments_local/main_studies/launch_studyA_nohead_reuse.sh`.

```bash
python scripts/run_prior_baseline.py train \
  --config configs/experiments/prior_baseline_heaps90_noise005.json --study controlled \
  --arm own --corpus outputs/a_head_h90/corpus --output outputs/a_nohead_h90/train --device cuda
```

Avaliação local, com `M=outputs/prior_baseline/studyA_own_heaps90_noise005_nohead_seed2021_20261130/train/model_final`
e `D=outputs/real_world_evaluation`:

```bash
python scripts/evaluate_real_2019.py --air $D/ibirapuera.tsv --energy $D/brazil_power.zip \
  --model own_h90_nohead_a=$M --output outputs/prior_baseline/studyA_nohead_heaps90_real_2019_exploratory.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir $D --model own_h90_nohead_a=$M \
  --output outputs/prior_baseline/benchmark_studyA_nohead_heaps90_zero_shot.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir $D --model own_h90_nohead_a=$M --first-channels 6 \
  --output outputs/prior_baseline/benchmark_first6_studyA_nohead_heaps90.json --device cpu
python scripts/evaluate_channel_permutations.py --air $D/ibirapuera.tsv --energy $D/brazil_power.zip \
  --model own_h90_nohead_a=$M --output outputs/prior_baseline/channel_permutations_studyA_nohead_heaps90.json --device cpu
```

As variações por canal foram calculadas a partir dos MAE por canal desses
arquivos e dos arquivos dos outros braços, com a média geométrica das razões
por canal.

Modelo publicado: [Chronos-2 sem cabeça, Heaps 90% e ruído ×0,05, Estudo A](https://huggingface.co/mateuswiteck/tsfmxai-chronos2-own-heaps90-noise005-nohead-study-a-seed2021), repositório privado, commit Hugging Face `d207d40da1a55b56438d0fe49d16ef85f0fefb11`; os SHA-256 LFS dos pesos coincidem com os locais. Na raiz ficam os pesos finais, `result.json`, `validation.jsonl`, `corpus_manifest.json`, a configuração (versão LF) e as quatro avaliações; `independent_end/` contém o checkpoint de fim do primeiro estágio.
