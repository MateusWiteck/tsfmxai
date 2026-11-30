# Estudo A: equation head balanceada com gerador Heaps 90% e ruído ×0,05

> **Este braço foi treinado COM a equation head** (cronograma balanceado) e com
> o índice de canal. O controle no mesmo corpus **sem** cabeça e sem índice
> (`configs/experiments/prior_baseline_heaps90_noise005.json`) foi lançado em
> 2026-11-30 para separar o efeito do gerador do efeito da cabeça.

## Pergunta e hipótese

Os braços com equation head
([peso 1](prior_own_head_study_a_20261124.md) e
[peso balanceado](prior_own_head_balanced_study_a_20261126.md)) não recuperam o
esqueleto. O teste de recuperação mostrou que o acerto cai com a fração de
ruído r = σ da inovação / desvio do contexto, e que 66% dos canais do gerador
tinham r > 0,8. Este braço muda o **gerador** para reduzir essa fração e mantém
a cabeça e o cronograma balanceado:

- canais que leem só o próprio passado: Heaps com probabilidade 0,9 e Jacobiano com 0,1 (antes 0,5/0,5). Canais que leem outros canais continuam com Shao–Wu;
- σ da inovação ~ U(0,0005; 0,005), 20 vezes menor que U(0,01; 0,1).

Com essa configuração, a fração de canais com r > 0,8 cai de 0,65 para 0,19
(medida antes do treino, commit `efc2a80`).

Pergunta: com séries menos dominadas pelo ruído, a cabeça passa a identificar
o esqueleto? E o que muda na previsão zero-shot? Hipótese: o acerto de
recuperação sobe e a previsão em dados reais não piora.

O braço foi definido depois dos diagnósticos sintéticos e do teste de
recuperação das cabeças anteriores. Nenhum erro em dados reais entrou nessa
decisão, mas os contrastes deste braço são **exploratórios**. Como o gerador
mudou, o contraste com as outras cabeças mede gerador, corpus e cabeça juntos.
Não há braço sem cabeça com este gerador.

## Configuração e proveniência

- Configuração: [`configs/experiments/prior_baseline_head_heaps90_noise005.json`](../../../configs/experiments/prior_baseline_head_heaps90_noise005.json), SHA-256 `e0ea11d3cbe06764ac38bd6a1038b2733b212c3997c8ded065229248c25681da`. Difere de `prior_baseline_frozen_head.json` só em `own_noise_min`/`own_noise_max` e `own_self_only_treatment_probs`.
- Treino: braço `own`, estudo `controlled`, `--equation-head --embedding-schedule balanced` (345,6 até τ = 0,15, cosseno até 34,56 em τ = 0,5), peso de σ 1,0. Seed `2021`, batch 16, seis canais, contexto 96, horizonte 96, Chronos-2 com pesos aleatórios e índice de canal.
- **Corpus próprio:** 7.126.928 janelas, preparado fora do relógio em 21.254,9 s. Manifesto SHA-256 `6d3aa984350be5e63578bf9a1c969fa8a361eee5687d94af2094316aebe7f283`. Canais: 21.382.625 AST e 21.378.943 KernelSynth (fração 0,49996). Alvos do teacher para todos os canais AST, nenhum mascarado: Shao–Wu 14.255.481, Heaps 6.412.373, Jacobiano 714.771.
- **Teacher:** o mesmo release local das outras cabeças, encoder SHA-256 `6fc52c2d…6181f`, revisão HF `9875bc3`.
- **Código e ambiente:** `tsfmxai` commit `efc2a801d9ed69f6a5efef83a22bd7f7b723a51d`, sem arquivos rastreados modificados. Chronos `10afa9ebe016e514f9d7dc1aa873f66af57e116b`. Python 3.11.18, torch 2.6.0+cu124.
- **Máquina:** VM02, RTX 4070, i5-12400F. O `contention.log` (768 amostras) só mostra o nosso processo na GPU.
- **Período e interrupção:** preparação de 2026-11-27 01:05Z a 06:59Z, treino desde 07:14Z. A VM02 desligou em 2026-11-27 19:18Z, no update ~420.500, e só voltou em 2026-11-30. O treino foi retomado às 11:43Z a partir do checkpoint do update 420.000 (`--resume`, mesmo lançador e teacher), e terminou às 12:27Z. O `resume_events.jsonl` registra 563 updates refeitos, com os mesmos batches, e o tempo de treino cobrado (`elapsed_seconds`) conta só o trabalho até o checkpoint mais o trecho retomado.
- **Artefatos:** `outputs/prior_baseline/studyA_own_head_balanced_heaps90_noise005_seed2021_20261127/`, ignorado pelo Git, sem o corpus (48 GB, ainda na VM02; o `manifest.json` foi copiado). Os 30 arquivos de `SHA256SUMS.remote` foram recalculados localmente e conferem.

## Resultados observados

| Medida | Heaps 90% + ruído ×0,05 | Balanceado | Peso 1 |
|---|---:|---:|---:|
| Parada | `data_exhausted` | `data_exhausted` | `data_exhausted` |
| Updates independente / correlacionado | 346.996 / 98.437 | 346.996 / 98.437 | 346.996 / 98.437 |
| Tempo de treino | 46.040,6 s (12,79 h) | 46.129 s | 45.987,5 s |
| Espera por batches | 32,9 s | 32,4 s | 32,4 s |
| Pico de VRAM alocada | 2,79 GiB | 2,80 GiB | 2,80 GiB |

**Validação sintética, cada run no seu próprio corpus de validação** (64
exemplos por estágio). O corpus deste braço vem do gerador novo, por isso
esses números não são comparáveis diretamente com os das outras cabeças:

| Último ponto do estágio | Cosseno | Previsão | log σ | \|σ̂/σ − 1\| |
|---|---:|---:|---:|---:|
| Independente (update 346.996) | 0,655 | 5,036 | 0,0645 | 0,217 |
| Correlacionado (update 445.000) | 0,653 | 4,987 | 0,0930 | 0,427 |

**Avaliação cruzada nos mesmos dados.** `scripts/evaluate_head_validation.py`
avalia o checkpoint final de cada cabeça do Estudo A nos dois corpora de
validação: o do gerador original (o mesmo para peso 1 e balanceado) e o do
gerador novo. Os valores do próprio corpus reproduzem os do `validation.jsonl`.
Saída `outputs/equation_head_diagnostics/comparison/cross_evaluation_studyA.json`,
SHA-256 `cb7d226dcfad3bf1084ab49abc2291ad8d51e7427225cab85d248fa013745c2e`.
Estágio correlacionado:

| Checkpoint | Corpus original: cosseno | previsão | \|σ̂/σ − 1\| | Corpus novo: cosseno | previsão | \|σ̂/σ − 1\| |
|---|---:|---:|---:|---:|---:|---:|
| Peso 1 | 0,582 | **6,991** | 0,137 | 0,465 | 5,034 | 2,22 |
| Balanceado | **0,613** | 7,066 | **0,121** | 0,529 | 5,133 | 2,04 |
| Heaps 90% + ruído ×0,05 | 0,575 | 7,033 | 0,214 | **0,653** | **4,987** | **0,427** |

No estágio independente o padrão é o mesmo (corpus original: cosseno 0,590 /
0,625 / 0,568; corpus novo: 0,516 / 0,589 / 0,657). Cada cabeça é a melhor no
cosseno do seu próprio gerador. Na previsão sintética, a cabeça nova fica entre
as outras duas no corpus original e é a melhor no corpus novo. A cabeça de σ
não transfere: as cabeças antigas superestimam σ cerca de três vezes no
gerador de ruído baixo, e a nova erra 21% no gerador original (contra 12–14%).

Gráficos (gerados por `scripts/plot_head_losses.py`):

- `outputs/equation_head_diagnostics/comparison/head_losses_all_runs.png`: curvas de validação das cinco cabeças (Estudos A e B), cada uma no seu corpus;
- `outputs/equation_head_diagnostics/comparison/head_losses_cross_evaluation.png`: a avaliação cruzada acima.

## Recuperação de esqueletos

`scripts/check_head_skeleton_retrieval.py` (agora com `--config`) amostra
sistemas novos (split 7, fora do treino e da validação), 50 batches por
estágio, 4.760 canais AST, e mede o acerto top-1 contra uma galeria com uma
raiz do teacher por esqueleto distinto. Saídas
`outputs/equation_head_diagnostics/head_skeleton_retrieval_studyA_3heads.json`
(gerador original, SHA-256 `370462ad…eec2`; reproduz os números de peso 1 e
balanceado do registro anterior) e
`outputs/equation_head_diagnostics/head_skeleton_retrieval_studyA_heaps90gen.json`
(gerador novo, SHA-256 `a4a47703…9467`).

| Gerador da amostra | Esqueletos distintos | r > 0,8 | Top-1 peso 1 | Top-1 balanceado | Top-1 Heaps 90% | Top-5 Heaps 90% | Rank mediano Heaps 90% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 4.174 | 66% | 0,8% | **2,3%** | 2,0% | 7,1% | 196,5 |
| Heaps 90% + ruído ×0,05 | 3.568 | 19% | 1,8% | 4,0% | **6,9%** | 20,5% | 85 |

No gerador novo, nos 3.419 canais com r < 0,5, a cabeça nova acerta 8,9% (top-5
25,9%, rank mediano 60). O acaso dá 0,03% e o esqueleto mais frequente, 0,27%.

**A cabeça continua sem identificar o esqueleto.** Reduzir o ruído triplicou o
acerto no gerador próprio (2,3% → 6,9%), mas mais de 90% dos canais ainda são
atribuídos a outro esqueleto, mesmo quando o ruído é pequeno. O ruído explica
parte da falha; o resto vem da tarefa ou da cabeça (pooling de um vetor por
canal e alvo contínuo de 96 dimensões).

## Avaliação zero-shot

Mesmo protocolo das outras cabeças: CPU local, média geométrica entre canais
do MAE dividido pelo MAE do seasonal naive de 24 h. Saídas:

- **2019 (exploratório):** `outputs/prior_baseline/studyA_head_heaps90_real_2019_exploratory.json`, SHA-256 `c690b9e2d70fd1269b9dd350567c122a1352f68db2c2523b03e7e36a00607ec9`.
- **ETTh1, ETTh2 e Weather, índice zero a partir do 7º canal:** `outputs/prior_baseline/benchmark_studyA_head_heaps90_zero_shot.json`, SHA-256 `8137881e5cf68623c8a54939cd9f4023fdeac7e28a691477fc196d1ae523b7a7`.
- **Só os 6 primeiros canais:** `outputs/prior_baseline/benchmark_first6_studyA_head_heaps90.json`, SHA-256 `d10fbc4270e9d26d23db108d5fa65324a3ba2d0297be35d4065e4b0ebbb7882f`.
- **Ordem dos canais** (ordem fornecida + 8 permutações, seed 2021): `outputs/prior_baseline/channel_permutations_studyA_head_heaps90.json`, SHA-256 `056c0f6561c9cfdecae5462641943a82833b0e5e84f4b30456bab33cdd40990c`.

Todos os canais. Entre parênteses, quantos canais batem o seasonal naive:

| Modelo (Estudo A) | Ibirapuera (5) | Bahia (4) | ETTh1 (7) | ETTh2 (7) | Weather (21) |
|---|---:|---:|---:|---:|---:|
| LMC | 1,0175 (3) | 1,2390 (1) | 1,0801 (2) | 1,0398 (1) | 1,0408 (15) |
| Nosso (P50) | 0,9265 (4) | 1,1417 (2) | 0,9752 (5) | 0,9522 (6) | 0,9645 (18) |
| Nosso + cabeça, peso 1 | 0,9184 (5) | 1,1321 (2) | 0,9743 (5) | 0,9620 (6) | 0,9707 (16) |
| Nosso + cabeça, balanceado | 0,9111 (5) | 1,1293 (2) | 0,9764 (5) | 0,9670 (6) | 0,9745 (17) |
| **Heaps 90% + ruído ×0,05, cabeça balanceada** | **0,8645** (5) | **1,1278** (2) | **0,9742** (5) | **0,9259** (7) | **0,9243** (18) |

Só com os 6 primeiros canais: 0,986 no ETTh1, 0,918 no ETTh2 e 0,946 no
Weather. A cabeça balanceada tem 0,988, 0,963 e 0,930.

Variação do MAE deste braço (média geométrica das razões por canal). Entre
parênteses, canais com erro menor. Tabela completa em
`outputs/equation_head_diagnostics/comparison/real_data_contrasts_heaps90.txt`:

| Contra | Ibirapuera | Bahia | ETTh1 | ETTh2 | Weather |
|---|---:|---:|---:|---:|---:|
| Cabeça balanceada | −5,1% (4/5) | −0,1% (2/4) | −0,2% (3/7) | −4,3% (6/7) | −5,1% (13/21) |
| Cabeça de peso 1 | −5,9% (5/5) | −0,4% (2/4) | −0,0% (3/7) | −3,8% (5/7) | −4,8% (10/21) |
| Nosso sem cabeça (P50) | −6,7% (5/5) | −1,2% (3/4) | −0,1% (5/7) | −2,8% (3/7) | −4,2% (12/21) |
| LMC | −15,0% (5/5) | −9,0% (3/4) | −9,8% (7/7) | −11,0% (6/7) | −11,2% (20/21) |

**Sensibilidade à ordem dos canais (2019):** de 0,8641 a 0,8657 no Ibirapuera
e de 1,1277 a 1,1298 na Bahia, amplitude de até 0,2%.

## Interpretação

**Na previsão, este é o melhor braço do Estudo A até agora**, nos cinco
datasets. Os ganhos sobre o braço sem cabeça vão de 0,1% (ETTh1) a 6,7%
(Ibirapuera) e sobre o LMC de 9% a 15%. Em ETTh2 e Weather, que não foram
usados no desenvolvimento, a melhora é de 3% a 5% sobre todas as cabeças
anteriores. No Weather, porém, só 10 a 13 dos 21 canais melhoram, então o ganho
vem de parte dos canais.

**A causa provável é o gerador, não a cabeça.** As três cabeças têm a mesma
arquitetura, e a balanceada difere desta só no gerador. O ganho em dados reais
aparece junto com séries de ruído baixo e mais canais estabilizados por Heaps.
Sem um braço sem cabeça com este gerador, não dá para separar o efeito do
gerador do efeito da cabeça. Esse braço é o próximo contraste natural.

**Para explicar, a cabeça ainda não serve.** O acerto top-1 de esqueleto
subiu para 6,9% no gerador próprio, mas continua baixo mesmo nos canais de
ruído pequeno.

**Limites**
- Uma seed, sem intervalos pareados.
- O braço foi definido depois dos diagnósticos das cabeças anteriores, então é exploratório. Os dados de 2019 foram usados durante o desenvolvimento.
- O contraste com as outras cabeças muda gerador e corpus ao mesmo tempo.
- A regra de índice zero para mais de 6 canais é exploratória.
- O treino foi interrompido e retomado do checkpoint; 563 updates foram refeitos com os mesmos batches.

## Reprodução

Na revisão `efc2a80`, a partir da raiz. Lançador usado:
`experiments_local/main_studies/launch_studyA_head_balanced_prepare.sh` (prepara
o corpus e treina):

```bash
python scripts/run_prior_baseline.py prepare \
  --config configs/experiments/prior_baseline_head_heaps90_noise005.json --arm own \
  --corpus outputs/a_head_h90/corpus --equation-head --teacher-source TEACHER_MODELS_DIR
python scripts/run_prior_baseline.py train \
  --config configs/experiments/prior_baseline_head_heaps90_noise005.json --study controlled \
  --arm own --corpus outputs/a_head_h90/corpus --output outputs/a_head_h90/train --device cuda \
  --equation-head --teacher-source TEACHER_MODELS_DIR --embedding-schedule balanced
# depois de uma interrupção: o mesmo comando de treino com --resume
```

Avaliação local, com `M=outputs/prior_baseline/studyA_own_head_balanced_heaps90_noise005_seed2021_20261127/train/model_final`:

```bash
python scripts/evaluate_real_2019.py --air outputs/real_world_evaluation/ibirapuera.tsv \
  --energy outputs/real_world_evaluation/brazil_power.zip --model own_head_h90_a=$M \
  --output outputs/prior_baseline/studyA_head_heaps90_real_2019_exploratory.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir outputs/real_world_evaluation \
  --model own_head_h90_a=$M --pad-channel-index \
  --output outputs/prior_baseline/benchmark_studyA_head_heaps90_zero_shot.json --device cpu
python scripts/evaluate_benchmark_datasets.py --data-dir outputs/real_world_evaluation \
  --model own_head_h90_a=$M --first-channels 6 \
  --output outputs/prior_baseline/benchmark_first6_studyA_head_heaps90.json --device cpu
python scripts/evaluate_channel_permutations.py --air outputs/real_world_evaluation/ibirapuera.tsv \
  --energy outputs/real_world_evaluation/brazil_power.zip --model own_head_h90_a=$M \
  --output outputs/prior_baseline/channel_permutations_studyA_head_heaps90.json --device cpu
```

Diagnósticos sintéticos (com `P=outputs/prior_baseline` e `PYTHONPATH=src`):

```bash
H="weight1=$P/studyA_own_head_seed2021_20261124/train balanced=$P/studyA_own_head_balanced_seed2021_20261125/train heaps90=$P/studyA_own_head_balanced_heaps90_noise005_seed2021_20261127/train"
python scripts/check_head_skeleton_retrieval.py outputs/equation_head_diagnostics/head_skeleton_retrieval_studyA_3heads.json $H
python scripts/check_head_skeleton_retrieval.py --config configs/experiments/prior_baseline_head_heaps90_noise005.json \
  outputs/equation_head_diagnostics/head_skeleton_retrieval_studyA_heaps90gen.json $H
python scripts/evaluate_head_validation.py outputs/equation_head_diagnostics/comparison/cross_evaluation_studyA.json \
  "weight 1=$P/studyA_own_head_seed2021_20261124/train" "balanced=$P/studyA_own_head_balanced_seed2021_20261125/train" \
  "balanced, Heaps 90% + noise x0.05=$P/studyA_own_head_balanced_heaps90_noise005_seed2021_20261127/train"
python scripts/plot_head_losses.py outputs/equation_head_diagnostics/comparison \
  --cross outputs/equation_head_diagnostics/comparison/cross_evaluation_studyA.json
```

Modelo publicado: [Chronos-2 + equation head, Heaps 90% e ruído ×0,05, Estudo A](https://huggingface.co/mateuswiteck/tsfmxai-chronos2-own-head-heaps90-noise005-study-a-seed2021), repositório privado, commit Hugging Face `42f0f3e34d146e9fe7464f9757ce103795d55046`; os SHA-256 LFS dos pesos e das cabeças coincidem com os locais. Na raiz ficam os pesos finais, `auxiliary_heads.pt`, `result.json`, `validation.jsonl`, `corpus_manifest.json`, a configuração e as quatro avaliações; `independent_end/` contém o checkpoint de fim do primeiro estágio.
