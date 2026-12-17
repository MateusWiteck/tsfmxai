# Demonstração prática gravada: slides e roteiro

Apresentação para a Atividade 7 (vídeo MP4, 10 a 15 minutos). Usa o tema e
a animação do LMC-Synth de `../slides/`; não copie esta pasta sem a pasta
`slides` ao lado.

## Como abrir

Abra `report/demo_video/index.html` no navegador. Use → para avançar: cada
→ dispara o próximo passo da animação do slide. `F` abre a tela cheia, e
`?static` no fim da URL mostra o estado final de cada animação.

Antes de gravar, deixe numa segunda aba o studio já carregado com um sistema
pequeno: `.\.venv\Scripts\python.exe frontend\app.py`, depois
<http://127.0.0.1:8000>. A demonstração não tem slide: troque a gravação para
essa aba depois do slide do teacher e volte para o slide "Dois estudos".

## Roteiro (cerca de 15 minutos)

A coluna → diz quantas vezes avançar dentro do slide.

| Tempo | Slide | → | O que falar e fazer |
|---|---|---|---|
| 0:00 | 1. Capa | 0 | Apresente-se, diga o título e os orientadores. |
| 0:15 | 2. Dois problemas (research gaps) | 2 | Sem detalhe técnico. Primeiro → mostra o lado dos dados para treinar foundation models. Segundo → mostra o lado das explicações: histórico, modelo, previsão, observações destacadas, e o mecanismo gerador desconhecido. O próximo → dá zoom no painel "Dados para treinar". |
| 1:15 | 3. LMC-Synth (zoom no gap 1) | 0 | O gerador público que adotamos como referência, em uma figura: cada canal é uma soma ponderada de poucas funções latentes compartilhadas. |
| 2:15 | 4. Limitações do LMC-Synth | 2 | A mistura acontece no mesmo instante. O primeiro → traz a seta de x₁(t−2) para o próximo valor de x₃: essa regra não existe na construção. O segundo → traz a ressalva: o LMC tem estrutura temporal, mas não há uma equação explícita de atualização entre canais observados. |
| 2:55 | 5. De volta à motivação | 0 | O próximo → sai do zoom: o gap 1 aparece marcado como visto e o gap 2 destacado. Uma frase de transição e → de novo, que dá zoom em "Explicar previsões". |
| 3:05 | 6. Explicabilidade (zoom no gap 2) | 2 | Histórico entra no modelo e sai uma previsão. O primeiro → mostra gradiente e gradiente × input destacando observações diferentes. O segundo → mostra que falta a referência: as relações verdadeiras são desconhecidas. |
| 3:50 | 7. A ideia | 3 | E se a equação viesse primeiro? Equação → séries → duas saídas: dados para treinar e registro das relações. A caixa final descreve o gerador: KernelSynth + equações autorregressivas explícitas, guardando variáveis, lags e operações. |
| 4:30 | 8. Research questions | 3 | Leia RQ1 e RQ2. No último →, deixe claro que as duas avaliam o treinamento e que a explicabilidade é um uso complementar do mesmo gerador. |
| 5:10 | 9. Pipeline: a ideia geral | 0 | O diagrama se monta sozinho: amostrar equação → gerar série → Chronos-2 → previsão. Explique a ideia geral em uma frase. O próximo → dá zoom em "amostrar equação". |
| 5:35 | 10. Amostrar a equação | 2 | Uma equação simples e a sua árvore. Primeiro →: as folhas são coeficientes e observações atrasadas. Segundo →: os outros nós são operações. |
| 6:10 | 11. O problema ao executar | 3 | O valor gerado volta como entrada. A série do exemplo parece normal e explode no passo 61. A caixa traz os 52,24% e as referências (Shao–Wu, contração pelo Jacobiano, Heaps). Terceiro →: não somos os únicos; no FIM-SDE a taxa de rejeição de equações é 50% (1D), 78% (2D) e 92% (3D). O próximo → sai do zoom. |
| 6:45 | 12. Pipeline: entra o controle | 0 | De volta ao diagrama, o bloco de controle de estabilidade entra entre sortear e gerar. O próximo → dá zoom nele. |
| 7:00 | 13. Três métodos | 2 | Mesma relação, mesmo ruído: sem controle explode, com controle fica limitada. Os cartões explicam cada método em uma frase, sem demonstração. O próximo → sai do zoom. |
| 7:35 | 14. Pipeline: vários canais | 0 | "Gerar série" fica destacado e passa a mostrar vários canais. O próximo → dá zoom nele. |
| 7:45 | 15. Geração multivariada | 2 | Canais KernelSynth e canais com equação. Primeiro →: quem lê quem (só o próprio passado, ou outros canais, inclusive KernelSynth). Segundo →: topologias sem dependências externas, cadeia e relações gerais. |
| 8:25 | 16. Um sistema pequeno | 2 | Primeiro →: a seta x₁ → x₂ (lag 3) acende junto com o termo 0,3·x₁(t−3). Segundo →: todos os canais leem o histórico até t−1, e os valores novos entram juntos. O próximo → sai do zoom. |
| 9:05 | 17. Pipeline: segundo problema | 0 | A equação sai da caixa de amostragem como possível alvo de treino, mas 2·x(t−1) e x(t−1)·2 são a mesma relação. O próximo → dá zoom no problema. |
| 9:20 | 18. Forma canônica | 2 | 2·x e x·2 são a mesma função; a forma canônica dá uma só representação. O segundo → mostra a ordem fixa dos termos. O próximo → sai do zoom. |
| 9:45 | 19. Pipeline: terceiro problema | 0 | No diagrama aparece o bloco "forma canônica", com o laço expandir → ordenar → somar. Calcular isso é iterativo: quanto maior a equação, mais passos, então o tempo muda de equação para equação (as barras). |
| 9:55 | 20. Pipeline: entra o teacher | 0 | O bloco iterativo é substituído por um encoder (teacher) e as barras ficam iguais: o mesmo trabalho em um tempo mais padronizado. O vetor vira alvo de uma cabeça auxiliar ligada ao mesmo encoder do Chronos-2. O próximo → dá zoom no teacher. |
| 10:10 | 21. Teacher | 3 | Primeiro, como ele é treinado: a equação, escrita de qualquer jeito e sem coeficientes, entra no encoder, vira um vetor, e o decoder reconstrói a forma canônica. Depois do treino, o decoder sai e o encoder fica congelado. Primeiro →: o Chronos-2 prevê o futuro. Segundo →: a cabeça auxiliar prevê um vetor que se aproxima do alvo. Terceiro →: 96,24% de recuperação estrutural, mas o teacher recebe a equação; isso não é descobrir a equação pelas séries. Não fale de coeficientes. |
| 10:45 | Studio (outra aba) | — | Cerca de 1:15, sem sortear vários sistemas. Canais e grafo; uma relação apontada na equação; séries com a divisão entre contexto e horizonte; novas trajetórias com o mesmo mecanismo (mudam o histórico inicial e o ruído). Feche ligando aos dois problemas: as séries são exemplos de treino, e as equações registradas são a referência para avaliar explicações. |
| 12:00 | 22. Duas metodologias | 3 | Estudo A: mesmo número de updates, mesmo batch e otimizador; cada gerador fornece os seus próprios dados. Estudo B: 10 h na mesma máquina, contando geração e entrega dos dados. A espera por dados aparece como um bloco no fim de cada barra: 11,84% (LMC-Synth) contra 0,64% (OURS), cerca de 67 min a mais treinando em 10 h. Se perguntarem: é espera por batch medida no lado do treino, não uma medida direta de uso da GPU. |
| 12:35 | 23. Resultados | 3 | Não leia a tabela: à esquerda a configuração, à direita os datasets. Primeiro →: OURS contra LMC-Synth, e a resposta da RQ1 aparece embaixo. Segundo →: o efeito da supervisão auxiliar, com a resposta da RQ2. Terceiro →: prever melhor não é recuperar a estrutura (6,9% em top-1). |
| 13:25 | 24. Explicabilidade com o modelo congelado | 2 | O gerador separa os dois métodos: o gradiente recupera mais pais. Termine com a ressalva: isso não prova que a explicação represente o funcionamento interno do modelo. |
| 14:00 | 25. Conclusão | 2 | O que foi construído, e as respostas curtas a RQ1 e RQ2. |
| 14:25 | 26. Curriculum learning | 0 | Controlar a dificuldade dos mecanismos ao longo do treino, do simples ao complexo. |
| 14:35 | 27. Recuperação simbólica | 1 | Hoje o vetor previsto pela cabeça auxiliar é só um alvo de treino. A ideia é passá-lo pelo decoder do teacher (o que foi descartado depois do treino) e obter uma equação explícita, lida só das séries; os coeficientes (□) seriam estimados depois. O → compara com a equação verdadeira, que o gerador guardou: mesmos termos, mesmos lags, mesmos canais? É um teste direto de se o modelo aprendeu o mecanismo. |
| 14:45 | 28. Explicabilidade ampliada | 0 | Mecanismos mais complexos, horizontes maiores e dependências indiretas. |
| 14:55 | 29. Troca de regime | 1 | Um canal alterna entre duas equações conhecidas seguindo uma regra lógica; sabemos as duas equações e quando cada uma está ativa, então dá para avaliar se o modelo se adapta a regimes novos. O → mostra a regra de troca. |
| 15:15 | 30. Patches adaptativos | 1 | A ideia mais ousada: o Chronos-2 junta 16 passos por patch, o que pode dificultar localizar dependências. Como conhecemos as dependências, a rede pode aprender quais patches quebrar em patches menores. O → mostra a quebra. Se perguntarem: quebrar tudo em passos únicos custou cerca de 12,5× mais tempo por update na nossa medição. |
| 15:40 | 31. A ideia que fica | 1 | A última ideia; o → mostra o Obrigado. |

O total fica perto do limite de 15 minutos. Os slides de diagrama (9, 12, 14,
17, 19 e 20) são curtos de propósito: só uma frase e o zoom. Se precisar cortar,
os slides 13, 18 e 24 são os que mais aguentam ser encurtados.

## Arquivos

- `index.html`: os 26 slides, em português, com termos-chave em inglês. O
  slide 3 reaproveita a animação do LMC-Synth de `../slides/js/lmc_synth.js`
  (texto da animação em inglês; só os cinco primeiros passos).
- `js/demo_anim.js`: todas as outras animações. As séries são ilustrativas e
  determinísticas. A série do slide 11 é a simulação real da equação mostrada
  (seed fixa). A versão "com controle" do slide 13 é ilustrativa: a mesma
  equação com tanh nos fatores do produto e escala 0,44, no espírito do
  Shao–Wu, não a saída do gerador do projeto.
- `js/demo_zoom.js`: o zoom entre um slide de visão geral e os seus detalhes:
  a motivação e cada research gap, e o diagrama da pipeline e cada caixa
  (entra pela caixa, sai de volta para ela; ao voltar com ←, o zoom se inverte).
  O diagrama é um só desenho (`DRAW.pipeline` em `js/demo_anim.js`, atributo
  `data-stage`), com as caixas sempre no mesmo lugar.
- `css/demo.css`: estilos só deste deck.
- Números dos slides 11, 13, 21, 22, 23 e 24: tabelas e texto do relatório em
  `report/brazil_standard/material/` (resultados, gerador e explicabilidade).
