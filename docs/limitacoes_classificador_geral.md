# Limitações para um classificador geral de imagens de IA — e o que foi feito

Revisão feita em 14–15/12/2026, depois do experimento completo (180/60/60 cenas), da simulação do
WhatsApp e do experimento com fotos reais de celular (VISION). O objetivo é responder: **o que falta
para o PPM funcionar como um classificador geral "foto ou IA"**, fora do cenário controlado do
protocolo (Nikon RAW revelado × Synthbuster)?

Resumo em uma frase: o PPM de resíduos (C) separa muito bem as classes **quando foto e IA passam
pela mesma cadeia e a foto está na escala nativa do sensor**; fora disso, o desempenho cai para a
faixa de 0,6–0,8, e as causas são conhecidas e mensuráveis.

---

## 1. Limitações encontradas

| # | Limitação | Evidência | Gravidade |
|---|---|---|---|
| L1 | **Escala**: as fotos são recortadas em resolução nativa (3000–5000 px), as imagens de IA quase inteiras (256–1024 px). Parte do sinal é "ruído de sensor em resolução nativa". | RAISE: C cai de 0,942 para 0,817 com as fotos reduzidas; com Q70, 0,567. VISION: ver §3 (`red`). | Alta |
| L2 | **Brilho** (só no RAISE): fotos reveladas sem auto-brilho têm luminância ~86, IA ~124. O método A pode separar por isso. | `data/auditoria.txt`. No VISION as classes têm luminância igual (~115) e o problema some. | Média (do protocolo, não do método) |
| L3 | **Cadeia de compressão**: JPEG derruba a sensibilidade (a IA comprimida "parece foto"). | RAISE: C 0,942 → 0,808 (Q70) nos geradores conhecidos. | Alta |
| L4 | **Redimensionamento (WhatsApp, redes sociais)**: reduzir a foto apaga o ruído de sensor e a foto passa a "parecer IA" (falsos positivos). | Simulação: só redimensionar já leva 25 de 52 fotos D7000 a IA; C 0,733. WhatsApp real (VISION): ver §3. | Alta |
| L5 | **Um modelo só não absorve vários canais**: treinar com ref + WhatsApp juntos fica pior que cada especialista no seu canal. | Simulação: misto C ref 0,917 / wa 0,675 vs especialista wa 0,725. | Média |
| L6 | **Diversidade de câmeras**: o RAISE tem 3 Nikon (D7000 domina). Celulares (processamento computacional, ruído suavizado) são outro domínio. | VISION, aparelhos nunca vistos: ver §3; alguns aparelhos (ex.: Galaxy Tab A) erram quase tudo. | Alta |
| L7 | **Geradores novos e imagens já em JPEG na origem** (Firefly: 2048–2688 px, JPEG). | VISION, Firefly é o gerador reservado com mais erros. | Média |
| L8 | **Recorte único e central**: um recorte liso (céu, parede) decide a imagem. | Plano de melhorias, item 4 (já tratado no ramo `varios-recortes`). | Média |
| L9 | **Sem opção "não sei"**: toda imagem recebe veredito, mesmo com margem d ≈ 0. | Distribuição das margens (`fig3_margens_*.png`). | Média |
| L10 | **Amostra pequena** (60 cenas de teste, IC ±0,08). | Plano, item 2 (já tratado no ramo `amostra-maior`). | Média |

---

## 2. Medidas tomadas

| Medida | Ataca | Onde |
|---|---|---|
| Base de fotos de celular reais (VISION, 35 aparelhos, 11 marcas) com a versão nativa **e** a que passou pelo WhatsApp de verdade | L4, L6 | `scripts/baixar_vision.py` |
| Partição **por aparelho** (21/7/7): o teste só tem celulares nunca vistos | L6 | `scripts/experimento_celular.py` |
| Mesma cadeia para as duas classes em cada canal (IA recebe o JPEG do celular ou o redimensionamento + JPEG medidos no WhatsApp real) | L3, L4 | idem |
| 9 geradores: 6 conhecidos (SD 1.3, 1.4, 2, XL, DALL·E 2, GLIDE) e 3 reservados (DALL·E 3, Midjourney v5, Firefly) | L7 | idem |
| Controle de escala no celular (`red`: foto reduzida a 1024 px) | L1 | idem |
| **Especialistas por canal + detector de canal** (qualidade JPEG estimada pela tabela de quantização + tamanho) | L4, L5 | `roteamento()` e `src/classificar.py --modelo celular` |
| **Abstenção** ("inconclusivo") com limiar de \|d\| escolhido na validação | L9 | `abstencao()` e `classificar.py --modelo celular` |
| Método **D**: PPM do resíduo do preditor 2D MED (JPEG-LS) | L1/L3 (tentativa) | `src/simbolos.py`, `--metodos ... D` |
| Simulação de WhatsApp sobre o RAISE | L4, L5 | `scripts/simular_whatsapp.py` |

---

## 3. Resultados

### 3.1 RAISE + Synthbuster (protocolo)

Reproduz o `main`: C 0,942 (referência), 0,808 (Q70); Midjourney reservado 0,942.

**Método D** (resultados em `resultados/principal_com_D/` e `principal_reduzida_com_D/`): não supera
C. D − C = −0,033 na referência nativa (IC −0,075 a 0,000) e −0,050 com as fotos reduzidas (IC sem
zero). Hipótese (não testada): a predição 2D remove do resíduo parte da correlação vertical que
ajudaria a distinguir as classes. O contexto 2D dentro do PPM (chave com o resíduo de cima), que
preserva essa informação no contexto em vez de subtraí-la, continua como trabalho futuro.

### 3.2 WhatsApp simulado (RAISE)

| Treino → teste | C conhecidos | C reservado | A conhecidos |
|---|---|---|---|
| ref → ref | 0,942 | 0,942 | 0,883 |
| ref → só redimensionado | 0,733 | 0,742 | — |
| ref → WhatsApp (1600 px + Q75) | 0,708 | 0,775 | 0,675 |
| WhatsApp → WhatsApp | 0,725 | 0,867 | 0,833 |
| misto → ref / WhatsApp | 0,917 / 0,675 | 0,925 / 0,800 | 0,900 / 0,725 |

### 3.3 Fotos de celular reais (VISION)

**Dados.** 1.371 pares nat/natWA de 35 celulares (37–40 por aparelho; 1 foto truncada descartada).
Teste com 7 aparelhos nunca vistos (iPhone 4s, 2 × iPhone 5c, Galaxy Tab 3, Galaxy Tab A, P9 Lite,
Redmi Note 3): 273 fotos × 546 imagens de IA por canal. O WhatsApp real do VISION reduz para
**1280 px e JPEG Q92** (a simulação usou 1600 px e Q75: mais agressiva que o real). A qualidade
nativa dos celulares fica em Q95–96 na maioria. Luminância igual entre classes (~115): sem o
problema de brilho do RAISE. Tempo total: 36 min (`resultados/celular_execucao.log`).

Acurácia balanceada, método C (IC 95% por bootstrap de cena; tabela completa, com A e D, em
`resultados/celular_resumo.md`):

| Modelo | Conhecidos · nat | Conhecidos · WhatsApp | Conhecidos · red | Reservados · nat | Reservados · WhatsApp |
|---|---|---|---|---|---|
| Treino nat | **0,769** (0,73–0,81) | 0,586 (0,54–0,63) | 0,654 | 0,744 | 0,604 |
| Treino WhatsApp | 0,727 | **0,764** (0,73–0,80) | 0,711 | 0,656 | 0,740 |
| Treino misto (nat + wa + red) | 0,751 | 0,663 | 0,692 | 0,709 | 0,637 |
| **Roteado** (detector de canal → especialista) | **0,764** | **0,764** | 0,637 | **0,742** | **0,740** |

Leituras:

1. **Celular é muito mais difícil que o RAISE** (0,77 contra 0,94 no melhor caso). Parte é o
   domínio (fotos já em JPEG, processamento do aparelho), parte é que o RAISE tinha os atalhos de
   escala e brilho.
2. **WhatsApp derruba o modelo de celular nativo para 0,586**, perto do acaso, principalmente por
   falsos positivos: a especificidade cai de 0,747 para 0,436 (mais da metade das fotos vira IA),
   enquanto a sensibilidade cai pouco (0,791 → 0,736). É o mesmo efeito da simulação.
3. **Rotear resolve o canal**: o detector (qualidade JPEG ≤ 94 e lado ≤ 1344 px) acertou todas as
   546 fotos de teste e 1.047 de 1.092 imagens de IA (as 45 restantes são IA pequena com Q90–93,
   genuinamente ambíguas). O roteado fica em 0,764 nos dois canais, contra 0,586 (só nat) e 0,663
   (misto) no WhatsApp. **O misto confirma a simulação: um modelo único perde para especialistas.**
4. **Controle de escala (`red`)**: reduzir a foto nativa a 1024 px leva C de 0,769 para 0,654
   (modelo nat; especificidade 0,747 → 0,517). Como no RAISE, parte do sinal é "ruído de sensor
   em resolução nativa". Uma foto
   reduzida e não comprimida pelo WhatsApp é hoje o pior caso do roteador (0,637): ela vai para o
   especialista nat, que não viu fotos reduzidas.
5. **Abstenção funciona**: rejeitando os 30% de menor |d| (limiar da validação), C sobe de 0,769
   para 0,867 (nat) e de 0,764 para 0,804 (WhatsApp); nos geradores reservados, de 0,744 para
   0,847 (nat). A cobertura no teste ficou próxima da alvo (70% → 62–71%).
6. **Erros concentrados** (roteado, C, taxa de erro):
   - aparelhos: Galaxy Tab A 53% (nat) e 100% (red), iPhone 4s 38%, Redmi Note 3 38%; iPhone 5c
     0–10%. A especificidade depende muito do aparelho, então a validação precisa ser por aparelho.
   - geradores: **Firefly 59%** (JPEG na origem, 2048–2688 px, escala de foto), GLIDE 47% no canal
     nat (256 px: imagem inteira no recorte), SDXL 31–44%, DALL·E 2 36–53%. SD 1.x e DALL·E 3 ≤ 7%.
7. **Método D** não melhora C nos celulares (diferenças dentro do IC), exceto um pouco no treino
   misto e no controle `red` (+0,01 a +0,03, sem significância).

**Conclusão prática.** Para foto de celular e WhatsApp, o PPM de resíduos funciona como
**triagem** (≈ 0,76; ≈ 0,80–0,87 com 30% de "inconclusivo"), não como veredito. As medidas que mais
renderam: partição por aparelho (mede o que importa), especialista por canal com detector pelo
arquivo e abstenção. O classificador de linha de comando já usa as três
(`python src/classificar.py --modelo celular imagem.jpg`).

### 3.4 Testes de escala: ampliar a IA × normalizar tudo (VISION)

`scripts/experimento_escala.py`, mesmas partições, imagens e qualidades de JPEG da seção 3.3;
método C, acurácia balanceada no teste (especificidade entre parênteses). Tabela completa em
`resultados/escala_resumo.md`.

**Teste 1: treinar com IA ampliada até o tamanho de foto** (LANCZOS até 3264 px, a mediana das fotos
nativas, e JPEG na qualidade do aparelho).

| Teste do modelo `amp` | Conhecidos | Reservados |
|---|---|---|
| foto nativa × IA ampliada (como no treino) | 0,974 (0,97) | 0,789 (0,97) |
| **foto ampliada** (1024 px → tamanho original) × IA ampliada | 0,516 (**0,05**) | 0,332 (0,05) |
| foto nativa × IA no tamanho do gerador | 0,522 (0,97) | 0,498 (0,97) |

O modelo aprende "interpolação = IA": 95% das fotos verdadeiras ampliadas viram IA, e a IA que não
foi ampliada passa como foto. A validação de 0,965 era ilusória. **Ampliar a IA não serve como
correção.**

**Teste 2: normalizar a escala de toda imagem antes de medir** (redução apenas, nunca ampliação;
um modelo único treinado nas versões nat e WhatsApp, sem roteamento).

| Classificador | nat | WhatsApp | foto reduzida (pior caso) | reservados nat / wa |
|---|---|---|---|---|
| Roteado, sem normalização (seção 3.3) | **0,764** | **0,764** | 0,637 | **0,742** / **0,740** |
| Normalizado: lado maior 1024 px | 0,731 | 0,713 | **0,707** | 0,652 / 0,650 |
| Normalizado: lado menor 256 px (cena inteira no recorte) | 0,703 | 0,731 | 0,661 | 0,718 / 0,723 |

- **A normalização deixa o modelo mais uniforme:** um modelo único sem detector de canal melhora o pior caso (foto reduzida) de 0,637 para 0,707, mas perde 0,03 a 0,05 nos canais em que o roteado era bom.
- **No nível 256 o atalho de tamanho do Firefly some quase todo:** o Firefly passa de 59% para 25% de erro, e os geradores reservados ficam perto dos conhecidos (0,72). O preço é a especificidade, que fica em 0,66 a 0,69.
- **Esse nível cria um atalho novo:** o GLIDE (256 px) é a única fonte que não é redimensionada, e passa a ter 0% de erro.
- **Conclusão:** normalizar não resolve sozinho, mas é o caminho certo para tirar o tamanho de jogo. Ampliar a IA cria outro atalho, e o modelo aprende "interpolação" em vez de IA. O que falta, nesta ordem:
  1. imagens de IA grandes de origem (geradores que já entregam 2–4 MP);
  2. um nível de normalização intermediário, como lado menor 512 px;
  3. a escala da imagem como entrada do próprio modelo, em vez de descartá-la.

### 3.5 IA recente e maior de origem (OpenFake) × fotos de celular

`scripts/baixar_openfake.py` + `scripts/experimento_openfake.py`. Fontes de IA, todas do OpenFake (Livernoche et al., 2025, CC BY-NC 4.0), um arquivo de cada:
- **`core`:** 3.466 imagens de 20 geradores de 2025.
  - 13 geradores entram no treino: Z-Image, FLUX.2-klein, Illustrious, Veo 3 etc.
  - 7 ficam reservados, só no teste: GPT-Image-1.5/2, Midjourney 7, Nano Banana Pro, Seedream 5, Sora 2 e Ideogram 2.
  - O lado maior mediano fica entre 1024 e 1536 px, com uma parte de até 6144 px.
- **`reddit`:** 1.435 imagens de IA e 1.435 fotos postadas em subreddits, usadas como vieram. As fotos são JPEG com lado maior mediano de 3456 px.

As fotos de teste são as mesmas dos 7 celulares do VISION. Método C, acurácia balanceada (especificidade / sensibilidade). Tabela completa e erro por gerador em `resultados/openfake_resumo.md`.

| Canal nat | Synthbuster conhecidos | Synthbuster reservados | OpenFake reservados | OpenFake ≥ 2000 px | Reddit |
|---|---|---|---|---|---|
| treino só Synthbuster | 0,769 | 0,744 | 0,689 | 0,591 (0,75 / 0,43) | 0,489 (0,53 / 0,44) |
| **+ OpenFake no treino** | **0,793** | **0,777** | **0,765** | **0,733** (0,77 / 0,70) | 0,614 (**0,27** / 0,95) |

1. **O modelo treinado no Synthbuster não reconhece geradores recentes:**
   - imagens de IA com tamanho de foto (≥ 2000 px): 0,59;
   - por gerador, erram muito Seedream 5 (82%), Veo 3 (62%), Nano Banana Pro (63%) e Midjourney 7 (43%).
2. **Treinar com IA maior e recente de origem melhora tudo no canal nat, até o Synthbuster:**
   - geradores do OpenFake nunca vistos: 0,689 → 0,765;
   - imagens de IA com tamanho de foto: 0,59 → 0,73;
   - especificidade: 0,75 → 0,77;
   - Nano Banana Pro: erro de 63% para 5%; Midjourney 7: de 43% para 21%.

   É a versão correta da ideia "IA no tamanho de foto": com imagens que já nascem grandes, e não ampliadas.
3. **No Reddit as fotos verdadeiras viram IA:** só 22% a 53% delas são reconhecidas como foto, conforme o treino. Elas são grandes (≈ 3456 px), então não é o tamanho. São fotos de fotógrafos, com câmeras dedicadas e edição (redução de ruído, nitidez, exportação do Lightroom), muito mais lisas e compressíveis que as de celular de 2016. O modelo de "foto" só conhece o VISION, e **o gargalo passa a ser a diversidade de fotos**, não mais a de IA.
4. Nos canais wa, n1024 e n256, incluir o OpenFake também melhora os geradores novos, mas troca parte da especificidade por sensibilidade (wa: 0,73 → 0,67). O canal nat continua o melhor lugar para esse ganho.

### 3.6 Fotos verdadeiras mais variadas (Pexels, Reddit, DOCCI)

`scripts/experimento_fotos.py`. As fotos vêm do próprio OpenFake, sempre JPEG e grandes:
- **Pexels:** 1.943 fotos de banco de imagens, profissionais e editadas (lado maior mediano de 5478 px), divididas em treino, validação e teste (60/15/25).
- **Reddit, arquivo 1:** 1.390 fotos de subreddits de fotografia, só no treino e na validação.
- **Reddit, arquivo 0:** as mesmas 1.435 fotos de antes, só no teste. São imagens que o modelo nunca viu.
- **DOCCI:** 1.179 fotos de 2048 px, só no teste. É uma fonte que o modelo nunca viu.

A IA de treino é Synthbuster + OpenFake, como no treino `sbof`. Comparo três versões no método C:
- **`vision`:** modelo de foto treinado só com o VISION;
- **`variadas`:** um único modelo de foto treinado com VISION + Pexels + Reddit;
- **`mistura`:** dois modelos de foto (celular = VISION; câmera = Pexels + Reddit), em que vale o que comprime melhor:
  - regra: d = min(h_cel, h_cam) − h_IA − τ;
  - o limiar τ é escolhido na validação pela acurácia balanceada.

Acurácia balanceada de cada fonte de foto contra toda a IA de teste. A tabela completa, com especificidade e sensibilidade por grupo, está em `resultados/fotos_resumo.md`.

| Canal nat | Celulares (novos aparelhos) | Pexels | Reddit | DOCCI (fonte nova) | Sensibilidade: OpenFake reservados / IA do Reddit |
|---|---|---|---|---|---|
| só VISION | **0,817** | 0,613 | 0,569 | 0,550 | 0,76 / 0,95 |
| um modelo de foto variado | 0,636 | 0,832 | **0,769** | **0,777** | 0,73 / 0,66 |
| **dois modelos de foto (mistura)** | 0,763 | **0,838** | 0,761 | 0,751 | 0,72 / 0,79 |

1. **Treinar só com fotos de celular falha em qualquer outra foto:** de 64% a 76% das fotos de Pexels, Reddit e DOCCI viram IA.
2. **Pôr fotos de câmera no treino resolve isso, inclusive numa fonte nunca vista** (DOCCI: 0,55 → 0,78). Mas um modelo único para tudo piora o celular (0,82 → 0,64): a mesma tabela de contextos não representa bem o ruído de sensor de celular e a foto lisa e editada.
3. **Os dois modelos de foto são o melhor compromisso no canal nat:** 0,75 a 0,84 em todas as fontes de foto, contra 0,55 a 0,82 antes. A mistura entrou como medida recomendada para o classificador.
4. **Depois do WhatsApp nada funciona bem.** Com qualquer uma das três versões, as fotos de câmera ficam entre 0,55 e 0,64. A recompressão do WhatsApp (1280 px, Q92) apaga quase tudo o que separa uma foto profissional editada de uma imagem de IA. Para imagens que passaram pelo WhatsApp, o resultado só deve valer como triagem, com resposta "inconclusiva".

---

## 4. O que ainda falta (em ordem de retorno esperado)

- **(feito em parte, seção 3.6)** **Fotos verdadeiras mais variadas no treino.** Pexels e Reddit já entraram, com dois modelos de foto. O que falta:
  - ~~levar a mistura para o `classificar.py`~~ feito: `python src/classificar.py --modelo geral imagem.jpg` (mesmo detector de canal e abstenção do modelo de celular; reproduz as margens do experimento);
  - acrescentar celulares recentes;
  - incluir fotos de câmera que passaram pelo WhatsApp, onde a separação ainda é fraca (cerca de 0,60).
- **(novo)** **Usar o OpenFake inteiro:** são 13 arquivos de teste e ~2,3 milhões de imagens no treino, com geradores mais variados. Deve entrar no treino do `classificar.py --modelo geral`.

0. **Especialista para fotos reduzidas** (canal `red`): fotos redimensionadas sem o JPEG do
   WhatsApp (redes sociais, captura de tela, edição) caem no especialista nat e erram mais. O
   próximo passo natural é um terceiro especialista e um detector que use também a presença de
   EXIF da câmera (fotos reduzidas por apps costumam perder o EXIF).
1. **Juntar os ramos** `amostra-maior` e `varios-recortes` a este: amostra maior e média de
   recortes reduzem o ruído da medida (L8, L10) e valem para todos os canais.
2. **Mais canais reais**: Facebook (o VISION tem `natFBH`/`natFBL`), Instagram, capturas de tela.
   O roteador já está pronto para receber novos especialistas.
3. **Contexto 2D dentro do PPM** (chave com o resíduo de cima), em C++ no `StaticPPM`.
4. **Calibração**: transformar d em probabilidade (regressão logística na validação) para que
   "inconclusivo" tenha um significado de risco explícito.
5. **Geradores recentes** (FLUX, SD3, Midjourney v6, GPT-image): o Synthbuster é de 2023.
6. **Fotos de celular mais novas**: o VISION é de 2016–2017; celulares atuais fazem fusão de
   várias exposições e redução de ruído por rede neural, o que aproxima a foto da IA.

Fontes: VISION — Shullani et al., "VISION: a video and image dataset for source identification",
EURASIP J. on Information Security (2017), doi:10.1186/s13635-017-0067-2, licença CC BY-SA 4.0
(https://lesc.dinfo.unifi.it/VISION/). Synthbuster — Bammey (2023).
