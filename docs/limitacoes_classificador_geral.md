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

<!-- RESULTADOS_VISION -->

---

## 4. O que ainda falta (em ordem de retorno esperado)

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
