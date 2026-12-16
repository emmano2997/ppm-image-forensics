# Roteiro da apresentação (10 min)

> **Slides prontos:** [`slides.pdf`](slides.pdf) (18 slides). Os slides 1 a 11 são os do deck
> original ([`slides_v1.pdf`](slides_v1.pdf), com as versões V2 e V3 da amostra); os slides 12 a 18
> (extensão, conclusões, demonstração e próximos passos) vêm de
> [`slides_extensao.html`](slides_extensao.html), com o mesmo design. Para regerar:
> `pip install pymupdf` e `python docs/apresentacao/montar_slides.py docs/apresentacao/slides_v1.pdf docs/apresentacao/slides.pdf`.

Proposta de 13 slides com o tempo de cada um, as figuras que já existem em `resultados/` e a
demonstração ao vivo no fim. Os números dos slides 6 a 8 são da amostra 180 / 60 / 60, conferidos
contra `resultados/*/metricas.md` (versão commitada, gerada com os 320 NEF completos); os dos slides
9 e 10 são da extensão (seção 5 do relatório), conferidos contra `resultados/celular_resumo.md`,
`openfake_resumo.md` e `fotos_resumo.md`. Todos os intervalos são IC 95% por bootstrap pareado por
cena.

> **Não rode `experimento.py` / `avaliar.py` de novo antes da apresentação** se a máquina não
> tiver todos os NEF do manifesto: os arquivos em `resultados/` seriam sobrescritos por números
> de um treino com menos fotos. Para conferir: o teste precisa ter 60 fotos (VN + FP = 60 em
> `metricas.md`).

| # | Slide | Tempo | Conteúdo | Figura / material |
|---|---|---|---|---|
| 1 | Título | 0:20 | "Fotografia ou imagem de IA? Classificação por compressão PPM", nomes, disciplina | — |
| 2 | A pergunta | 0:30 | Dá para separar foto de IA só medindo quantos bits cada imagem custaria? Por que compressão: modelo pequeno e interpretável (Frank, Chui e Witten, 2000) | — |
| 3 | A ideia | 0:50 | Dois PPM, um treinado com fotos e outro com IA. d = h_foto − h_IA; d > 0 → IA. Entropia cruzada em bits/símbolo | diagrama simples: imagem → símbolos → dois modelos → d |
| 4 | Dados | 0:40 | RAISE-1k (RAW Nikon, revelado por nós) × Synthbuster (mesmas cenas, por descrição). SDXL e DALL·E 2 no treino; Midjourney v5 só no teste. Partição por cena, rajadas juntas, duplicatas excluídas | `docs/apresentacao/amostra_pareamento.png` (2 ou 3 linhas) |
| 5 | Representações e métodos | 0:50 | Recorte 256 × 256 → luminância → pixels (A) ou resíduos Y_j − Y_{j−1} (B, C). A = PPM de pixels, B = histograma de resíduos, C = PPM de resíduos. JPEG Q95/Q85/Q70 no teste | `resultados/principal/fig1_exemplo.png` |
| 6 | Resultado principal | 1:00 | C: 94,2% de acurácia balanceada (IC 95%: 90,0–98,3%). C > A (+5,8 p.p.) e C > B (+10,8 p.p.), intervalos sem zero. No Midjourney (gerador não visto no treino) C mantém 94,2%, mas ali as diferenças para A e B cruzam zero: não dizer que C supera os outros nesse cenário | tabela curta: A 88,3 · B 83,3 · C 94,2 |
| 7 | JPEG | 0:50 | Queda monotônica de C: 94,2 → 88,3 (Q95) → 85,8 (Q85) → 80,8% (Q70). Os erros são IA → foto (em Q70 nenhuma foto errada, FP = 0). Em Q70 a vantagem de C some (A 80,0 · B 81,7 · C 80,8, diferenças cruzam zero). Mas a AUC de C continua 0,96 e treinar em Q85 recupera (85,8 → 91,7%): o limiar se desloca, o sinal não some | `resultados/principal/fig2_robustez.png`, `fig3_margens_C.png` |
| 8 | Mas... o que ele aprende? | 1:00 | Foto ~4300–4900 px vs. sintética ~1024 px: o recorte da foto é um "zoom" escuro e ruidoso. Controle de escala: reduzir as fotos antes do recorte. C cai de 94,2 para 81,7% e empata com A (+0,0 p.p.); C > B fica maior (+14,2 p.p.). A especificidade de C cai de 95 para 78%, e em Q70 C desaba para 56,7% (detecta só 15% das IA). Brilho médio: fotos 85,9 vs. IA 124,3 (0–255), quase igual após a redução | `fig1_exemplo.png` + `resultados/principal_reduzida/fig2_robustez.png` |
| 9 | Fora do laboratório: celular e WhatsApp | 0:50 | VISION: 35 celulares, teste só com 7 aparelhos nunca vistos, mesma cadeia de JPEG nas duas classes. C cai para 0,769 (as pistas de escala e brilho do RAISE somem). O WhatsApp derruba o modelo para 0,586: a redução apaga o ruído de sensor e 56% das fotos viram IA. Solução: detector de canal pelo arquivo (Q ≤ 94 e lado ≤ 1344 px) + especialista por canal → 0,764 nos dois canais; com 30% de "inconclusivo", 0,87 (nat). Ampliar a IA até o tamanho de foto não serve: o modelo aprende "interpolação = IA" (95% das fotos ampliadas viram IA) | tabela curta: nat 0,769 · WhatsApp só nat 0,586 · roteado 0,764 / 0,764 |
| 10 | IA de 2025 e fotos de câmera | 0:50 | OpenFake: 20 geradores de 2025, imagens grandes de origem. Treino só com Synthbuster: 0,59 na IA ≥ 2000 px; com OpenFake no treino: 0,73, e geradores nunca vistos 0,69 → 0,77. Mas fotos de câmera editadas (Reddit) viram IA: o modelo de foto só conhecia celulares. Dois modelos de foto (celular + câmera), vale o que comprime melhor: 0,75 a 0,84 em todas as fontes, inclusive o DOCCI, nunca visto (0,55 → 0,75); 0,80 a 0,89 com "inconclusivo". Depois do WhatsApp, foto de câmera × IA fica em ~0,6 | tabela curta: só VISION · modelo único · dois modelos, por fonte de foto (de `resultados/fotos_resumo.md`) |
| 11 | Conclusões | 0:40 | O contexto entre resíduos ajuda (resultado mais robusto contra B). A vantagem sobre pixels depende da escala. JPEG desloca as margens. O modelo aprende o que separa as classes no treino: sinal de geração ou atalho (escala, interpolação, tipo de câmera), e cada atalho só aparece com uma fonte que não o tem. Fora do laboratório, funciona como triagem (0,75–0,84), não como veredito. Limitações: 60 cenas de teste no protocolo, celulares de 2016, WhatsApp | — |
| 12 | Demonstração | 1:10 | Ao vivo, ver abaixo | terminal |
| 13 | Próximos passos e perguntas | 0:30 | Amostra maior, vários recortes, contexto 2D, celulares recentes, fotos de câmera pelo WhatsApp, OpenFake inteiro, calibrar a margem como probabilidade | — |

## Demonstração ao vivo

O `classificar.py` treina os modelos em cerca de 4 a 8 s e mostra h_foto, h_IA e d para cada
imagem. Abra o terminal já na pasta do projeto, com o `.venv` ativado, e rode uma vez antes de
começar (o primeiro carregamento é mais lento).

Exemplos do **teste** (cenas que o modelo nunca viu), conferidos contra `resultados/principal/escores.csv`.
Comandos para o PowerShell, a partir da raiz do projeto:

```powershell
$S = "data/raw/synthbuster/synthbuster"
python src/classificar.py data/raw/raise/nef/r102b4aa4t.NEF "$S/midjourney-v5/r05d35656t.png" "$S/stable-diffusion-xl/r088dcebft.png" data/derivados/q70/r088dcebft_sdxl.jpg --metodos C
```

| Imagem | O que mostra | d (método C) |
|---|---|---|
| `r102b4aa4t.NEF` | foto RAW do teste (Nikon D7000) | −0,382 → fotografia |
| `r05d35656t.png` | Midjourney v5, gerador nunca visto | +1,884 → IA |
| `r088dcebft.png` | SDXL do teste | +0,453 → IA |
| `r088dcebft_sdxl.jpg` | a mesma imagem em JPEG Q70 | −0,023 → fotografia (o JPEG empurra para o lado das fotos) |

Os valores da tabela são os do experimento (`escores.csv`) e saem iguais ao vivo quando a máquina
tem todos os NEF e derivados (`python src/preparar.py auditar` sem problemas). O `classificar.py`
treina com as fotos de treino que existirem: se faltar algum NEF, os valores de d mudam um pouco.

Depois, o **modelo geral** (slide 10), para imagens de origem desconhecida. Ele treina os modelos do
canal no primeiro uso (cerca de 1 min no canal nativo): dispare o comando no início do slide 11 ou
rode antes e mostre a saída. Exemplos do teste, conferidos contra
`resultados/fotos_nat_mistura/escores.csv`:

```powershell
$O = "data/raw/openfake"
python src/classificar.py --modelo geral "$O/core-treino/real_pexels/openfake-de33264795f06ee621f87e174104fb37.jpg" "$O/core/real_docci/openfake-2ecf800efcd30a4e6a590a8a9fd5c718.jpg" "$O/reddit/reddit/openfake-468bd593f589c2495be5a2bf5e0a8678.jpg" "$O/core/gpt-image-1.5/openfake-12b47456724219719100b54bf1ecda34.jpg"
```

| Imagem | O que mostra | d (modelo geral) |
|---|---|---|
| Pexels `…de332647….jpg` | foto profissional, 6000 px, mais parecida com o modelo de câmera | −0,125 → fotografia |
| DOCCI `…2ecf800e….jpg` | foto de uma fonte nunca vista no treino | −0,062 → fotografia |
| Reddit `…468bd593….jpg` | imagem de IA postada no Reddit | +0,057 → IA |
| GPT-Image-1.5 `…12b47456….jpg` | gerador de 2025 nunca visto | +0,015 → inconclusivo (abaixo do limiar 0,029) |

Depois, as imagens "quaisquer" (do público ou suas):

```powershell
python src/classificar.py --modelo geral "$HOME\Pictures\minha_foto.jpg" "$HOME\Pictures\gerada_por_ia.png"
```

Avisos para a demonstração:
- Ensaie antes com as imagens que vai usar. O modelo principal (sem `--modelo`) só conhece 3 câmeras
  Nikon, SDXL e DALL·E 2; para imagens do público, use `--modelo geral`. Mesmo ele erra cerca de 1
  em cada 4 imagens fora do laboratório; trate um erro ao vivo como ilustração da limitação (slide 11).
- Imagens recebidas pelo WhatsApp vão para o canal WhatsApp, onde foto de câmera e IA se confundem
  (~0,6); o programa avisa quando esse é o caso.
- Imagens menores que 256 × 256 são recusadas. Screenshots e imagens de redes sociais costumam ter
  JPEG forte, que empurra a decisão para "fotografia" (slide 7).
- As imagens do OpenFake e do VISION ficam em `data/raw/` (fora do git): a máquina da apresentação
  precisa ter rodado os downloads e `scripts/experimento_fotos.py tudo` e `mistura`.
- Para mostrar o efeito do controle de escala, rode a mesma imagem com `--escala-fotos reduzida`.

## Figuras prontas

| Arquivo | Uso |
|---|---|
| `resultados/principal/fig1_exemplo.png` | slides 5 e 8: recortes e resíduos de uma foto e de uma sintética |
| `resultados/principal/fig2_robustez.png` | slide 7: curvas de acurácia por qualidade, com IC |
| `resultados/principal/fig3_margens_C.png` | slide 7: margens por fonte; o JPEG aproxima as sintéticas do limiar |
| `resultados/principal_reduzida/fig2_robustez.png` | slide 8: as mesmas curvas com as fotos reduzidas |
| `docs/apresentacao/amostra_pareamento.png` | slide 4: foto, gerador conhecido e Midjourney da mesma cena (cópia de `data/`) |
| `docs/apresentacao/amostra_pareamento_reduzida.png` | slide 8: as mesmas cenas com as fotos reduzidas |
| `resultados/celular_resumo.md`, `resultados/escala_resumo.md` | slide 9: tabelas de celular, WhatsApp, roteamento e IA ampliada |
| `resultados/openfake_resumo.md`, `resultados/fotos_resumo.md` | slide 10: IA de 2025 e fotos por fonte |
