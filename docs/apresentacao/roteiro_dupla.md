# Roteiro da apresentação para duas pessoas (10 min, 18 slides)

Slides: [`slides.pdf`](slides.pdf). **Pessoa 1** apresenta o protocolo e as conclusões; **Pessoa 2**
apresenta as versões da amostra, a extensão e a demonstração. Os nomes podem ser trocados à
vontade; a divisão fica em cerca de 5 min para cada um.

| Bloco | Quem | Slides | Tempo | Acumulado |
|---|---|---|---|---|
| Pergunta, ideia e protocolo | Pessoa 1 | 1–8 | 4:30 | 4:30 |
| Amostra maior e extensão | Pessoa 2 | 9–15 | 3:35 | 8:05 |
| Conclusões | Pessoa 1 | 16 | 0:30 | 8:35 |
| Demonstração com imagem escolhida | Pessoa 2 | 17 | 1:05 | 9:40 |
| Encerramento e perguntas | Pessoa 1 | 18 | 0:20 | 10:00 |

> **Antes de começar (uns 5 min antes):** escolha as imagens que vão testar ao vivo e deixe-as numa
> pasta fácil (por exemplo a Área de Trabalho). Abra o terminal na pasta do projeto e rode
> `python src/classificar.py --modelo geral --interativo`. Ele treina os modelos dos dois canais uma
> única vez (cerca de 2 min) e fica esperando: depois disso cada imagem sai na hora. Deixe essa janela
> aberta, minimizada, até o slide 17.

---

## Pessoa 1 · slides 1 a 8 (4:30)

**Slide 1 · Título (0:15)**
> Boa tarde. Eu sou [nome], este é [nome], e o nosso projeto pergunta se dá para distinguir uma
> fotografia de uma imagem gerada por IA usando só compressão.

**Slide 2 · A pergunta (0:30)**
> A ideia vem da teoria da informação: um modelo que comprime bem uma imagem "entende" a estatística
> dela. Esse princípio já foi usado para classificar textos. Testamos duas coisas: se o modelo separa
> melhor olhando os pixels ou as diferenças entre pixels vizinhos, e quanto disso resiste ao JPEG.

**Slide 3 · A ideia (0:45)**
> Treinamos dois modelos PPM: um só com fotos e outro só com imagens de IA. Para classificar uma
> imagem nova, tiramos um recorte de 256 por 256, transformamos em símbolos e perguntamos aos dois
> modelos quantos bits por símbolo eles gastariam para descrevê-la. Isso é a entropia cruzada. A
> diferença d é o custo do modelo de fotos menos o custo do modelo de IA: se d for positivo, o modelo
> de IA explicou melhor a imagem, e ela é classificada como IA.

**Slide 4 · Dados (0:30)**
> As fotos são RAW de três câmeras Nikon, do RAISE, reveladas por nós. As imagens de IA são do
> Synthbuster, geradas a partir da descrição das mesmas cenas. SDXL e DALL·E 2 entram no treino;
> o Midjourney fica só no teste, para medir um gerador nunca visto.

**Slide 5 · Representações e métodos (0:35)**
> Comparamos três métodos. A: PPM dos pixels. B: um histograma das diferenças entre vizinhos, sem
> contexto. C: PPM dessas mesmas diferenças, com contexto. A diferença tira o brilho local e deixa as
> variações finas, onde aparecem ruído de sensor e artefatos de geração.

**Slide 6 · Resultado (0:40)**
> O PPM de resíduos, o C, foi o melhor: 94,2% de acurácia balanceada, contra 88,3% dos pixels e 83,3%
> do histograma. As duas diferenças têm intervalo de confiança sem o zero. No Midjourney, que o modelo
> não viu, o C mantém 94,2%.

**Slide 7 · Robustez ao JPEG (0:35)**
> Com JPEG o desempenho cai: em qualidade 70, o C vai para 80,8%. Mas os erros são todos imagens de IA
> classificadas como foto, e a AUC continua 0,96: o JPEG desloca o limiar, o sinal não some. Treinar
> já em JPEG recupera boa parte da queda.

**Slide 8 · O que o classificador aprende (0:40)**
> Aqui veio a primeira surpresa. As fotos têm quase 5 mil pixels de largura; as imagens de IA, cerca
> de mil. O recorte da foto é um "zoom" escuro e ruidoso. Quando reduzimos as fotos ao tamanho das
> sintéticas, o C cai para 81,7% e empata com os pixels. Parte da vantagem vinha da escala, não da IA.
> Passo para o [nome].

---

## Pessoa 2 · slides 9 a 15 (3:35)

**Slide 9 · O que mudamos depois (0:20)**
> Depois fizemos duas mudanças, uma de cada vez: primeiro uma amostra três vezes maior, depois quatro
> recortes por imagem em vez de um.

**Slide 10 · V1 → V2 (0:30)**
> Com mais cenas, os intervalos de confiança caíram pela metade, de 12,4 para 6,5 pontos, e os
> resultados novos ficaram dentro dos intervalos antigos. A vantagem do contexto sobre o histograma
> passou a ser significativa em todas as condições.

**Slide 11 · V2 → V3 (0:25)**
> Quatro recortes mudaram pouco: de menos 4 a mais 4 pontos, quase sempre dentro do acaso, com um teste
> quase cinco vezes mais lento.

**Slide 12 · Celular e WhatsApp (0:40)**
> Aí fomos para fora do laboratório: fotos de 35 celulares, com teste só em aparelhos nunca vistos. O
> modelo cai para 77%. E, quando a foto passa pelo WhatsApp, cai para 59%: a redução apaga o ruído do
> sensor e mais da metade das fotos vira "IA". A solução foi detectar o canal pelo próprio arquivo e
> usar um especialista para cada canal: 76% nos dois.

**Slide 13 · Ampliar a IA (0:25)**
> Uma ideia natural seria ampliar a IA até o tamanho de uma foto. Não funciona: o modelo aprende que
> "interpolação é IA". Fotos ampliadas viram IA, e a IA que não foi ampliada passa como foto.

**Slide 14 · IA de 2025 (0:35)**
> O caminho certo foi usar IA que já nasce grande. Com 20 geradores de 2025 do OpenFake no treino, os
> geradores nunca vistos sobem de 69 para 77%, e a IA do tamanho de uma foto, de 59 para 73%. Mas
> apareceu outro problema: fotos de câmera, editadas, passaram a ser chamadas de IA.

**Slide 15 · Dois modelos de foto (0:40)**
> Então criamos dois modelos de foto, um de celular e um de câmera, e vale o que comprimir melhor. Com
> isso, o acerto fica entre 75 e 84% em todas as fontes, inclusive numa coleção que o modelo nunca viu.
> Quando ele pode responder "inconclusivo" nas margens pequenas, sobe para 80 a 89%. A limitação que
> sobra: depois do WhatsApp, foto de câmera e IA se confundem, em torno de 60%.

---

## Pessoa 1 · slide 16 (0:30)

**Slide 16 · Conclusões (0:30)**
> O que se sustenta: o contexto entre resíduos ajuda, em todas as versões. O que depende: a vantagem
> sobre os pixels depende da escala, e o JPEG desloca o limiar. E a lição mais geral: o modelo aprende
> o que separa as classes no treino, seja o sinal da IA ou um atalho, e cada atalho só apareceu quando
> testamos com uma fonte que não o tinha. Fora do laboratório, ele serve como triagem, não como veredito.

---

## Pessoa 2 · slide 17: demonstração (1:05)

Traga para a frente a janela do terminal que ficou esperando (`Imagem:`). Mostre a imagem escolhida
(abra no visualizador ou no próprio slide), depois arraste o arquivo para dentro do terminal (ou cole
o caminho) e aperte Enter. A resposta sai em menos de 1 s.

**Fala (0:20), com a imagem na tela, antes do Enter**
> Esta imagem nós escolhemos [ou: foi trazida por alguém daqui], e o modelo nunca a viu. Antes da
> resposta: quem acha que é foto? E quem acha que é IA?

**Aperte Enter. Fala (0:30), com o resultado na tela**
> O programa detectou o canal pelo arquivo, nativo ou WhatsApp, mediu quantos bits cada modelo
> gastaria (celular, câmera e IA) e calculou d. [Ler a decisão.] E a resposta certa é [foto / IA]:
> [acertou / errou]. [Se errou ou saiu "inconclusivo":] isso faz parte do resultado: fora do
> laboratório ele acerta cerca de três em cada quatro imagens, e "inconclusivo" é a resposta quando a
> margem é pequena demais.

**Se sobrar tempo (0:15):** arraste outra imagem; o terminal continua esperando. Para encerrar,
aperte Enter com a linha vazia.

Dicas para escolher a imagem:
- **Melhor caso:** a foto original do celular ou da câmera, ou a imagem de IA baixada direto do
  gerador. Imagens que passaram pelo WhatsApp caem no canal em que foto de câmera e IA se confundem.
- Prints de tela e imagens menores que 256 × 256 não servem.
- Ensaiem antes com as imagens que vão usar: se uma der um resultado ruim, troquem, ou mostrem como
  exemplo de limitação.

---

## Pessoa 1 · slide 18 (0:20)

**Slide 18 · Próximos passos e perguntas (0:20)**
> Os próximos passos são celulares recentes, fotos de câmera que passaram pelo WhatsApp no treino,
> mais geradores e calibrar a margem como probabilidade. O código está no GitHub. Obrigado; ficamos à
> disposição para perguntas.

---

## Se algo der errado na demonstração

- **Esqueceram de deixar o terminal pronto:** não comecem o treino ao vivo (leva 2 min); mostrem a
  tabela do slide 17 (resultados já conferidos) e sigam para o slide 18.
- **"Não foi possível classificar":** o caminho está errado ou o arquivo não é imagem; arraste o
  arquivo de novo para o terminal.
- **Terminal fechado sem querer:** `python src/classificar.py --modelo geral imagem.jpg` classifica
  uma imagem só, mas treina de novo (cerca de 1 min).
