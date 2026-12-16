# Roteiro da apresentação para duas pessoas (10 min, 11 slides)

Slides: [`slides.pdf`](slides.pdf). O trabalho é contado como uma história só: a pergunta, o método,
o que o modelo aprende de verdade e o classificador que resultou disso. **Pessoa 1** apresenta a
pergunta, o método e o primeiro resultado; **Pessoa 2** apresenta os atalhos, o classificador final
e a demonstração. Os nomes podem ser trocados à vontade; cada um fala cerca de 5 min.

| Bloco | Quem | Slides | Tempo | Acumulado |
|---|---|---|---|---|
| Pergunta, método e dados | Pessoa 1 | 1–4 | 3:15 | 3:15 |
| O contexto ajuda | Pessoa 1 | 5 | 1:00 | 4:15 |
| Atalhos e classificador final | Pessoa 2 | 6–8 | 3:00 | 7:15 |
| Conclusões | Pessoa 1 | 9 | 0:45 | 8:00 |
| Demonstração com imagem escolhida | Pessoa 2 | 10 | 1:30 | 9:30 |
| Próximos passos e perguntas | Pessoa 1 | 11 | 0:30 | 10:00 |

> **Antes de começar (uns 5 min antes):** deixe as imagens que vão testar numa pasta fácil (por
> exemplo `demo_imagens`, ou a Área de Trabalho). Abra o terminal na pasta do projeto e rode
> `python src/classificar.py --modelo geral --interativo`. Ele treina os modelos uma única vez
> (cerca de 2 min) e fica esperando: depois disso cada imagem sai na hora. Deixe a janela aberta,
> minimizada, até o slide 10.

---

## Pessoa 1 · slides 1 a 5 (4:15)

**Slide 1 · Título (0:15)**
> Boa tarde. Eu sou [nome], este é [nome]. O nosso projeto pergunta se dá para distinguir uma
> fotografia de uma imagem gerada por IA usando só compressão, e até onde isso funciona fora do
> laboratório.

**Slide 2 · A ideia (1:00)**
> A ideia vem da teoria da informação: um modelo que comprime bem uma imagem conhece a estatística
> dela. Então treinamos dois compressores PPM, um só com fotografias e outro só com imagens de IA.
>
> *(seguindo o diagrama da esquerda para a direita)* Para classificar uma imagem nova, tiramos um
> recorte de 256 por 256 do centro e transformamos em símbolos, uns 65 mil. Cada compressor diz
> quantos bits por símbolo gastaria para descrever esse recorte. Esse custo é a entropia cruzada, a
> fórmula de baixo: quanto melhor o modelo prevê a imagem, menos bits ele gasta.
>
> A decisão é a diferença d: custo do modelo de fotos menos custo do modelo de IA. Se d for positivo,
> o modelo de IA explicou melhor a imagem, e ela é classificada como IA.
>
> Por que compressão? O modelo é pequeno, treina em segundos e cada decisão é uma diferença de bits
> que dá para interpretar. A mesma ideia já foi usada para classificar textos.

**Slide 3 · Pixels ou resíduos (1:00)**
> O recorte pode virar símbolos de duas formas. *(apontando a coluna "imagem")* A primeira são os
> pixels: o brilho de cada ponto. *(apontando a coluna "resíduo")* A segunda são os resíduos: a
> diferença de brilho entre cada pixel e o vizinho da esquerda. Onde a imagem é lisa, o resíduo é
> zero, esse cinza médio. Sobram as bordas e os detalhes finos, que é onde estão o ruído do sensor da
> câmera e as marcas do gerador. Vejam a diferença: o resíduo da foto é quase todo cinza com ruído
> fino; o da IA tem bordas fortes por toda parte.
>
> Comparamos três métodos. A, o PPM dos pixels. B, um histograma dos resíduos: só conta com que
> frequência cada resíduo aparece, sem olhar os vizinhos. C, o PPM dos resíduos: os mesmos resíduos
> do B, mas olhando os vizinhos. Como B e C usam os mesmos dados, a diferença entre eles mostra
> quanto vale o contexto.

**Slide 4 · Dados (1:00)**
> Começamos no laboratório e fomos ampliando as fontes até as imagens do dia a dia.
> *(da esquerda para a direita)* Fotos RAW de câmeras Nikon, que nós mesmos revelamos; fotos de 35
> celulares, no original e depois de passar pelo WhatsApp; fotos de câmera e editadas, de bancos de
> imagem e do Reddit. Do lado da IA, nove geradores de 2022 e 2023, criados a partir das mesmas cenas
> das fotos, e vinte geradores de 2025, que já produzem imagens grandes.
>
> A regra mais importante: o teste só tem o que o modelo nunca viu. Cenas, celulares, geradores e
> uma coleção de fotos inteira ficam fora do treino. Fotos tiradas em sequência ficam juntas, e as
> duplicadas foram excluídas, para nenhuma quase-cópia vazar para o teste. E dividimos em três
> partes: o treino ensina os modelos, a validação escolhe os ajustes, como a ordem do contexto, e o
> teste é usado uma vez só, no fim.

**Slide 5 · Olhar os vizinhos ajuda (1:00)**
> No laboratório, o resultado foi claro. O PPM dos resíduos, o C, acertou 94,2%, contra 88,3% dos
> pixels e 83,3% do histograma. A diferença de quase 11 pontos entre C e B é o ganho de olhar os
> vizinhos, e ela se manteve em todas as versões que testamos. *(apontando os cartões)* Num gerador
> que o modelo nunca viu, o Midjourney, o C mantém os 94,2%. E com uma amostra três vezes maior o
> intervalo de confiança caiu pela metade e os valores se mantiveram.
>
> Só que 94% num laboratório não garante nada fora dele. Passo para o [nome], que vai mostrar o que
> o modelo estava aprendendo de verdade.

---

## Pessoa 2 · slides 6 a 8 (3:00)

**Slide 6 · Cada atalho só aparece quando o teste não o tem (1:15)**
> Um classificador aprende qualquer coisa que separe as classes no treino, seja o sinal da IA ou um
> atalho. E um atalho só aparece quando testamos com uma fonte que não o tem. Achamos cinco.
>
> *(linha a linha, rápido)* **Escala:** as fotos tinham 5 mil pixels e as imagens de IA, mil; o
> recorte da foto era um "zoom". Quando reduzimos as fotos, o C caiu de 94 para 82%.
> **JPEG:** comprimida em qualidade 70, a IA passa a "parecer foto", e a acurácia cai para 81%; mas a
> AUC continua 0,96, então o sinal não some, só o limiar se desloca.
> **Ruído do sensor:** quando a foto de celular passa pelo WhatsApp, o ruído some e mais da metade das
> fotos vira "IA".
> **Interpolação:** se ampliamos a IA até o tamanho de foto, o modelo aprende que "ampliado é IA", e
> 95% das fotos ampliadas viram IA.
> **Tipo de foto:** com um modelo de foto treinado só com celular, fotos de câmera editadas quase
> nunca são reconhecidas como foto.
>
> A lição foi uma só: as duas classes precisam passar pela mesma cadeia, e o treino precisa de fontes
> variadas.

**Slide 7 · O classificador final (0:50)**
> Foi isso que montamos. *(seguindo o diagrama)* Primeiro, um detector olha a qualidade do JPEG e o
> tamanho e decide se a imagem é original ou veio do WhatsApp. Em cada canal há um especialista, e a
> IA do treino passou pelo mesmo JPEG ou WhatsApp que as fotos. Depois, três modelos medem os bits:
> foto de celular, foto de câmera e IA, incluindo IA de 2025, que já nasce grande. Vale o modelo de
> foto que comprimir melhor contra o de IA.
>
> O τ é um pequeno ajuste do limiar, escolhido na validação, porque ficar com o melhor de dois modelos
> de foto dá uma leve vantagem para "foto". E, quando a margem é pequena, ele responde "inconclusivo"
> em vez de arriscar.

**Slide 8 · Fora do laboratório (0:55)**
> O resultado com fotos e IA que o modelo nunca viu: entre 75 e 84% de acerto, em todas as fontes,
> inclusive numa coleção inteira, o DOCCI, que ficou fora do treino, e contra sete geradores de 2025
> nunca vistos. Quando ele pode dizer "inconclusivo" nas margens pequenas, sobe para 80 a 89%,
> deixando sem resposta de 17 a 32% das imagens.
>
> É menos que os 94% do laboratório, mas essa queda mede o que eram atalhos, não um modelo pior. O
> limite que sobra: depois do WhatsApp, foto de câmera e IA se confundem, em torno de 60%; aí ele
> serve só como triagem. Passo de volta para o [nome].

---

## Pessoa 1 · slide 9 (0:45)

**Slide 9 · Conclusões (0:45)**
> Resumindo em quatro pontos. Primeiro, o contexto ajuda: o PPM dos resíduos supera o histograma em
> todas as versões. Segundo, atalhos enganam: escala, JPEG, ruído e tipo de foto inflam o resultado do
> laboratório. Terceiro, por isso é preciso testar fora: cada atalho só apareceu com uma fonte que não
> o tinha. E quarto, o classificador final serve como triagem: 75 a 84% em imagens originais.
>
> A frase que resume o trabalho: um compressor pequeno e interpretável separa foto de IA, desde que
> foto e IA passem pela mesma cadeia e o treino tenha fontes variadas. Agora o [nome] vai testar ao
> vivo.

---

## Pessoa 2 · slide 10: demonstração (1:30)

Traga para a frente a janela do terminal que ficou esperando (`Imagem:`). Mostre a imagem escolhida
(no visualizador), depois arraste o arquivo para dentro do terminal (ou cole o caminho) e aperte
Enter. A resposta sai em menos de 1 s.

**Fala (0:20), com a imagem na tela, antes do Enter**
> Esta imagem [nós escolhemos / foi trazida por alguém daqui], e o modelo nunca a viu. Antes da
> resposta: quem acha que é foto? E quem acha que é IA?

**Aperte Enter. Fala (0:40), com o resultado na tela**
> O programa detectou o canal pelo arquivo, mediu quantos bits cada modelo gastaria (celular, câmera e
> IA) e calculou d. [Ler a decisão.] E a resposta certa é [foto / IA]: [acertou / errou].
> [Se errou ou saiu "inconclusivo":] isso faz parte do resultado: fora do laboratório ele acerta cerca
> de três em cada quatro imagens, e "inconclusivo" é a resposta quando a margem é pequena demais.

**Segunda imagem (0:30):** arraste outra imagem, de preferência da outra classe; o terminal continua
esperando. Para encerrar, aperte Enter com a linha vazia.

Imagens prontas em `demo_imagens` (todas do teste, nunca usadas no treino, já conferidas):

| Arquivo | O que é | d esperado | Decisão |
|---|---|---|---|
| `imagem_1.jpg` | foto de câmera (DOCCI, coleção nunca vista) | −0,122 | fotografia |
| `imagem_2.png` | IA (Ideogram 2.0, gerador de 2025 nunca visto) | +0,129 | IA |
| `imagem_3.jpg` | foto de celular (Huawei P9 Lite, aparelho nunca visto) | −0,179 | fotografia |

Dicas para escolher outras imagens:
- **Melhor caso:** a foto original do celular ou da câmera, ou a imagem de IA baixada direto do
  gerador. Imagens que passaram pelo WhatsApp caem no canal em que foto de câmera e IA se confundem.
- Prints de tela e imagens menores que 256 × 256 não servem.
- Ensaiem antes com as imagens que vão usar: se uma der um resultado ruim, troquem, ou mostrem como
  exemplo de limitação.

---

## Pessoa 1 · slide 11 (0:30)

**Slide 11 · Próximos passos e perguntas (0:30)**
> Os próximos passos são celulares recentes, que já tratam a imagem com redes neurais, o WhatsApp
> atual e fotos de câmera recomprimidas no treino, mais geradores, um contexto em duas dimensões no
> PPM e calibrar a margem como probabilidade. O código está no GitHub. Obrigado; ficamos à disposição
> para perguntas.

---

## Perguntas prováveis

- **Por que τ?** Ficar com o melhor de dois modelos de foto dá a "foto" uma pequena vantagem em toda
  imagem. O τ, escolhido na validação, compensa: sem ele, um terço da IA de teste passava como foto.
- **Por que validação e teste separados?** A validação decide (ordem K, τ, limiar de inconclusivo);
  o teste só mede, uma vez. Escolher no teste seria ver a prova antes.
- **O que é o histograma (B)?** É o PPM sem memória: mesmos resíduos, sem olhar os vizinhos. A
  diferença C − B é o valor do contexto.
- **Funciona com foto do WhatsApp?** Com fotos de celular, razoavelmente; com fotos de câmera e IA
  recomprimidas, fica perto de 60%. O WhatsApp atual (1600 px) ainda cai no canal "original".

## Se algo der errado na demonstração

- **Esqueceram de deixar o terminal pronto:** não comecem o treino ao vivo (leva 2 min); mostrem a
  tabela do slide 10 (resultados já conferidos) e sigam para o slide 11.
- **"Não foi possível classificar":** o caminho está errado ou o arquivo não é imagem; arraste o
  arquivo de novo para o terminal.
- **Terminal fechado sem querer:** `python src/classificar.py --modelo geral imagem.jpg` classifica
  uma imagem só, mas treina de novo (cerca de 1 min).
