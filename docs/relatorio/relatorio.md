# Relatório — Fotografia ou imagem de IA? Classificação por compressão PPM sob diferentes qualidades JPEG (ITI 2026.2)

**Emmanuel Aprígio Cavalcanti dos Santos** e **Kaio César de Oliveira Barreto** · Introdução à Teoria da Informação — 2026.2

> Números da amostra 180 / 60 / 60 (semente 42), de `resultados/principal/`,
> `resultados/principal_reduzida/` e `resultados/treino_q85/` (`metricas.md`, `comparacoes.csv`,
> `erros_por_fonte.csv`, `execucao.json`); os dados, de `data/auditoria.txt` e
> `data/auditoria_reduzida.txt`. Se a amostra for ampliada (`docs/plano_melhorias.md`, item 2), as
> tabelas devem ser refeitas a partir desses arquivos. A seção 5 (extensão para fotos de celular,
> WhatsApp e IA recente) usa `resultados/celular_resumo.md`, `escala_resumo.md`,
> `openfake_resumo.md` e `fotos_resumo.md`; a análise detalhada está em
> `docs/limitacoes_classificador_geral.md`.

## 1. Introdução

Este trabalho usa modelos de compressão como classificadores. Dois modelos PPM, um treinado com
fotografias de câmera e outro com imagens geradas por IA, tentam prever a mesma sequência de valores
extraída de uma imagem nova. A imagem é atribuída à classe cujo modelo gasta menos bits para
descrevê-la. A pergunta é se essa separação melhora quando o modelo recebe **diferenças entre
pixels vizinhos** em vez dos próprios pixels, e quanto da vantagem resiste à compressão **JPEG**.

### 1.1 Contextualização

Detectores de imagens sintéticas costumam ser redes neurais treinadas em grandes conjuntos de dados.
Eles funcionam bem nas fontes que viram no treino, mas é difícil saber que pista estão usando. Um
classificador por compressão é o extremo oposto: o modelo é pequeno, cada decisão é uma diferença de
comprimento de código que pode ser interpretada, e o mesmo princípio já foi usado para classificar
textos (Frank, Chui e Witten, 2000).

Estudos de imagens sintéticas encontraram padrões característicos nos **resíduos**, isto é, no que
sobra da imagem depois de retirar o conteúdo previsível (Corvi et al., 2023). Subtrair o pixel vizinho
é a forma mais simples de resíduo: remove o nível local de brilho e deixa as variações finas, onde
se misturam bordas, ruído de captura, processamento e artefatos de geração. O JPEG quantiza
justamente essas variações finas (Wallace, 1992). Por isso, também medimos o que acontece com o
classificador quando as imagens de teste passam por JPEG de qualidade 95, 85 e 70.

### 1.2 Fundamentação teórica

**Comprimento de código e entropia cruzada.** Um evento de probabilidade p custa idealmente
−log₂ p bits. Para uma sequência x = (x₁, …, x_N) extraída da imagem, o comprimento sob um modelo M e
o custo médio por símbolo são

$$
L_M(x) = \sum_{i=1}^{N} -\log_2 P_M(x_i \mid \text{contexto}_i) \qquad h_M(x) = \frac{L_M(x)}{N}
$$

A grandeza h_M(x) é a **entropia cruzada empírica** da amostra sob o modelo: quanto melhor o modelo
prevê a sequência, menor ela é. Não é preciso codificar de fato; o comprimento ideal basta para
comparar os modelos.

**Regra de decisão.** Com probabilidades a priori iguais para as classes, escolher o menor comprimento
equivale a escolher a classe que atribui maior probabilidade à sequência:

$$
d(x) = h_{\text{foto}}(x) - h_{\text{IA}}(x) \qquad d > 0 \Rightarrow \text{IA} \qquad d \le 0 \Rightarrow \text{fotografia}
$$

O limiar é zero. Um empate exato vai para "fotografia", e o número de empates é informado. A margem d
é um escore em bits por símbolo, não uma probabilidade calibrada de origem.

**PPM com escape C e exclusão.** O PPM (Cleary e Witten, 1984) estima a probabilidade do próximo
símbolo a partir dos K símbolos anteriores. Começa pela maior ordem disponível; se o símbolo não foi
visto naquele contexto, paga um escape e desce uma ordem, até a ordem −1, uniforme. No método C
(Moffat, 1990), com F a soma das contagens e T o número de símbolos distintos de um contexto,

$$
P(s) = \frac{c(s)}{F + T} \qquad P(\text{escape}) = \frac{T}{F + T}
$$

Com **exclusão**, os símbolos de um contexto do qual se escapou são retirados das ordens inferiores.
Quando todos os símbolos ainda permitidos já foram vistos, o escape é impossível e recebe massa zero.

**Resíduos.** Para a luminância Y de uma linha, o resíduo horizontal é r_j = Y_j − Y_{j−1}, de −255 a
255 (511 símbolos). Ele retira o nível local de brilho e expõe a distribuição das variações.

### 1.3 Objetivos e hipóteses

- Implementar um classificador que, para cada imagem, calcula h_foto e h_IA com modelos PPM
  estáticos treinados por classe, e devolve a decisão e a margem.
- Comparar três métodos nas mesmas cenas: PPM de pixels (A), histograma de resíduos (B) e PPM de
  resíduos (C).
- Medir a robustez a JPEG Q95, Q85 e Q70 e a generalização para um gerador não visto no treino.
- Na extensão (seção 5), verificar se o método funciona fora do cenário controlado: fotos de
  celular, imagens que passaram pelo WhatsApp, geradores de 2025 e fotos de câmera editadas.

| Hipótese | Observação esperada |
| --- | --- |
| **H1 · Representação** | O PPM de resíduos (C) tem acurácia balanceada maior que o PPM de pixels (A) na referência. |
| **H2 · Ordem local** | O PPM de resíduos (C) supera o histograma dos mesmos resíduos (B). |
| **H3 · JPEG** | Com JPEG no teste, a separação entre as classes pode diminuir; cada qualidade é avaliada sem pressupor queda monotônica. |

## 2. Materiais e métodos

O núcleo PPM foi escrito em C++17 e é chamado do Python 3 por `ctypes`. A preparação dos dados, o
experimento e as métricas usam NumPy, Pillow, rawpy (LibRaw), scikit-learn e Matplotlib. O código
está em [github.com/emmano2997/ppm-image-forensics](https://github.com/emmano2997/ppm-image-forensics).

### 2.1 Organização do código

| Arquivo | Responsabilidade |
| --- | --- |
| `src/preparar.py` | sorteio das cenas e partições, revelação RAW, recortes, JPEG, controle de escala e auditoria |
| `src/simbolos.py` | imagem decodificada → linhas de pixels (0..255) ou de resíduos (0..510) |
| `src/ppm_estatico/StaticPPM.hpp` | PPM estático com escape C e exclusão, alfabeto arbitrário |
| `src/ppm.py` | interface Python do núcleo C++: `treinar(linhas)`, `custo(linhas)` |
| `src/experimento.py` | treino por classe, escolha de K na validação e escores por imagem |
| `src/avaliar.py` | métricas, bootstrap por cena e figuras |
| `src/classificar.py` | classifica imagens avulsas: modelos do experimento principal, de celular (`--modelo celular`) ou geral (`--modelo geral`) |
| `scripts/baixar_raise.py` | download dos NEF do RAISE-1k |
| `scripts/baixar_vision.py`, `scripts/baixar_openfake.py` | download das fotos de celular (VISION) e da IA e das fotos do OpenFake (extensão, seção 5) |
| `scripts/experimento_celular.py`, `experimento_escala.py`, `experimento_openfake.py`, `experimento_fotos.py` | experimentos da extensão (seção 5) |
| `tests/` | testes da p. 6 do protocolo e ensaio de ponta a ponta com dados falsos (32 testes) |

**Reaproveitamento do trabalho anterior.** O modelo partiu do compressor PPM-C da disciplina
([github.com/kaiocesarb15/PPM-C](https://github.com/kaiocesarb15/PPM-C), commit `3ac163c`), incluído
como submodule e não modificado. O `StaticPPM` reaproveita dele a função de espalhamento e a
organização de contextos e exclusão, com seis mudanças exigidas pelo protocolo: alfabeto de 511
símbolos, modelo estático (treina e congela), atualização de todos os sufixos no treino, contadores de
32 bits sem rescale, custo ideal em ponto flutuante em vez do codificador aritmético e reinício do
contexto a cada linha. As diferenças estão detalhadas em `docs/ppm-c.docx`.

### 2.2 Dados

**Fotografias.** RAISE-1k (Dang-Nguyen et al., 2015): 1.000 fotos RAW (NEF) de câmeras Nikon D7000,
D90 e D40, nunca processadas.

**Imagens sintéticas.** Synthbuster (Bammey, 2023): 9 geradores × 1.000 imagens, criadas a partir de
descrições das cenas do RAISE-1k. O pareamento com as fotos é por tema, não pixel a pixel. Foram
usados **Stable Diffusion XL** e **DALL·E 2** como geradores conhecidos e **Midjourney v5** como
gerador reservado, visto só no teste externo. As sintéticas usadas estão em PNG: lado menor de
1.024 pixels no DALL·E 2, de 576 a 1.024 no SDXL e de 896 no Midjourney v5.

**Seleção.** Entram as cenas com imagem legível de pelo menos 256 × 256 nos três geradores. Todas as
1.000 cenas satisfazem essa condição, mas a primeira auditoria encontrou fotos repetidas no próprio
RAISE-1k: **6 pares de IDs diferentes com o mesmo NEF** (mesmo SHA-256 e metadados idênticos no CSV,
exceto a data de cadastro). O `sortear` passou a excluir a segunda ocorrência de cada par, o que
deixou **994 cenas elegíveis**; as exclusões e seus motivos estão em `data/exclusoes.csv`.

**Partições.** Com semente 42, foram sorteadas 20 cenas de piloto e 300 cenas para o experimento.

| Partição | Cenas | Fotografias | Imagens sintéticas |
| --- | --- | --- | --- |
| Treino | 180 | 180 | 180 (90 SDXL, 90 DALL·E 2) |
| Validação | 60 | 60 | 60 (30 + 30) |
| Teste principal | 60 | 60 | 60 (30 + 30) |
| Teste externo | as mesmas 60 | as mesmas 60 | 60 Midjourney v5 |

Cada cena entra com uma única imagem sintética conhecida, sorteada de forma balanceada. O RAISE-1k
tem rajadas de fotos quase idênticas: com janela de 2 minutos entre fotos consecutivas da mesma
câmera, 421 das 994 fotos elegíveis formam 172 grupos. O sorteio foi feito **por grupo**, para que
fotos da mesma sequência nunca fiquem em partições diferentes (57 grupos com mais de uma foto
entraram na amostra). A auditoria confirmou **0** cenas, sequências ou duplicatas exatas (SHA-256)
em mais de uma partição.

A distribuição de fontes não é uniforme. A Nikon D7000 domina todas as partições (129 das 180 fotos
de treino e 52 das 60 de teste); a D90 tem 49 fotos no treino e 7 no teste, e a D40 só 3 no total.
Quanto aos assuntos (coluna `Keywords` do CSV), cerca de 84% das cenas são externas em todas as
partições, mas o teste tem mais paisagens (47%, contra 27% no treino) e menos objetos (7%, contra
18%).

A auditoria não encontrou imagem sintética usada que já estivesse em JPEG na origem: todas são PNG.
O viés de "JPEG prévio só em uma das classes" descrito por Grommelt et al. (2024) não se aplica a
esta amostra.

### 2.3 Representações

1. **Referência comum.** Os RAW foram revelados com rawpy 0.27.1 / LibRaw 0.22.1, com balanço de
   branco da câmera, brilho automático desligado e saída sRGB de 8 bits. As imagens sintéticas
   tiveram a orientação EXIF aplicada e o perfil de cor convertido para sRGB. De cada imagem,
   extraiu-se o **recorte central de 256 × 256 em resolução nativa**, salvo em PNG.
2. **Condições JPEG.** Cada recorte de referência foi comprimido de forma independente em JPEG Q95,
   Q85 e Q70, com o mesmo codificador (Pillow 12.3.0, libjpeg 6.2) e subamostragem 4:2:0 nas duas
   classes. Cada JPEG foi reaberto antes da extração.
3. **Símbolos.** Da luminância Y, em inteiros com sinal, extraíram-se duas sequências por linha:
   pixels Y[:, 1:] (alfabeto de 256) e resíduos Y[:, 1:] − Y[:, :-1] + 255 (alfabeto de 511). Omitir
   a primeira coluna nos pixels iguala o orçamento: **65.280 símbolos por recorte** nas duas
   representações. O contexto é descartado na troca de linha.
4. **Controle de escala (extensão).** As fotos têm de 4288 × 2848 a 4928 × 3264 pixels, e as
   sintéticas, lado menor entre 576 e 1.024. Em resolução nativa, o recorte de 256 × 256 mostra uma
   fração muito menor da cena na foto. Numa segunda variante, cada foto revelada foi reduzida
   (Pillow, filtro LANCZOS) até o lado menor ficar igual ao da imagem sintética do gerador conhecido
   da mesma cena, **antes** do recorte. O fator de redução variou de 1,97 a 5,69 (mediana 3,20). As
   sintéticas não mudam.

"Referência" significa o recorte antes da recompressão do estudo, não necessariamente uma imagem
sem nenhum JPEG prévio.

### 2.4 Modelo PPM estático

Para cada classe e representação, o modelo mantém um mapa contexto → contagens. No treino, a cada
posição, o símbolo é incrementado em **todos os sufixos** de ordem 0 até K. As contagens são
congeladas antes da validação e do teste; pontuar uma imagem não altera o modelo. A probabilidade de
cada símbolo segue o pseudocódigo da p. 5 do protocolo (escape C, exclusão, massa de escape zero em
contexto completo e ordem −1 uniforme), e o custo é a soma de −log₂ p em ponto flutuante de 64 bits.

A implementação foi verificada pelos testes da p. 6: o exemplo à mão (3/6, 1/6, 2/6), a soma das
probabilidades igual a 1 com tolerância de 10⁻¹² em contextos vazios, completos e com exclusões,
custos idênticos ao pontuar a mesma imagem duas vezes, nenhuma transição registrada entre linhas e
65.280 símbolos por recorte. Além disso, as probabilidades e os custos coincidem com os de uma
transcrição direta do pseudocódigo em Python puro.

### 2.5 Métodos comparados

| Método | Entrada | Finalidade |
| --- | --- | --- |
| **A** · PPM de pixels | tons de cinza | medir a ideia original com contexto |
| **B** · Histograma | resíduos | testar o poder das frequências sem contexto |
| **C** · PPM de resíduos | os mesmos resíduos | medir o ganho da dependência entre vizinhos |
| **C0** · PPM de resíduos, ordem 0 | os mesmos resíduos | separar o ganho de contexto do efeito da suavização (opcional) |

No método B, cada classe tem uma distribuição marginal com suavização de Laplace,
P(s) = (n_s + 1)/(N + 511), com o mesmo custo médio e o mesmo limiar.

### 2.6 Protocolo experimental

1. **Treino.** Todos os modelos foram treinados nas referências do treino: 180 recortes por classe,
   cerca de 11,75 milhões de símbolos por classe e representação.
2. **Escolha de K.** Para A e C, K ∈ {1, 2} foi escolhido separadamente pela maior acurácia
   balanceada na validação de referência, com desempate pela menor ordem. Resultado: K = 2 para A e
   K = 2 para C.
3. **Teste.** Com K e os modelos congelados, cada imagem de teste foi pontuada na referência, em Q95,
   em Q85 e em Q70, nos dois cenários: geradores conhecidos e gerador reservado. As fotos de teste
   são as mesmas nos dois cenários.
4. **Diagnóstico (extensão).** Como houve queda significativa em Q70, outro par de modelos foi
   treinado, validado (escolha de K) e testado diretamente em Q85, com as mesmas partições.
5. **Controle de escala (extensão).** Os passos 1 a 3 foram repetidos com as fotos na escala
   reduzida (seção 2.3, item 4), com as mesmas cenas e as mesmas sintéticas.

Um piloto com 20 cenas de desenvolvimento (10 / 5 / 5) validou a execução antes do teste final.
Os experimentos rodaram num notebook com Intel Core i7-1165G7 (4 núcleos, 8 threads), 8 GB de
memória e Ubuntu 24.04.5, com Python 3.12.3 e NumPy 2.2.6. No experimento principal, o treino de
cada par de modelos levou de 0,05 s (B) a 4,3 s (A, K = 2), a pontuação ficou entre 27 e 47
imagens/s nos métodos PPM (cerca de 2.500 imagens/s no histograma), e o pico de memória foi
233 MB. O experimento principal inteiro (treino, validação e 720 pontuações de teste por método)
levou 96 s; revelar os 720 originais e gerar os 2.880 recortes levou cerca de 3 min com 8 processos.

### 2.7 Métricas

A classe positiva é **IA**: uma fotografia classificada como IA é um falso positivo.

$$
\text{sens} = \frac{VP}{VP + FN} \qquad \text{espec} = \frac{VN}{VN + FP} \qquad \text{AB} = \frac{\text{sens} + \text{espec}}{2}
$$

O nível de acaso da acurácia balanceada (AB) é 0,50. A ROC-AUC usa a margem d como escore crescente
de IA. Os intervalos de 95% vêm de um **bootstrap pareado por cena**: 2.000 réplicas sorteando IDs de
cena do teste com reposição, preservando todos os métodos, imagens e versões de cada cena sorteada. O
mesmo procedimento dá os intervalos das diferenças C − A, C − B, C − C0 e Q70 − referência.

## 3. Resultados

Na referência, o PPM de resíduos (C) acertou **94,2%** (acurácia balanceada; IC 95% de 90,0% a
98,3%) tanto nos geradores conhecidos quanto no Midjourney v5, que não entrou no treino, à frente do
PPM de pixels (88,3%) e do histograma de resíduos (83,3%). Com JPEG Q70 no teste, C caiu para 80,8%
nos geradores conhecidos, mas o Midjourney quase não foi afetado (91,7%). Treinar diretamente em Q85
recuperou a maior parte da queda (91,7% em Q85). O **controle de escala**, porém, mudou a leitura:
com as fotos reduzidas ao tamanho das sintéticas, C caiu para 81,7% e empatou com A, e em Q70 ficou
em 56,7%, perto do acaso.

### 3.1 Piloto e escolha de K

| Método | K | AB na validação (piloto, 5 + 5) | AB na validação (experimento, 60 + 60) | Contextos (classe foto) |
| --- | --- | --- | --- | --- |
| A | 1 | 0,900 | 0,783 | 257 |
| A | 2 | 0,900 | **0,900** | 24.668 |
| C | 1 | 1,000 | 0,875 | 232 |
| C | 2 | 1,000 | **0,892** | 13.211 |

No piloto, com só 5 cenas de validação, K = 1 e K = 2 empataram nos dois métodos, e a regra de
desempate escolheu K = 1. No experimento, K = 2 venceu nos dois. O piloto serviu para conferir a
execução de ponta a ponta (0 empates, 65.280 símbolos por recorte, pico de 51 MB), não para escolher
K. Com K = 2, o modelo de resíduos usa cerca de metade dos contextos do modelo de pixels, porque os
resíduos se concentram perto de zero.

### 3.2 Geradores conhecidos

![Exemplo visual: recortes e resíduos na referência e em Q70](../../resultados/principal/fig1_exemplo.png)

Acurácia balanceada (IC 95%), escala nativa:

| Condição | A | B | C | C0 |
| --- | --- | --- | --- | --- |
| Referência | 0,883 (0,825–0,942) | 0,833 (0,767–0,900) | **0,942 (0,900–0,983)** | 0,833 (0,767–0,900) |
| Q95 | 0,867 (0,800–0,925) | 0,842 (0,775–0,908) | **0,883 (0,817–0,942)** | 0,842 (0,775–0,908) |
| Q85 | 0,817 (0,750–0,875) | 0,808 (0,742–0,875) | **0,858 (0,792–0,917)** | 0,808 (0,742–0,875) |
| Q70 | 0,800 (0,733–0,867) | 0,817 (0,750–0,883) | 0,808 (0,742–0,867) | 0,817 (0,750–0,883) |

Na referência, o método C teve VP = 56, FN = 4, VN = 57 e FP = 3: sensibilidade 0,933,
especificidade 0,950 e ROC-AUC 0,979. Não houve empates.

B e C0 deram resultados idênticos em todas as células. Os dois ignoram o contexto, e com cerca de
11,75 milhões de símbolos por classe a suavização de Laplace e o escape C de ordem 0 produzem
probabilidades praticamente iguais; a coincidência funciona como checagem de consistência e mostra
que a diferença entre C e B vem do contexto, não da suavização.

### 3.3 Robustez ao JPEG

![Acurácia balanceada por condição, uma curva por método, com IC 95% por cena](../../resultados/principal/fig2_robustez.png)

| Comparação (geradores conhecidos) | Diferença | IC 95% |
| --- | --- | --- |
| C − A (referência) | +0,058 | +0,017 a +0,108 |
| C − B (referência) | +0,108 | +0,050 a +0,175 |
| C − C0 (referência) | +0,108 | +0,050 a +0,175 |
| C − B (Q70) | −0,008 | −0,067 a +0,050 |
| Q70 − referência (A) | −0,083 | −0,158 a −0,017 |
| Q70 − referência (B) | −0,017 | −0,050 a +0,017 |
| Q70 − referência (C) | **−0,133** | −0,200 a −0,075 |

A queda de C é monotônica (0,942 → 0,883 → 0,858 → 0,808), e em Q70 a vantagem sobre A e B
desaparece. Todos os erros adicionais são **imagens sintéticas classificadas como foto**: em Q70 a
especificidade de C sobe para 1,000 e a sensibilidade cai para 0,617. A ROC-AUC, porém, continua
em 0,960: as imagens seguem bem ordenadas pela margem, e o que se desloca é a posição relativa ao
limiar zero.

**Diagnóstico em Q85.** Treinando, validando e testando direto em Q85, C chegou a **0,917**
(0,867–0,967) nos geradores conhecidos, contra 0,858 com treino na referência; A foi de 0,817 para
0,875 e B de 0,808 para 0,833. No gerador reservado, C chegou a 0,967 (0,933–0,992). A recuperação
indica que boa parte da queda vem da mudança entre treino e teste, não da destruição do sinal em Q85.

### 3.4 Gerador reservado

Acurácia balanceada (IC 95%) no Midjourney v5, escala nativa (as fotos são as mesmas da seção 3.2):

| Condição | A | B | C | C0 |
| --- | --- | --- | --- | --- |
| Referência | 0,900 (0,850–0,950) | 0,892 (0,842–0,942) | **0,942 (0,900–0,983)** | 0,892 (0,842–0,942) |
| Q95 | 0,908 (0,858–0,958) | 0,892 (0,842–0,942) | **0,917 (0,867–0,967)** | 0,892 (0,842–0,942) |
| Q85 | 0,900 (0,842–0,950) | 0,883 (0,825–0,933) | **0,917 (0,867–0,967)** | 0,883 (0,825–0,933) |
| Q70 | 0,900 (0,842–0,950) | 0,883 (0,825–0,933) | **0,917 (0,867–0,967)** | 0,883 (0,825–0,933) |

O desempenho no gerador não visto é igual ao dos geradores conhecidos na referência e **mais estável
ao JPEG**: Q70 − referência de C é −0,025 (−0,075 a +0,025). As diferenças C − A (+0,042) e C − B
(+0,050) são positivas, mas seus intervalos tocam ou cruzam zero.

### 3.5 Distribuição das margens e erros por fonte

![Distribuição das margens por origem e qualidade, método C](../../resultados/principal/fig3_margens_C.png)

Erros do método C (escala nativa), por fonte:

| Fonte | Classe | Referência | Q95 | Q85 | Q70 |
| --- | --- | --- | --- | --- | --- |
| Nikon D40 | foto | 0/1 | 0/1 | 0/1 | 0/1 |
| Nikon D7000 | foto | 2/52 | 4/52 | 0/52 | 0/52 |
| Nikon D90 | foto | 1/7 | 1/7 | 1/7 | 0/7 |
| DALL·E 2 | IA | 2/30 | 6/30 | 10/30 | 13/30 |
| Midjourney v5 | IA | 4/60 | 5/60 | 9/60 | 10/60 |
| SDXL | IA | 2/30 | 3/30 | 6/30 | 10/30 |

As margens das fotos ficam concentradas numa faixa estreita (mediana perto de −0,2 bit/símbolo na
referência) e se afastam ainda mais do limiar com JPEG. As sintéticas são muito mais espalhadas; o
Midjourney tem as maiores margens (mediana perto de 1 bit/símbolo), e o DALL·E 2 é o gerador cujas
margens mais se aproximam de zero com JPEG, concentrando os erros em Q85 e Q70.

### 3.6 Controle de escala

![Acurácia balanceada por condição com as fotos reduzidas ao tamanho das sintéticas](../../resultados/principal_reduzida/fig2_robustez.png)

Acurácia balanceada (IC 95%) com as fotos reduzidas:

| Cenário · condição | A | B | C | C0 |
| --- | --- | --- | --- | --- |
| Conhecidos · referência | 0,817 (0,758–0,875) | 0,675 (0,600–0,742) | 0,817 (0,750–0,883) | 0,675 (0,600–0,742) |
| Conhecidos · Q95 | 0,792 (0,733–0,858) | 0,658 (0,583–0,725) | 0,775 (0,708–0,842) | 0,658 (0,583–0,725) |
| Conhecidos · Q85 | 0,733 (0,658–0,808) | 0,633 (0,567–0,700) | 0,725 (0,658–0,792) | 0,633 (0,567–0,700) |
| Conhecidos · Q70 | 0,708 (0,633–0,775) | 0,617 (0,550–0,683) | 0,567 (0,525–0,617) | 0,617 (0,550–0,683) |
| Midjourney · referência | 0,792 (0,733–0,858) | 0,725 (0,658–0,792) | 0,800 (0,742–0,858) | 0,725 (0,658–0,792) |
| Midjourney · Q70 | 0,792 (0,725–0,850) | 0,725 (0,658–0,792) | 0,792 (0,733–0,850) | 0,725 (0,658–0,792) |

Com as fotos reduzidas, C perdeu 0,125 nos geradores conhecidos e 0,142 no Midjourney, mas continuou
bem acima do acaso (ROC-AUC 0,906 e 0,891). C − A passou a +0,000 (−0,050 a +0,050), enquanto
C − B aumentou para +0,142 (+0,075 a +0,208). O JPEG ficou muito mais prejudicial: Q70 − referência de
C foi −0,250 (−0,325 a −0,167), com sensibilidade de 0,150 em Q70 (51 das 60 sintéticas
classificadas como foto). Os erros na referência também mudaram de lado: as fotos passaram a ter 13
falsos positivos em 60, contra 3 na escala nativa.

A auditoria registrou ainda uma diferença de **brilho** entre as classes: a luminância média dos
recortes de referência é 85,9 ± 41,9 nas fotos e 124,3 ± 35,8 nas sintéticas (0–255), porque a
revelação desliga o brilho automático. A redução de escala quase não altera esse valor (87,1 nas
fotos reduzidas).

## 4. Discussão

### 4.1 Hipóteses

- **H1 · Representação.** Confirmada apenas em resolução nativa e nos geradores conhecidos:
  C − A = +0,058 (+0,017 a +0,108) na referência. No Midjourney o intervalo de C − A cruza zero, e
  com o controle de escala a diferença desaparece (+0,000). A vantagem dos resíduos sobre os pixels
  depende, portanto, da escala das fotos.
- **H2 · Ordem local.** Confirmada e robusta. C supera B na referência nas duas escalas e nos dois
  cenários (exceto no Midjourney em escala nativa, onde o intervalo cruza zero), e C0 é idêntico a B:
  o ganho vem da dependência entre resíduos vizinhos, não da suavização. Com as fotos reduzidas a
  diferença é ainda maior (+0,142), ou seja, quando a pista de escala some, o contexto passa a
  carregar mais da separação.
- **H3 · JPEG.** Confirmada nos geradores conhecidos: a queda de C é monotônica e significativa
  (−0,133 em escala nativa e −0,250 com as fotos reduzidas), e em Q70 C deixa de superar A e B. No
  Midjourney não houve queda significativa. A ROC-AUC alta em Q70 e a recuperação com treino em Q85
  indicam que a compressão desloca as margens das sintéticas em direção às fotos mais do que apaga a
  informação: o limiar zero, escolhido na referência, deixa de servir.

### 4.2 O que o classificador pode estar aprendendo

Mesmo um resultado alto pode depender da câmera, do conversor RAW, da resolução original ou da cadeia
de exportação. Neste desenho, as fotos passam por uma cadeia controlada (revelação pelo LibRaw, sem
redução de ruído), têm de 4288 × 2848 a 4928 × 3264 pixels e são recortadas em resolução nativa; o
recorte de 256 × 256 cobre uma fração muito menor da cena do que nas imagens sintéticas. A figura 1
mostra o efeito: o recorte da foto é escuro, quase sem bordas, e seus resíduos são pequenos e
ruidosos; o da imagem sintética mostra a cena inteira, com bordas fortes.

O controle de escala mediu quanto disso pesa. Parte da separação em resolução nativa vinha da escala
ou do ruído de sensor ampliado: C perdeu cerca de 0,13 de acurácia balanceada quando as fotos foram
reduzidas. Mas cerca de 0,82 se manteve, com ROC-AUC de 0,91, e a vantagem do contexto sobre o
histograma aumentou. Há, portanto, um sinal nos resíduos que não se explica só pela escala. Dois
cuidados limitam essa conclusão: a redução com LANCZOS é ela própria um processamento aplicado só às
fotos (suaviza o ruído e muda a distribuição dos resíduos), e o brilho médio das fotos continua bem
menor que o das sintéticas, o que favorece o método A, de pixels, e pode explicar por que ele empata
com C na escala reduzida.

Os erros por fonte não indicam uma câmera problemática (a D7000 domina a amostra, e as outras têm
poucas fotos no teste). Entre os geradores, o DALL·E 2 é o mais sensível ao JPEG. Uma explicação
compatível com as margens é que a quantização do JPEG zera as variações finas e aproxima os resíduos
das sintéticas do padrão "liso com ruído pequeno" das fotos; com as fotos reduzidas, que já têm
resíduos mais parecidos com os das sintéticas, esse deslocamento basta para classificar quase todas
as sintéticas como foto em Q70.

Uma margem de, por exemplo, 0,2 bit/símbolo expressa uma diferença de custo de código; convertê-la em
"certeza de IA" exigiria calibração e validação adicionais.

### 4.3 Limitações

- Amostra de 60 cenas de teste: intervalos de 95% de cerca de ±0,06 na acurácia balanceada. Trocar
  só 3 cenas (ao excluir as duplicatas) moveu a AB de C em Q70 de 0,767 para 0,808, dentro desse
  intervalo. A ampliação para 580 / 190 / 190 está descrita em `docs/plano_melhorias.md`.
- Escopo: fotografias de câmera e imagens integralmente geradas. Montagens e edições parciais exigiriam
  outra definição de origem.
- Pareamento por tema, não por conteúdo: foto e imagem sintética da mesma cena não mostram a mesma
  coisa pixel a pixel.
- Três câmeras Nikon, com predomínio da D7000, e três geradores: as conclusões valem para essas
  fontes. Nenhuma sintética usada tinha JPEG prévio, então o resultado não diz nada sobre
  sintéticas publicadas já comprimidas.
- Um único recorte central por imagem e brilho não normalizado entre as classes.
- O controle de escala usa um único filtro de redução (LANCZOS); outro filtro, ou reduzir também as
  sintéticas, pode mudar os números.
- A seção 5 testa parte dessas limitações com outras bases (celulares, WhatsApp, geradores de 2025 e
  fotos de câmera editadas).

### 4.4 Problemas e dificuldades

- **Reaproveitar o PPM-C.** O compressor anterior era adaptativo, de 8 bits, com rescale e codificador
  aritmético. O classificador precisava de um modelo estático de 511 símbolos e do custo ideal. A
  solução foi uma classe nova no repositório do projeto, mantendo o anterior intacto como submodule.
- **Rajadas no RAISE.** Quase metade das fotos do RAISE-1k pertence a sequências tiradas em poucos
  minutos. Sortear foto a foto colocaria imagens quase idênticas no treino e no teste.
- **Duplicatas no RAISE.** A checagem por SHA-256 da auditoria encontrou 3 pares de IDs com o mesmo
  NEF dentro da amostra; o CSV mostrou 6 pares no conjunto inteiro. O sorteio passou a excluí-los, e a
  amostra foi refeita (317 das 320 cenas se mantiveram).
- **Dados.** O servidor do RAISE é lento (cerca de 9 s por NEF de ~20 MB; os 320 NEF levaram cerca
  de 50 min). O Synthbuster tem 12,4 GB compactado; por falta de disco, só as três pastas usadas
  (6,75 GB) foram extraídas.
- **Reaproveitamento de derivados.** A primeira versão do `derivados` mantinha no CSV os recortes de
  cenas que haviam saído do manifesto, o que contaminaria um experimento refeito após novo sorteio.
  Isso foi corrigido antes da rodada final, e os derivados foram regenerados do zero.

## 5. Extensão: rumo a um classificador geral

O experimento principal mede o método num cenário controlado: fotos RAW de três câmeras Nikon,
reveladas por nós, contra imagens de três geradores de 2023. Para saber se o PPM de resíduos serve
para uma imagem qualquer, como uma foto de celular ou uma imagem recebida pelo WhatsApp, o trabalho
foi estendido com outras bases e outras cadeias de compressão. Nesta seção, todos os resultados são
do método C com K = 2 (a ordem escolhida na validação em todos os treinos), em acurácia balanceada
no teste; as tabelas completas, com A, D, especificidade e sensibilidade, estão nos arquivos citados
no início do relatório.

### 5.1 Dados da extensão

**Fotos de celular.** VISION (Shullani et al., 2017): 1.371 pares de fotos de 35 celulares de 11
marcas, cada foto na versão nativa e na versão que passou de fato pelo WhatsApp. A partição é **por
aparelho** (21 / 7 / 7): o teste tem só celulares nunca vistos (iPhone 4s, dois iPhone 5c, Galaxy
Tab 3, Galaxy Tab A, P9 Lite e Redmi Note 3). O WhatsApp real reduz a foto para lado maior de
1.280 pixels e JPEG Q92; a qualidade nativa dos celulares fica em Q95–96. As classes têm luminância
média igual (cerca de 115), o que elimina a diferença de brilho do RAISE.

**IA de 2023.** Synthbuster com seis geradores conhecidos (Stable Diffusion 1.3, 1.4, 2 e XL,
DALL·E 2 e GLIDE) e três reservados (DALL·E 3, Midjourney v5 e Firefly).

**IA de 2025.** OpenFake (Livernoche et al., 2025): 3.466 imagens de 20 geradores, das quais 13
geradores entram no treino e 7 ficam só no teste (entre eles GPT-Image, Midjourney 7, Nano Banana
Pro, Seedream 5 e Sora 2). O lado maior mediano fica entre 1.024 e 1.536 pixels, com imagens de até
6.144. O OpenFake traz ainda 1.435 imagens de IA e 1.435 fotos postadas em subreddits, usadas como
vieram.

**Fotos de câmera variadas.** Também do OpenFake, sempre em JPEG: 1.943 fotos do Pexels
(profissionais e editadas, lado maior mediano de 5.478 pixels), 1.390 fotos do Reddit só para treino
e validação, as 1.435 fotos do Reddit acima só para teste e 1.179 fotos do DOCCI (Onoe et al., 2024),
de 2.048 pixels, só para teste, como fonte nunca vista.

**Mesma cadeia para as duas classes.** Em cada canal, a IA recebe o mesmo processamento que as
fotos: no canal nativo (`nat`), um JPEG na qualidade sorteada entre as dos celulares; no canal
WhatsApp (`wa`), a mesma redução e o mesmo JPEG medidos no WhatsApp real.

### 5.2 Fotos de celular e WhatsApp

| Modelo | Conhecidos · nat | Conhecidos · WhatsApp | Conhecidos · foto reduzida | Reservados · nat | Reservados · WhatsApp |
| --- | --- | --- | --- | --- | --- |
| Treino nat | **0,769** (0,73–0,81) | 0,586 (0,54–0,63) | 0,654 | 0,744 | 0,604 |
| Treino WhatsApp | 0,727 | **0,764** (0,73–0,80) | 0,711 | 0,656 | 0,740 |
| Treino misto (nat + WhatsApp + reduzida) | 0,751 | 0,663 | 0,692 | 0,709 | 0,637 |
| **Roteado** (detector de canal → especialista) | **0,764** | **0,764** | 0,637 | **0,742** | **0,740** |

Com fotos de celular, o melhor resultado cai de 0,94 para cerca de 0,77. Parte da queda é o domínio
(fotos já em JPEG e processadas pelo aparelho), parte é que o RAISE tinha as pistas de escala e de
brilho. O WhatsApp leva o modelo nativo a 0,586, quase só por falsos positivos: a especificidade cai
de 0,747 para 0,436, porque a redução apaga o ruído de sensor e a foto passa a "parecer IA". Um
modelo único treinado nos três canais fica abaixo de cada especialista no seu canal. Por isso o
classificador usa um **detector de canal** pelo próprio arquivo (qualidade JPEG estimada pela tabela
de quantização ≤ 94 e lado maior ≤ 1.344 pixels → WhatsApp), que acertou as 546 fotos de teste e
1.047 das 1.092 imagens de IA, e um especialista por canal. Com uma resposta **"inconclusivo"**
para os 30% de menor |d| (limiar escolhido na validação), C sobe de 0,769 para 0,867 no canal nativo
e de 0,764 para 0,804 no WhatsApp.

Os erros se concentram em alguns aparelhos (Galaxy Tab A erra 53% das fotos nativas; iPhone 5c,
menos de 10%) e em alguns geradores. O Firefly, que já sai em JPEG e com 2.048 a 2.688 pixels, erra
59%: é o caso em que a IA tem tamanho de foto.

### 5.3 Ampliar a IA ou normalizar a escala

Uma correção natural para a pista de escala seria treinar com imagens de IA ampliadas até o tamanho
das fotos. O teste mostrou que isso cria outro atalho:

| Teste do modelo treinado com IA ampliada (3.264 px) | Conhecidos | Especificidade |
| --- | --- | --- |
| foto nativa × IA ampliada (como no treino) | 0,974 | 0,97 |
| foto reduzida e ampliada de volta × IA ampliada | 0,516 | **0,05** |
| foto nativa × IA no tamanho do gerador | 0,522 | 0,97 |

O modelo aprende "interpolação = IA": 95% das fotos verdadeiras ampliadas viram IA, e a IA não
ampliada passa como foto. A alternativa, reduzir toda imagem a uma escala comum antes de medir,
deixa um modelo único mais uniforme (o pior caso, foto reduzida, vai de 0,637 para 0,707 com lado
maior de 1.024 pixels), mas perde de 0,03 a 0,05 nos canais em que o roteado era bom. Com o lado
menor reduzido a 256 pixels, o recorte cobre a cena inteira, o erro do Firefly cai de 59% para 25% e
os geradores reservados ficam perto dos conhecidos (0,72), ao custo de especificidade de 0,66 a 0,69.
A forma correta de ter "IA no tamanho de foto" é usar imagens que já nascem grandes.

### 5.4 IA recente e grande de origem

| Canal nativo | Synthbuster conhecidos | Synthbuster reservados | OpenFake reservados | OpenFake ≥ 2.000 px | Reddit |
| --- | --- | --- | --- | --- | --- |
| Treino só com Synthbuster | 0,769 | 0,744 | 0,689 | 0,591 | 0,489 |
| **+ OpenFake no treino** | **0,793** | **0,777** | **0,765** | **0,733** | 0,614 |

O modelo treinado só no Synthbuster não reconhece geradores de 2025 com tamanho de foto (0,591):
Seedream 5 erra 82%, Nano Banana Pro 63% e Veo 3 62%. Com o OpenFake no treino, tudo melhora no canal
nativo, até o próprio Synthbuster, e geradores nunca vistos passam de 0,689 para 0,765 (Nano Banana
Pro: de 63% para 5% de erro). O Reddit, porém, mostrou o próximo gargalo: só 27% das fotos postadas
lá foram reconhecidas como foto. Elas são grandes, então o problema não é o tamanho. São fotos de
câmeras dedicadas, editadas (redução de ruído, nitidez, exportação do Lightroom), mais lisas e
compressíveis que as de celular de 2016, e o modelo de "foto" só conhecia o VISION.

### 5.5 Fotos variadas e dois modelos de foto

Foram comparadas três formas de modelar a classe foto, todas com a IA de treino do Synthbuster e do
OpenFake: só celulares (VISION); um modelo único com celulares, Pexels e Reddit; e **dois modelos de
foto**, um de celular (VISION) e outro de câmera (Pexels + Reddit), em que vale o que comprime
melhor:

$$
d(x) = \min\big(h_{\text{celular}}(x),\, h_{\text{câmera}}(x)\big) - h_{\text{IA}}(x) - \tau
$$

O deslocamento τ é escolhido na validação pela maior acurácia balanceada, dando o mesmo peso às fotos
de celular e às de câmera (τ = −0,018 bit/símbolo no canal nativo).

Acurácia balanceada de cada fonte de foto contra toda a IA de teste, canal nativo:

| Modelo de foto | Celulares (aparelhos novos) | Pexels | Reddit | DOCCI (fonte nova) |
| --- | --- | --- | --- | --- |
| Só VISION | **0,817** | 0,613 | 0,569 | 0,550 |
| Modelo único variado | 0,636 | 0,832 | **0,769** | **0,777** |
| **Dois modelos de foto** | 0,763 | **0,838** | 0,761 | 0,751 |
| Dois modelos, com "inconclusivo" (20% da validação) | 0,817 | 0,891 | 0,821 | 0,803 |

Treinar só com celulares faz de 64% a 76% das fotos de câmera virarem IA. Pôr fotos de câmera no
treino resolve isso, inclusive no DOCCI, que o modelo nunca viu (0,55 → 0,78), mas um modelo único
piora o celular (0,82 → 0,64): a mesma tabela de contextos não representa bem o ruído de sensor do
celular e a foto lisa e editada. Os dois modelos de foto ficam entre 0,75 e 0,84 em todas as fontes,
mantendo a detecção de IA (sensibilidade 0,72 nos geradores reservados do OpenFake e 0,79 na IA do
Reddit). Com "inconclusivo" para as margens pequenas, o acerto sobe para 0,80 a 0,89, com 70% a 83%
das fotos recebendo veredito.

**Depois do WhatsApp nenhuma das versões funciona bem.** As fotos de câmera ficam entre 0,55 e 0,64,
e a abstenção quase não ajuda (0,55 a 0,64 também). A recompressão do WhatsApp apaga quase tudo o que
separa uma foto profissional editada de uma imagem de IA; para essas imagens, o resultado só serve
como triagem.

### 5.6 Classificador resultante

O `src/classificar.py --modelo geral` reúne as medidas que funcionaram: detector de canal pelo
arquivo, os dois modelos de foto e o modelo de IA de cada canal, o deslocamento τ e a resposta
"inconclusivo". Os modelos são treinados no primeiro uso (cerca de 1 min por canal), e as margens
reproduzem as do experimento. Quando uma imagem do canal WhatsApp é classificada como IA mas se
parece mais com foto de câmera, o programa avisa que, nesse caso, o acerto no teste foi de cerca de
0,6.

As principais limitações que restam são: o VISION é de 2016–2017, e celulares atuais fazem fusão de
exposições e redução de ruído por rede neural; só um arquivo de cada configuração do OpenFake foi
usado; não há fotos de câmera que passaram pelo WhatsApp no treino; e a margem d ainda não é uma
probabilidade calibrada.

## 6. Conclusão

O PPM de resíduos separou fotografias de imagens geradas por IA melhor que o PPM de pixels e que o
histograma dos mesmos resíduos: 94,2% de acurácia balanceada na referência, tanto nos geradores do
treino quanto num gerador não visto (Midjourney v5). A vantagem sobre o histograma, que vem do
contexto entre resíduos vizinhos, foi o resultado mais robusto do trabalho. A vantagem sobre os
pixels, ao contrário, dependeu da escala das fotos: com as fotos reduzidas ao tamanho das sintéticas,
os dois empataram em cerca de 82%, ainda bem acima do acaso.

O JPEG reduziu a separação nos geradores conhecidos (de 94,2% para 88,3%, 85,8% e 80,8% em Q95, Q85
e Q70), principalmente deslocando as sintéticas para o lado das fotos; a ordenação pelas margens se
manteve (ROC-AUC 0,96 em Q70), e treinar na mesma qualidade recuperou a maior parte da perda. No
gerador reservado, a queda não foi significativa.

Fora do cenário controlado, o método funciona como triagem, não como veredito. Com fotos de celular
nunca vistas, geradores de 2023 a 2025 e fotos de câmera editadas, a melhor versão (detector de
canal, dois modelos de foto, IA recente e grande de origem no treino) acerta de 0,75 a 0,84 em
imagens que não passaram pelo WhatsApp, e de 0,80 a 0,89 quando pode responder "inconclusivo".
As extensões mostraram que o modelo aprende o que separa as classes no treino, seja o sinal de
geração, seja um atalho: a escala, a interpolação de uma imagem ampliada ou o tipo de câmera. Cada
atalho só apareceu ao testar com uma fonte que não o tinha. Depois do WhatsApp, fotos de câmera e
imagens de IA continuam difíceis de separar (cerca de 0,6).

Próximos passos: ampliar a amostra (580 / 190 / 190) para estreitar os intervalos; usar vários
recortes por imagem; acrescentar contexto 2D (pixel de cima) ao PPM; incluir celulares recentes,
fotos de câmera que passaram pelo WhatsApp e o OpenFake inteiro no treino; e calibrar a margem como
probabilidade, para que "inconclusivo" tenha um significado de risco explícito.

## Referências

- BAMMEY, Q. Synthbuster: towards detection of diffusion model generated images. *IEEE Open Journal of Signal Processing*, 2023. Conjunto de dados: [zenodo.org/records/10066460](https://zenodo.org/records/10066460).
- CLEARY, J. G.; WITTEN, I. H. Data compression using adaptive coding and partial string matching. *IEEE Transactions on Communications*, v. 32, n. 4, p. 396–402, 1984.
- CORVI, R. et al. Intriguing properties of synthetic images: from generative adversarial networks to diffusion models. *CVPR Workshops*, 2023.
- DANG-NGUYEN, D.-T. et al. RAISE: a raw images dataset for digital image forensics. *ACM Multimedia Systems Conference*, 2015.
- FRANK, E.; CHUI, C.; WITTEN, I. H. Text categorization using compression models. *Data Compression Conference*, 2000.
- GROMMELT, P. et al. Fake or JPEG? Revealing common biases in generated image detection datasets. *ECCV Workshops*, 2024.
- LIVERNOCHE, V. et al. OpenFake: an open dataset and platform toward real-world deepfake detection. arXiv:2509.09495, 2025. Conjunto de dados: [huggingface.co/datasets/ComplexDataLab/OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) (CC BY-NC 4.0).
- MOFFAT, A. Implementing the PPM data compression scheme. *IEEE Transactions on Communications*, v. 38, n. 11, p. 1917–1921, 1990.
- ONOE, Y. et al. DOCCI: descriptions of connected and contrasting images. *ECCV*, 2024.
- SHULLANI, D. et al. VISION: a video and image dataset for source identification. *EURASIP Journal on Information Security*, 2017. doi:10.1186/s13635-017-0067-2.
- WALLACE, G. K. The JPEG still picture compression standard. *IEEE Transactions on Consumer Electronics*, v. 38, n. 1, 1992.
- Código-fonte do trabalho: [github.com/emmano2997/ppm-image-forensics](https://github.com/emmano2997/ppm-image-forensics).
- Código do trabalho anterior: [github.com/kaiocesarb15/PPM-C](https://github.com/kaiocesarb15/PPM-C).
