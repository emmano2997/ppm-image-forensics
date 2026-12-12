# Relatório — Fotografia ou imagem de IA? Classificação por compressão PPM sob diferentes qualidades JPEG (ITI 2026.2)

**Emmanuel Aprígio Cavalcanti dos Santos** e **Kaio César de Oliveira Barreto** · Introdução à Teoria da Informação — 2026.2

> **Rascunho.** As seções de introdução e de métodos estão escritas. Tudo o que depende da execução
> está marcado com ⟨preencher⟩. Os números vêm de `resultados/principal/metricas.md`,
> `comparacoes.csv`, `erros_por_fonte.csv` e `execucao.json`; os dados, de `data/auditoria.txt`.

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
| `src/preparar.py` | sorteio das cenas e partições, revelação RAW, recortes, JPEG e auditoria |
| `src/simbolos.py` | imagem decodificada → linhas de pixels (0..255) ou de resíduos (0..510) |
| `src/ppm_estatico/StaticPPM.hpp` | PPM estático com escape C e exclusão, alfabeto arbitrário |
| `src/ppm.py` | interface Python do núcleo C++: `treinar(linhas)`, `custo(linhas)` |
| `src/experimento.py` | treino por classe, escolha de K na validação e escores por imagem |
| `src/avaliar.py` | métricas, bootstrap por cena e figuras |
| `scripts/baixar_raise.py` | download dos NEF do RAISE-1k |
| `tests/` | testes da p. 6 do protocolo e ensaio de ponta a ponta com dados falsos |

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
gerador reservado, visto só no teste externo.

**Seleção.** Entram as cenas com imagem legível de pelo menos 256 × 256 nos três geradores. Foram
⟨preencher: N⟩ cenas elegíveis de 1.000; as exclusões e seus motivos estão em `data/exclusoes.csv`.

**Partições.** Com semente 42, foram sorteadas 20 cenas de piloto e 300 cenas para o experimento.

| Partição | Cenas | Fotografias | Imagens sintéticas |
| --- | --- | --- | --- |
| Treino | 180 | 180 | 180 (90 SDXL, 90 DALL·E 2) |
| Validação | 60 | 60 | 60 (30 + 30) |
| Teste principal | 60 | 60 | 60 (30 + 30) |
| Teste externo | as mesmas 60 | as mesmas 60 | 60 Midjourney v5 |

Cada cena entra com uma única imagem sintética conhecida, sorteada de forma balanceada. O RAISE-1k
tem rajadas de fotos quase idênticas: com janela de 2 minutos entre fotos consecutivas da mesma
câmera, 431 das 1.000 fotos formam 176 grupos. O sorteio foi feito **por grupo**, para que fotos da
mesma sequência nunca fiquem em partições diferentes. A auditoria confirmou ⟨preencher: 0⟩ cenas,
sequências ou duplicatas exatas (SHA-256) em mais de uma partição. A distribuição de câmeras e de
assuntos por partição está em `data/auditoria.txt` ⟨preencher: resumo⟩.

⟨preencher: resultado da auditoria sobre JPEG prévio nas imagens sintéticas. Se houver, citar
Grommelt et al. (2024) e discutir na seção 4.⟩

### 2.3 Representações

1. **Referência comum.** Os RAW foram revelados com rawpy ⟨preencher: versão⟩ / LibRaw
   ⟨preencher: versão⟩, com balanço de branco da câmera, brilho automático desligado e saída sRGB de
   8 bits. As imagens sintéticas tiveram a orientação EXIF aplicada e o perfil de cor convertido para
   sRGB. De cada imagem, extraiu-se o **recorte central de 256 × 256 em resolução nativa**, salvo em PNG.
2. **Condições JPEG.** Cada recorte de referência foi comprimido de forma independente em JPEG Q95,
   Q85 e Q70, com o mesmo codificador (Pillow ⟨preencher: versão⟩, libjpeg ⟨preencher⟩) e
   subamostragem 4:2:0 nas duas classes. Cada JPEG foi reaberto antes da extração.
3. **Símbolos.** Da luminância Y, em inteiros com sinal, extraíram-se duas sequências por linha:
   pixels Y[:, 1:] (alfabeto de 256) e resíduos Y[:, 1:] − Y[:, :-1] + 255 (alfabeto de 511). Omitir
   a primeira coluna nos pixels iguala o orçamento: **65.280 símbolos por recorte** nas duas
   representações. O contexto é descartado na troca de linha.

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

1. **Treino.** Todos os modelos foram treinados nas referências do treino.
2. **Escolha de K.** Para A e C, K ∈ {1, 2} foi escolhido separadamente pela maior acurácia
   balanceada na validação de referência, com desempate pela menor ordem. Resultado: K =
   ⟨preencher⟩ para A e K = ⟨preencher⟩ para C.
3. **Teste.** Com K e os modelos congelados, cada imagem de teste foi pontuada na referência, em Q95,
   em Q85 e em Q70, nos dois cenários: geradores conhecidos e gerador reservado. As fotos de teste
   são as mesmas nos dois cenários.
4. **Diagnóstico (extensão).** ⟨preencher, se executado: outro par de modelos treinado, validado e
   testado diretamente em Q85.⟩

Um piloto com 20 cenas de desenvolvimento (10 / 5 / 5) validou a execução antes do teste final.
Os experimentos rodaram em ⟨preencher: máquina, processador, memória, sistema⟩. O treino de cada par
de modelos levou ⟨preencher⟩ s, a pontuação ⟨preencher⟩ imagens/s, e o pico de memória foi
⟨preencher⟩ MB.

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

⟨preencher: um parágrafo de resumo com os números principais, como no relatório anterior.⟩

### 3.1 Piloto e escolha de K

| Método | K | AB na validação |
| --- | --- | --- |
| A | 1 | ⟨preencher⟩ |
| A | 2 | ⟨preencher⟩ |
| C | 1 | ⟨preencher⟩ |
| C | 2 | ⟨preencher⟩ |

⟨preencher: observações do piloto, número de contextos, tempo.⟩

### 3.2 Geradores conhecidos

![Exemplo visual: recortes e resíduos na referência e em Q70](../../resultados/principal/fig1_exemplo.png)

| Condição | A | B | C | C0 |
| --- | --- | --- | --- | --- |
| Referência | ⟨AB (IC)⟩ | ⟨AB (IC)⟩ | ⟨AB (IC)⟩ | ⟨AB (IC)⟩ |
| Q95 | | | | |
| Q85 | | | | |
| Q70 | | | | |

⟨preencher: matriz de confusão em contagens do método C na referência; sensibilidade, especificidade
e ROC-AUC.⟩

### 3.3 Robustez ao JPEG

![Acurácia balanceada por condição, uma curva por método, com IC 95% por cena](../../resultados/principal/fig2_robustez.png)

| Comparação | Diferença | IC 95% |
| --- | --- | --- |
| C − A (referência) | ⟨preencher⟩ | ⟨preencher⟩ |
| C − B (referência) | ⟨preencher⟩ | ⟨preencher⟩ |
| C − C0 (referência) | ⟨preencher⟩ | ⟨preencher⟩ |
| Q70 − referência (C) | ⟨preencher⟩ | ⟨preencher⟩ |

### 3.4 Gerador reservado

⟨preencher: mesma tabela da seção 3.2 para o Midjourney v5 e comparação com os geradores conhecidos.⟩

### 3.5 Distribuição das margens e erros por fonte

![Distribuição das margens por origem e qualidade, método C](../../resultados/principal/fig3_margens_C.png)

⟨preencher: tabela "Erros por fonte — método C" de `metricas.md`. Algum gerador ou câmera concentra
os erros?⟩

## 4. Discussão

### 4.1 Hipóteses

- **H1 · Representação.** ⟨preencher⟩
- **H2 · Ordem local.** ⟨preencher. Se B empatar com C, as frequências marginais explicam boa parte do
  resultado; C − C0 separa o efeito do contexto do efeito da suavização.⟩
- **H3 · JPEG.** ⟨preencher. A queda é monotônica? Em que qualidade o método deixa de separar?⟩

### 4.2 O que o classificador pode estar aprendendo

Mesmo um resultado alto pode depender da câmera, do conversor RAW, da resolução original ou da cadeia
de exportação. Neste desenho, as fotos passam por uma cadeia controlada (revelação pelo LibRaw, sem
redução de ruído), têm de 4288 × 2848 a 4928 × 3264 pixels e são recortadas em resolução nativa; o
recorte de 256 × 256 cobre uma fração muito menor da cena do que nas imagens sintéticas. O brilho
automático desligado também pode deixar as fotos mais escuras. ⟨preencher: o que os erros por fonte e
as margens mostram sobre isso.⟩ Um controle de escala está proposto em `docs/plano_melhorias.md`.

Uma margem de, por exemplo, 0,2 bit/símbolo expressa uma diferença de custo de código; convertê-la em
"certeza de IA" exigiria calibração e validação adicionais.

### 4.3 Limitações

- Amostra de 60 cenas de teste: intervalos de 95% da ordem de ±0,08 na acurácia balanceada.
- Escopo: fotografias de câmera e imagens integralmente geradas. Montagens e edições parciais exigiriam
  outra definição de origem.
- Pareamento por tema, não por conteúdo: foto e imagem sintética da mesma cena não mostram a mesma
  coisa pixel a pixel.
- Três câmeras Nikon e três geradores: as conclusões valem para essas fontes.
- ⟨preencher: JPEG prévio em alguma fonte sintética, se a auditoria apontar.⟩

### 4.4 Problemas e dificuldades

- **Reaproveitar o PPM-C.** O compressor anterior era adaptativo, de 8 bits, com rescale e codificador
  aritmético. O classificador precisava de um modelo estático de 511 símbolos e do custo ideal. A
  solução foi uma classe nova no repositório do projeto, mantendo o anterior intacto como submodule.
- **Rajadas no RAISE.** Quase metade das fotos do RAISE-1k pertence a sequências tiradas em poucos
  minutos. Sortear foto a foto colocaria imagens quase idênticas no treino e no teste.
- ⟨preencher: download do RAISE, tamanho do Synthbuster, tempo de revelação dos RAW, outros.⟩

## 5. Conclusão

⟨preencher: resposta direta à pergunta central — o PPM de resíduos separa melhor que o de pixels? Quanto
da vantagem permanece em Q95, Q85 e Q70? Ela se mantém no gerador reservado? Próximos passos.⟩

## Referências

- BAMMEY, Q. Synthbuster: towards detection of diffusion model generated images. *IEEE Open Journal of Signal Processing*, 2023. Conjunto de dados: [zenodo.org/records/10066460](https://zenodo.org/records/10066460).
- CLEARY, J. G.; WITTEN, I. H. Data compression using adaptive coding and partial string matching. *IEEE Transactions on Communications*, v. 32, n. 4, p. 396–402, 1984.
- CORVI, R. et al. Intriguing properties of synthetic images: from generative adversarial networks to diffusion models. *CVPR Workshops*, 2023.
- DANG-NGUYEN, D.-T. et al. RAISE: a raw images dataset for digital image forensics. *ACM Multimedia Systems Conference*, 2015.
- FRANK, E.; CHUI, C.; WITTEN, I. H. Text categorization using compression models. *Data Compression Conference*, 2000.
- GROMMELT, P. et al. Fake or JPEG? Revealing common biases in generated image detection datasets. *ECCV Workshops*, 2024.
- MOFFAT, A. Implementing the PPM data compression scheme. *IEEE Transactions on Communications*, v. 38, n. 11, p. 1917–1921, 1990.
- WALLACE, G. K. The JPEG still picture compression standard. *IEEE Transactions on Consumer Electronics*, v. 38, n. 1, 1992.
- Código-fonte do trabalho: [github.com/emmano2997/ppm-image-forensics](https://github.com/emmano2997/ppm-image-forensics).
- Código do trabalho anterior: [github.com/kaiocesarb15/PPM-C](https://github.com/kaiocesarb15/PPM-C).
