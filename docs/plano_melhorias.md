# Plano de melhorias do protocolo

Revisão do protocolo em [`Projeto_PPM_Imagens_e_JPEG.pdf`](Projeto_PPM_Imagens_e_JPEG.pdf) feita
depois de o código ficar pronto e antes de rodar o experimento com os dados reais. Os itens abaixo
**não estão implementados** (exceto onde indicado).

Situação: ⬜ pendente · ✅ feito

| # | Melhoria | Muda o protocolo? | Custo | Situação |
|---|---|---|---|---|
| 1 | Controle de escala (e de brilho) das fotos | Acrescenta uma condição | Baixo | ✅ (13/12/2026) |
| 2 | Aumentar a amostra de cenas | Muda os tamanhos das partições | Download | ✅ (13/12/2026, branch `amostra-maior`) |
| 3 | Declarar JPEG prévio das imagens sintéticas | Não | Já feito na auditoria | ✅ auditoria · ⬜ relatório |
| 4 | Vários recortes por imagem | Muda a medida por imagem | Baixo | ✅ (13/12/2026, branch `varios-recortes`) |
| 5 | Contexto 2D no PPM (pixel de cima) | Novo método (extensão) | Médio | ⬜ |
| — | Agrupar fotos em sequência na mesma partição | Não (já pedido na p. 3) | — | ✅ |

---

## 1. Controle de escala (e de brilho) das fotos

**Problema.** As fotos do RAISE têm de 4288 × 2848 a 4928 × 3264 pixels. As imagens sintéticas são
bem menores. O recorte central de 256 × 256 mostra uma fração minúscula da cena na foto (dominada por
ruído de sensor e pela interpolação de cores do LibRaw) e uma fração grande da imagem sintética. O
classificador pode estar aprendendo **a escala e a cadeia de revelação**, e não "câmera vs. IA". O
próprio protocolo (p. 4) pede para discutir esse efeito, mas não o mede.

Há também o brilho: com `no_auto_bright=True`, as fotos reveladas tendem a sair escuras. O método A
(pixels) pode separar as classes só pela luminância média.

**Proposta.** Acrescentar uma variante das fotos em que a imagem revelada é reduzida (filtro de área,
`Image.reduce` ou `resize` com `LANCZOS`) até o lado menor ficar igual ao lado menor típico das
imagens sintéticas da mesma cena, **antes** do recorte central. Rodar o experimento principal com
essa variante como referência das fotos (`--escala-fotos reduzida`).

**Leitura.** Se a acurácia de C cair muito com as fotos reduzidas, a vantagem vinha da escala ou do
ruído de sensor em resolução nativa. Se continuar alta, o resultado fica muito mais forte. Para o
brilho, registrar a luminância média por classe na auditoria e mostrar na discussão.

**Implementado.**
- `src/config.py`: `ESCALAS_FOTOS` e `caminhos_derivados(escala)`.
- `src/preparar.py`: `derivados --escala-fotos reduzida` reduz cada foto revelada (LANCZOS) até o
  lado menor da imagem sintética do gerador conhecido da mesma cena, antes do recorte; grava a
  coluna `fator_escala` e salva em `data/derivados_reduzida/`. A auditoria mostra a luminância média
  por classe e fonte e o fator de redução (`data/auditoria_reduzida.txt`).
- `src/experimento.py --escala-fotos reduzida` grava em `resultados/principal_reduzida/`; o
  `avaliar.py` lê a escala em `execucao.json`.

**Resultado (amostra de 180/60/60).** Fator de redução das fotos de 1,97 a 5,69 (mediana 3,20).
Brilho: as fotos reveladas têm luminância média de ~86, contra ~124 das sintéticas.

| Acurácia balanceada | C nativa | C reduzida | A nativa | A reduzida |
|---|---|---|---|---|
| Geradores conhecidos, referência | 0,942 | 0,817 | 0,883 | 0,817 |
| Geradores conhecidos, Q70 | 0,808 | 0,567 | 0,800 | 0,708 |
| Midjourney v5, referência | 0,942 | 0,800 | 0,900 | 0,792 |

Parte da vantagem vinha da escala ou do ruído de sensor em resolução nativa, mas o sinal que sobra é
claramente acima do acaso (ROC-AUC de C ≈ 0,91). Com as fotos reduzidas, C deixa de superar A
(diferença +0,000), mas continua superando B (+0,142, IC sem zero). O JPEG Q70 derruba C para
0,567: quase todas as sintéticas passam a ser classificadas como foto.

---

## 2. Aumentar a amostra de cenas

**Problema.** Com 60 cenas de teste (120 imagens por cenário), o intervalo de 95% da acurácia
balanceada fica em torno de ±0,08. Diferenças reais entre C e A podem cruzar zero só por falta de
amostra.

**Proposta.** Usar quase todas as cenas elegíveis do RAISE-1k, mantendo as proporções
60 / 20 / 20 do protocolo. O custo computacional é pequeno (o experimento completo leva minutos); o
custo real é baixar e revelar os NEF.

**Tamanho.** Depois de excluir as 6 duplicatas, sobram 994 cenas elegíveis; com as 20 do piloto,
**580 / 190 / 190** cabe respeitando os grupos de sequência (testado; 600 / 200 / 200 não cabe).

**Roteiro (máquina com ~35 GB livres).** NEF de 980 fotos ≈ 19 GB; Synthbuster com só as três
pastas usadas ≈ 6,8 GB (o zip tem 12,4 GB e pode ser apagado depois de extraído); derivados das duas
escalas ≈ 0,5 GB.

```bash
# 1. src/config.py:  PARTICOES = {"treino": 580, "validacao": 190, "teste": 190}
unzip synthbuster.zip 'synthbuster/stable-diffusion-xl/*' 'synthbuster/dalle2/*' \
      'synthbuster/midjourney-v5/*' 'synthbuster/prompts.csv' -d data/raw/synthbuster
python src/preparar.py sortear
python scripts/baixar_raise.py                 # ~1 h a 2 h; pode ser repetido se falhar
python src/preparar.py derivados && python src/preparar.py auditar
python src/preparar.py derivados --escala-fotos reduzida && python src/preparar.py auditar --escala-fotos reduzida
python src/experimento.py && python src/avaliar.py
python src/experimento.py --escala-fotos reduzida && python src/avaliar.py resultados/principal_reduzida
python src/experimento.py --treino q85 && python src/avaliar.py resultados/treino_q85
```

O `sortear` muda o manifesto: commite `data/manifesto.csv`, `data/exclusoes.csv`, as auditorias e
`resultados/` juntos, para os números do relatório baterem com o manifesto versionado.

**Feito (branch `amostra-maior`).** 580 / 190 / 190 cenas + 20 de piloto; 980 fotos e 1.190 imagens
sintéticas, 8.680 derivados por escala, auditorias sem problemas. O sorteio percorre os grupos de
sequência numa ordem fixa (semente 42), então as 300 cenas da amostra anterior (treino, validação e
teste) foram todas para o novo treino, e o novo teste tem 190 cenas que não estavam no teste anterior.
A comparação entre as duas amostras não é pareada por cena.

| Método C, geradores conhecidos | 180/60/60 | 580/190/190 |
|---|---|---|
| Referência | 94,2 (90,0–98,3) | 92,9 (90,5–95,3) |
| Q70 | 80,8 (74,2–86,7) | 79,0 (75,3–82,4) |
| Midjourney v5, referência | 94,2 (90,0–98,3) | 91,8 (88,9–94,5) |
| Largura média do IC 95% | 12,4 p.p. | 6,5 p.p. |

A acurácia fica dentro dos intervalos anteriores; os intervalos caem à metade. Com isso, C > A passa
a ter IC sem zero também em Q95 e no Midjourney (referência, Q95 e Q85).

---

## 3. Declarar JPEG prévio das imagens sintéticas

**Problema.** Grommelt et al. (2024), referência [7] do protocolo, mostram que diferenças de
compressão entre as classes enganam detectores. Se um gerador entrega JPEG, a condição "referência"
não é livre de JPEG para aquela fonte.

**Feito.** `preparar.py auditar` avisa quando alguma imagem sintética usada está em JPEG na origem.
**Pendente:** citar o resultado da auditoria na seção de dados do relatório e, se houver JPEG, discutir
os erros daquela fonte separadamente (tabela `erros_por_fonte.csv`).

---

## 4. Vários recortes por imagem

**Problema.** Um único recorte de 256 × 256 dá 65.280 símbolos por imagem. A medida h de cada imagem
fica ruidosa, e uma região lisa (céu, parede) pode decidir a imagem inteira.

**Proposta.** Usar 4 recortes não sobrepostos ao redor do centro e tirar a média de h_foto e h_IA. A
unidade de análise continua sendo a imagem, e o bootstrap continua por cena.

**Como implementar.** `preparar.py`: gerar `ref/<id>_k.png` para k = 0..3 (e os JPEGs de cada um);
`experimento.py`: somar custos e símbolos dos recortes de cada imagem antes de dividir. Atenção: as
imagens sintéticas pequenas limitam quantos recortes cabem.

**Feito (branch `varios-recortes`, sobre a amostra 580/190/190).** Em vez de arquivos separados, o
derivado é a região central de 512 × 512 (o JPEG é aplicado à região). Na leitura, os 4 blocos de
256 × 256 têm as linhas empilhadas (`simbolos.empilhar_recortes`). Como o PPM reinicia o contexto a
cada linha, custo e símbolos são exatamente a soma dos 4 recortes (`tests/test_recortes.py` confere).
Todas as imagens sintéticas usadas têm pelo menos 512 × 512. Uso: `--recortes 4` em `preparar.py
derivados|auditar`, `experimento.py` e `classificar.py`; os resultados ficam em `resultados/*_r4`.
Auditorias: 8.680 de 8.680 derivados por escala, sem problemas.

As cenas de teste são as mesmas da amostra de 1 recorte, então a comparação é pareada por cena
(`scripts/comparar_versoes.py --pareado`). Diferença 4 recortes − 1 recorte, método C, escala nativa:

| | Geradores conhecidos | Midjourney v5 |
|---|---|---|
| Referência | +1,1 (−0,5 a +2,9) | −0,8 (−2,6 a +1,1) |
| Q70 | +2,1 (−0,5 a +5,0) | −1,8 (−3,9 a +0,3) |

Nos geradores conhecidos as diferenças tendem a ser positivas, e no Midjourney a negativas, quase
sempre dentro do acaso. O custo é cerca de 5× mais tempo de teste e 2,6× mais memória. Comparação
completa e metodologia: [apresentacao/comparacao_melhorias.md](apresentacao/comparacao_melhorias.md).

---

## 5. Contexto 2D no PPM (extensão)

**Ideia.** O contexto atual é só horizontal (os K símbolos à esquerda). Compressores de imagem sem
perda, como JPEG-LS e CALIC, usam também o pixel de cima. Um PPM cujo contexto inclui o resíduo
acima seria uma extensão natural, bem dentro de teoria da informação.

**Como implementar.** `StaticPPM` já aceita chaves de 64 bits; bastaria montar a chave com
(esquerda, acima) em vez de (esquerda, esquerda²), num novo método "D". Melhor como trabalho futuro
no relatório do que dentro do prazo.

---

## Feito durante a revisão

- **Fotos em sequência.** O RAISE-1k tem rajadas: com janela de 2 minutos entre fotos consecutivas da
  mesma câmera, 431 das 1.000 fotos pertencem a 176 grupos (o maior com 8 fotos). O `sortear` agora
  sorteia por grupo, e a auditoria confere que nenhum grupo foi dividido (`JANELA_SEQUENCIA_MIN` em
  `config.py`).
- **Assuntos e câmeras por partição** na auditoria (coluna `Keywords` do CSV).
- **Erros por fonte** (`erros_por_fonte.csv`) e **pico de memória** (`execucao.json`).
