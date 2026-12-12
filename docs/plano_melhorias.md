# Plano de melhorias do protocolo

Revisão do protocolo em [`Projeto_PPM_Imagens_e_JPEG.pdf`](Projeto_PPM_Imagens_e_JPEG.pdf) feita
depois de o código ficar pronto e antes de rodar o experimento com os dados reais. Os itens abaixo
**não estão implementados** (exceto onde indicado). Os itens 1 e 2 mudam o protocolo e devem ser
combinados com o professor antes de entrar no relatório.

Situação: ⬜ pendente · ✅ feito

| # | Melhoria | Muda o protocolo? | Custo | Situação |
|---|---|---|---|---|
| 1 | Controle de escala (e de brilho) das fotos | Acrescenta uma condição | Baixo | ⬜ |
| 2 | Aumentar a amostra de cenas | Muda os tamanhos das partições | Download | ⬜ |
| 3 | Declarar JPEG prévio das imagens sintéticas | Não | Já feito na auditoria | ✅ auditoria · ⬜ relatório |
| 4 | Vários recortes por imagem | Muda a medida por imagem | Baixo | ⬜ |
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

**Como implementar.**
- `src/config.py`: `ESCALA_FOTOS = "nativa"` (ou `"reduzida"`).
- `src/preparar.py`, função `processar`: após `revelar_raw`, reduzir quando pedido; gravar o fator
  em `derivados.csv` (nova coluna `fator_escala`) e salvar em `data/derivados_reduzida/`.
- `src/preparar.py auditar`: luminância média por classe e por partição.
- `src/experimento.py`: opção `--derivados data/derivados_reduzida.csv`.

---

## 2. Aumentar a amostra de cenas

**Problema.** Com 60 cenas de teste (120 imagens por cenário), o intervalo de 95% da acurácia
balanceada fica em torno de ±0,08. Diferenças reais entre C e A podem cruzar zero só por falta de
amostra.

**Proposta.** Usar todas as cenas elegíveis do RAISE-1k (até cerca de 1.000), por exemplo
600 / 200 / 200, mantendo as proporções 60 / 20 / 20 do protocolo. O custo computacional é pequeno
(o experimento completo leva minutos); o custo real é baixar cerca de 15–20 GB de NEF e revelá-los.

**Como implementar.** Só `src/config.py`: `PARTICOES = {"treino": 600, "validacao": 200, "teste": 200}`
e rodar `python scripts/baixar_raise.py --todos`. O resto do código já se adapta.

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
