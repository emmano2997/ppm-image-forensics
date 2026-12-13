# Comparação entre versões do experimento

O que foi mudado depois do experimento original (itens 2 e 4 do [plano de melhorias](../plano_melhorias.md)),
como as versões foram comparadas e quais diferenças apareceram. O documento **não escolhe uma versão
"melhor"**: cada uma responde a uma pergunta diferente. Ele registra o que mudou e o que os números mostram.

Tabelas completas (todas as condições, métodos e cenários): [comparacao_tabelas.md](comparacao_tabelas.md).
Figuras: `fig_versoes_acuracia.png` e `fig_versoes_pareado.png`, nesta pasta.

---

## 1. As três versões

| | V1 (original) | V2 (amostra maior) | V3 (amostra maior + 4 recortes) |
|---|---|---|---|
| Branch | `main` | `amostra-maior` | `varios-recortes` |
| Cenas treino / validação / teste | 180 / 60 / 60 | 580 / 190 / 190 | 580 / 190 / 190 |
| Imagens de teste por cenário | 60 IA + 60 fotos | 190 IA + 190 fotos | 190 IA + 190 fotos |
| Região analisada por imagem | 1 recorte central 256 × 256 | 1 recorte central 256 × 256 | 4 recortes 256 × 256 (região central 512 × 512) |
| Símbolos por imagem | 65.280 | 65.280 | 261.120 |
| O que muda em relação à anterior | — | Só o tamanho da amostra | Só a quantidade de pixels por imagem |

**O que ficou fixo nas três versões:**
- os quatro métodos (A: PPM nos pixels; B: histograma dos resíduos; C: PPM nos resíduos; C0: PPM de ordem 0);
- a regra de decisão (d = h_foto − h_IA; d > 0 → IA);
- a escolha de K na validação (K = 2 para A e C nas três versões);
- as condições JPEG (referência, Q95, Q85, Q70);
- os cenários (geradores conhecidos SDXL e DALL·E 2; Midjourney v5 fora do treino);
- as duas escalas das fotos (nativa e reduzida);
- a métrica: acurácia balanceada com IC 95% por bootstrap por cena, com 2.000 réplicas e semente 42.

**Como o V3 junta os 4 recortes.** A região central de 512 × 512 é cortada em 4 blocos de 256 × 256. As
linhas dos blocos são empilhadas, e o PPM reinicia o contexto a cada linha. Por isso o custo total e o
número de símbolos de uma imagem são exatamente a soma dos 4 recortes, e h é o custo médio por símbolo
da região inteira (há um teste automatizado que confere essa igualdade). O treino também usa os 4 recortes.
A unidade de análise continua sendo a imagem, e o bootstrap continua por cena.

## 2. Como comparar (metodologia)

As duas mudanças são comparadas de formas diferentes, porque o desenho permite coisas diferentes.

**V1 → V2: comparação não pareada.** O sorteio percorre os grupos de cenas numa ordem fixa (semente 42).
Com isso, as 300 cenas da amostra V1 foram todas para o *treino* da V2, e as 190 cenas de teste da V2
são outras. As duas versões não testam as mesmas imagens, então não existe diferença pareada entre elas.
O que se pode comparar:
- **a precisão**: a largura do IC 95%, que depende sobretudo do número de cenas de teste;
- **a sobreposição dos intervalos**: se os ICs se sobrepõem, a mudança de acurácia é compatível com o
  acaso da amostra;
- **as conclusões entre métodos** dentro de cada versão (C − A, C − B), que são pareadas por cena em
  cada uma.

**V2 → V3: comparação pareada.** As duas versões testam as mesmas 190 cenas e as mesmas imagens, e só
muda a quantidade de pixels lida por imagem. Assim, a diferença V3 − V2 é calculada por bootstrap
pareado por cena: em cada réplica, as mesmas cenas são sorteadas para as duas versões. Isso remove a
variação entre cenas e mede apenas o efeito dos recortes. É o mesmo procedimento usado para C − A no
protocolo. O script recusa a comparação pareada se as imagens de teste não forem idênticas.

**Como ler os intervalos.** ✓ = IC 95% sem o zero. Um limite exibido como "+0,0" ou "−0,0" sem ✓ toca o
zero depois do arredondamento. Foram feitas muitas comparações (3 métodos × 4 condições × 2 cenários ×
2 escalas), então alguns ✓ isolados são esperados por acaso. Vale olhar o **padrão**, não um ✓ sozinho.

**Escopo.** Com as mesmas cenas, as mesmas sementes e todos os NEF, V2 e V3 se reproduzem exatamente. As
auditorias dos derivados das três versões terminaram sem problemas.

## 3. O que mudou: V1 → V2 (amostra maior)

**Precisão.** Os intervalos caíram aproximadamente à metade:

| Largura média do IC 95% (p.p.) | V1 | V2 | V3 |
|---|---|---|---|
| Nativa, geradores conhecidos | 12,4 | 6,5 | 6,4 |
| Nativa, Midjourney | 10,1 | 6,4 | 6,6 |
| Reduzida, geradores conhecidos | 13,1 | 7,9 | 7,5 |
| Reduzida, Midjourney | 12,6 | 8,5 | 7,9 |
| Treino em Q85, geradores conhecidos | 11,7 | 6,8 | 6,7 |
| Treino em Q85, Midjourney | 8,1 | 6,3 | 6,1 |

A redução é a esperada: com 190 cenas de teste em vez de 60, a largura cai mais ou menos por
√(190/60) ≈ 1,8.

**Acurácia, escala nativa.** Os valores da V2 ficam dentro dos intervalos da V1. Acurácia balanceada do
método C (IC 95%):

| Condição | Geradores conhecidos V1 | V2 | Midjourney V1 | V2 |
|---|---|---|---|---|
| Referência | 94,2 (90,0–98,3) | 92,9 (90,5–95,3) | 94,2 (90,0–98,3) | 91,8 (88,9–94,5) |
| Q95 | 88,3 (81,7–94,2) | 91,6 (88,7–94,2) | 91,7 (86,7–96,7) | 91,3 (88,7–94,0) |
| Q85 | 85,8 (79,2–91,7) | 85,5 (82,1–88,7) | 91,7 (86,7–96,7) | 91,0 (88,2–93,7) |
| Q70 | 80,8 (74,2–86,7) | 79,0 (75,3–82,4) | 91,7 (86,7–96,7) | 89,5 (86,3–92,4) |

**Acurácia, escala reduzida (controle de escala).** Aqui a mudança é maior que o IC da V1 no Midjourney
com JPEG. Em Q85, C passa de 85,0 (79,2–90,8) para 74,5 (70,5–78,4). Em Q70, passa de 79,2 (73,3–85,0)
para 67,1 (63,4–70,8), e a sensibilidade cai de 60% para 38%. Os intervalos não se sobrepõem. Como as
cenas de teste são outras, o desenho não separa duas explicações: o teste de 60 cenas pode ter sido
favorável nessa condição, ou o modelo treinado com mais cenas pode se comportar de outro jeito. Nos
geradores conhecidos, a queda em Q70 se mantém nas duas versões (C: 56,7 → 54,5, quase o acaso).

**Conclusões entre métodos (pareadas dentro de cada versão).** Na escala nativa, nos geradores
conhecidos:

| | V1 | V2 | V3 |
|---|---|---|---|
| C − B, referência | +10,8 ✓ | +10,8 ✓ | +11,3 ✓ |
| C − B, Q70 | −0,8 | +5,3 ✓ | +5,8 ✓ |
| C − A, referência | +5,8 ✓ | +3,2 ✓ | +2,1 (−0,3 a +4,5) |
| C − A, Q95 | +1,7 | +4,0 ✓ | +2,6 ✓ |
| C − A, Q70 | +0,8 | −1,3 | −0,5 |

- **C − B** é positivo nas três versões. Com mais cenas, o IC deixa de cruzar o zero também em Q95, Q85 e
  Q70.
- **C − A** fica entre +2 e +6 p.p. sem JPEG forte. Se o IC exclui o zero depende da versão e da
  condição. Em Q70, a vantagem de C sobre A não aparece em nenhuma versão.

## 4. O que mudou: V2 → V3 (4 recortes), pareado por cena

Diferença V3 − V2 da acurácia balanceada, em p.p. (IC 95% pareado por cena). Só aparecem as células
com ✓ ou com |Δ| ≥ 2. O restante está em [comparacao_tabelas.md](comparacao_tabelas.md) e na figura
`fig_versoes_pareado.png`.

| Escala | Cenário | Diferenças |
|---|---|---|
| Nativa | Geradores conhecidos | A: ref +2,1 ✓, Q95 +2,1 ✓. C: Q70 +2,1 (−0,5 a +5,0). Todas as 12 diferenças são ≥ 0. |
| Nativa | Midjourney | Nenhuma com ✓. Vão de −2,1 a +1,1; C: Q95 −1,8 (−3,9 a 0,0). |
| Reduzida | Geradores conhecidos | C: Q95 +3,7 ✓, Q85 +3,2 ✓. B: Q85 +3,4 ✓. 11 de 12 diferenças são ≥ 0. |
| Reduzida | Midjourney | A: Q85 −4,2 ✓. B: Q70 −3,9 ✓. C: Q70 −3,2 ✓. 11 de 12 diferenças são ≤ 0. |
| Treino em Q85 | Geradores conhecidos / Midjourney | A: +3,4 ✓ / +2,1 ✓. B e C sem ✓. |

**Padrão.** Ler 4 vezes mais pixels por imagem desloca a acurácia para cima nos geradores conhecidos e
para baixo no Midjourney. Os deslocamentos ficam entre 1 e 4 p.p. e a maior parte dos intervalos cruza
o zero. As diferenças com ✓ estão na escala reduzida e no método A.

**Sensibilidade e especificidade (método C, escala nativa, geradores conhecidos):**

| | V1 | V2 | V3 |
|---|---|---|---|
| Referência: sensibilidade / especificidade | 93,3 / 95,0 | 92,6 / 93,2 | 94,7 / 93,2 |
| Q70: sensibilidade / especificidade | 61,7 / 100 | 58,9 / 98,9 | 64,2 / 97,9 |

Em todas as versões, o JPEG forte faz o detector errar para o lado "foto": a sensibilidade cai e a
especificidade fica perto de 100%. Na escala reduzida, essa queda é extrema: em Q70, C tem sensibilidade
de 15% (V1), 13% (V2) e 11% (V3).

**Custo computacional** (experimento principal, escala nativa, mesma máquina):

| | V1 | V2 | V3 |
|---|---|---|---|
| Contextos do modelo C (K = 2) | 13.211 | 18.058 | 26.734 |
| Treino de C (K = 2) | 3 s | 12 s | 58 s |
| Teste (todas as condições e métodos) | 66 s | 237 s | 1.120 s |
| Pico de memória | 233 MB | 383 MB | 1.004 MB |
| Derivados em disco (por escala) | — | ≈ 0,38 GB | ≈ 1,3 GB |

## 5. Como colocar nos slides

O roteiro principal ([roteiro.md](roteiro.md)) continua com os números da V1, que é o protocolo
original. A sugestão é acrescentar, depois dos resultados e antes das limitações, **2 ou 3 slides** com
o título "O que mudamos depois e o que mudou". Eles não substituem os resultados, só os complementam.

**Slide A — "Duas mudanças, uma de cada vez".** A tabela da seção 1, reduzida a 3 linhas (cenas,
recortes, imagens de teste), mais a frase: "Cada versão muda uma coisa só. O resto (métodos, regra, K,
condições, métrica) ficou igual." Fala: "Queríamos ver se os resultados se sustentavam com mais dados e
com mais pixels por imagem."

**Slide B — "Mais cenas: intervalos pela metade"** (`fig_versoes_acuracia.png`, ou só a linha de cima).
Mostrar que os pontos azuis (V1) têm barras longas e os laranja/verdes, curtas. Números: largura média
do IC de 12,4 → 6,5 p.p. Fala: "Os valores ficaram dentro do que a V1 já indicava. O que mudou foi a
certeza. Com 190 cenas, C > B passa a ter IC sem zero em todas as condições da escala nativa." Mencionar
a exceção honesta: as fotos reduzidas com Midjourney em JPEG caíram mais que o IC da V1 previa (seção 3).

**Slide C — "4 recortes: mesmas imagens, diferença pareada"** (`fig_versoes_pareado.png`). Explicar em
uma frase por que essa comparação é pareada e a anterior não: "mesmas 190 cenas, só muda quanto da
imagem é lido". Fala: "As diferenças ficam entre −4 e +4 p.p. Nos geradores conhecidos tendem a subir; no
Midjourney, a descer. A maior parte dos intervalos cruza o zero. O custo é 4× mais símbolos e cerca de
5× mais tempo de teste."

**Frases que valem para os três slides:**
- Dizer qual comparação é pareada (V2 → V3) e qual não é (V1 → V2), e por quê.
- Sempre mostrar o intervalo junto com o número.
- Não somar efeitos: V1 → V3 mistura as duas mudanças e não é pareado.

## 6. Como reproduzir

Cada branch tem os seus `resultados/` versionados. Para regenerar as tabelas e as figuras a partir da
branch `varios-recortes`:

```
python scripts/comparar_versoes.py "V1 180/60/60=main:resultados/principal" "V2 580/190/190=amostra-maior:resultados/principal" "V3 4 recortes=resultados/principal_r4"
python scripts/comparar_versoes.py --pareado "V2=amostra-maior:resultados/principal" "V3=resultados/principal_r4"
python scripts/figura_versoes.py
```

Para refazer os experimentos da V3 do zero (os NEF das 980 fotos precisam estar presentes):

```
python src/preparar.py derivados --recortes 4            # e de novo com --escala-fotos reduzida
python src/preparar.py auditar   --recortes 4            # idem
python src/experimento.py --recortes 4                   # -> resultados/principal_r4
python src/experimento.py --recortes 4 --escala-fotos reduzida   # -> resultados/principal_reduzida_r4
python src/experimento.py --recortes 4 --treino q85      # -> resultados/treino_q85_r4
python src/avaliar.py resultados/principal_r4            # idem para as outras pastas
```
