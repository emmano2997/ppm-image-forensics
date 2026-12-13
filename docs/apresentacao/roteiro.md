# Roteiro da apresentação (10 min)

Proposta de 11 slides com o tempo de cada um, as figuras que já existem em `resultados/` e a
demonstração ao vivo no fim. Os números são da amostra 180 / 60 / 60, conferidos contra
`resultados/*/metricas.md` (versão commitada, gerada com os 320 NEF completos). Todos os
intervalos são IC 95% por bootstrap pareado por cena.

> **Não rode `experimento.py` / `avaliar.py` de novo antes da apresentação** se a máquina não
> tiver todos os NEF do manifesto: os arquivos em `resultados/` seriam sobrescritos por números
> de um treino com menos fotos. Para conferir: o teste precisa ter 60 fotos (VN + FP = 60 em
> `metricas.md`).

| # | Slide | Tempo | Conteúdo | Figura / material |
|---|---|---|---|---|
| 1 | Título | 0:20 | "Fotografia ou imagem de IA? Classificação por compressão PPM", nomes, disciplina | — |
| 2 | A pergunta | 0:40 | Dá para separar foto de IA só medindo quantos bits cada imagem custaria? Por que compressão: modelo pequeno e interpretável (Frank, Chui e Witten, 2000) | — |
| 3 | A ideia | 1:00 | Dois PPM, um treinado com fotos e outro com IA. d = h_foto − h_IA; d > 0 → IA. Entropia cruzada em bits/símbolo | diagrama simples: imagem → símbolos → dois modelos → d |
| 4 | Dados | 0:50 | RAISE-1k (RAW Nikon, revelado por nós) × Synthbuster (mesmas cenas, por descrição). SDXL e DALL·E 2 no treino; Midjourney v5 só no teste. Partição por cena, rajadas juntas, duplicatas excluídas | `docs/apresentacao/amostra_pareamento.png` (2 ou 3 linhas) |
| 5 | Representações e métodos | 1:00 | Recorte 256 × 256 → luminância → pixels (A) ou resíduos Y_j − Y_{j−1} (B, C). A = PPM de pixels, B = histograma de resíduos, C = PPM de resíduos. JPEG Q95/Q85/Q70 no teste | `resultados/principal/fig1_exemplo.png` |
| 6 | Resultado principal | 1:00 | C: 94,2% de acurácia balanceada (IC 95%: 90,0–98,3%). C > A (+5,8 p.p.) e C > B (+10,8 p.p.), intervalos sem zero. No Midjourney (gerador não visto no treino) C mantém 94,2%, mas ali as diferenças para A e B cruzam zero: não dizer que C supera os outros nesse cenário | tabela curta: A 88,3 · B 83,3 · C 94,2 |
| 7 | JPEG | 1:00 | Queda monotônica de C: 94,2 → 88,3 (Q95) → 85,8 (Q85) → 80,8% (Q70). Os erros são IA → foto (em Q70 nenhuma foto errada, FP = 0). Em Q70 a vantagem de C some (A 80,0 · B 81,7 · C 80,8, diferenças cruzam zero). Mas a AUC de C continua 0,96 e treinar em Q85 recupera (85,8 → 91,7%): o limiar se desloca, o sinal não some | `resultados/principal/fig2_robustez.png`, `fig3_margens_C.png` |
| 8 | Mas... o que ele aprende? | 1:10 | Foto ~4300–4900 px vs. sintética ~1024 px: o recorte da foto é um "zoom" escuro e ruidoso. Controle de escala: reduzir as fotos antes do recorte. C cai de 94,2 para 81,7% e empata com A (+0,0 p.p.); C > B fica maior (+14,2 p.p.). A especificidade de C cai de 95 para 78%, e em Q70 C desaba para 56,7% (detecta só 15% das IA). Brilho médio: fotos 85,9 vs. IA 124,3 (0–255), quase igual após a redução | `fig1_exemplo.png` + `resultados/principal_reduzida/fig2_robustez.png` |
| 9 | Conclusões | 0:50 | O contexto entre resíduos ajuda (resultado mais robusto contra B). A vantagem sobre pixels depende da escala. JPEG desloca as margens. Limitações: 60 cenas de teste, 3 câmeras com teste desequilibrado (52 das 60 fotos de teste são da D7000), 3 geradores, brilho não normalizado | — |
| 10 | Demonstração | 1:30 | Ao vivo, ver abaixo | terminal |
| 11 | Próximos passos e perguntas | 0:40 | Amostra maior, normalizar brilho, vários recortes, contexto 2D, calibrar o limiar por qualidade | — |

## Demonstração ao vivo

O `classificar.py` treina os modelos em cerca de 4 a 8 s e mostra h_foto, h_IA e d para cada
imagem. Abra o terminal já na pasta do projeto, com o `.venv` ativado, e rode uma vez antes de
começar (o primeiro carregamento é mais lento).

Exemplos do **teste** (cenas que o modelo nunca viu), conferidos contra `resultados/principal/escores.csv`.
Comandos para o PowerShell, a partir da raiz do projeto:

```powershell
$S = "data/raw/synthbuster"
python src/classificar.py data/raw/raise/nef/r102b4aa4t.NEF "$S/midjourney-v5/r05d35656t.png" "$S/stable-diffusion-xl/r088dcebft.png" data/derivados/q70/r088dcebft_sdxl.jpg --metodos C
```

| Imagem | O que mostra | d (método C) |
|---|---|---|
| `r102b4aa4t.NEF` | foto RAW do teste (Nikon D7000) | −0,382 → fotografia |
| `r05d35656t.png` | Midjourney v5, gerador nunca visto | +1,884 → IA |
| `r088dcebft.png` | SDXL do teste | +0,453 → IA |
| `r088dcebft_sdxl.jpg` | a mesma imagem em JPEG Q70 | −0,023 → fotografia (o JPEG empurra para o lado das fotos) |

Os valores da tabela são os do experimento (`escores.csv`). O `classificar.py` treina os modelos
com as fotos de treino que existem na máquina; se faltar algum NEF, os valores de d mudam um
pouco, mas as decisões são as mesmas. Na máquina com 106 das 180 fotos de treino saiu
−0,375 / +1,899 / +0,483 / −0,009.

Depois, as imagens "quaisquer" (do público ou suas):

```powershell
python src/classificar.py "$HOME\Pictures\minha_foto.jpg" "$HOME\Pictures\gerada_por_ia.png"
```

Avisos para a demonstração:
- Ensaie antes com as imagens que vai usar. Fotos de celular e imagens de outros geradores estão
  fora do domínio do treino (3 câmeras Nikon, SDXL e DALL·E 2), e o resultado pode errar; vale dizer
  isso no slide 9 e tratar um erro ao vivo como ilustração da limitação.
- Imagens menores que 256 × 256 são recusadas. Screenshots e imagens de redes sociais costumam ter
  JPEG forte, que empurra a decisão para "fotografia" (slide 7).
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
