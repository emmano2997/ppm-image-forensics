# Fotos verdadeiras mais variadas no treino — resumo

Método C, teste. `vision` = fotos de treino só dos celulares do VISION; `variadas` = VISION + Pexels + Reddit (arquivo 1). IA de treino: Synthbuster + 13 geradores do OpenFake.

## Fotos verdadeiras reconhecidas como foto (especificidade)

| Treino | Celulares VISION (aparelhos novos) | Pexels (imagens novas) | Reddit (imagens novas) | DOCCI (fonte nunca vista) |
|---|---|---|---|---|
| nat · vision | 0.77 (n=273) | 0.36 (n=464) | 0.27 (n=1435) | 0.24 (n=1179) |
| nat · variadas | 0.53 (n=273) | 0.92 (n=464) | 0.79 (n=1435) | 0.81 (n=1179) |
| nat · mistura | 0.74 (n=273) | 0.89 (n=464) | 0.73 (n=1435) | 0.71 (n=1179) |
| wa · vision | 0.67 (n=273) | 0.22 (n=464) | 0.22 (n=1435) | 0.21 (n=1179) |
| wa · variadas | 0.90 (n=273) | 0.61 (n=464) | 0.66 (n=1435) | 0.72 (n=1179) |
| wa · mistura | 0.70 (n=273) | 0.37 (n=464) | 0.47 (n=1435) | 0.50 (n=1179) |

## IA reconhecida como IA (sensibilidade)

| Treino | Synthbuster conhecidos | Synthbuster reservados | OpenFake (geradores do treino) | OpenFake reservados | IA do Reddit |
|---|---|---|---|---|---|
| nat · vision | 0.82 | 0.78 | 0.86 | 0.76 | 0.95 |
| nat · variadas | 0.90 | 0.95 | 0.81 | 0.73 | 0.66 |
| nat · mistura | 0.80 | 0.82 | 0.85 | 0.72 | 0.79 |
| wa · vision | 0.74 | 0.78 | 0.87 | 0.82 | 0.98 |
| wa · variadas | 0.33 | 0.27 | 0.59 | 0.31 | 0.79 |
| wa · mistura | 0.67 | 0.60 | 0.80 | 0.59 | 0.80 |

## Acurácia balanceada por fonte de foto (contra toda a IA de teste) [IC 95%]

| Treino | Celulares VISION (aparelhos novos) | Pexels (imagens novas) | Reddit (imagens novas) | DOCCI (fonte nunca vista) |
|---|---|---|---|---|
| nat · vision | 0.817 [0.79–0.84] | 0.613 [0.59–0.64] | 0.569 [0.56–0.58] | 0.550 [0.54–0.56] |
| nat · variadas | 0.636 [0.61–0.67] | 0.832 [0.82–0.85] | 0.769 [0.76–0.78] | 0.777 [0.76–0.79] |
| nat · mistura | 0.763 [0.74–0.79] | 0.838 [0.82–0.85] | 0.761 [0.75–0.77] | 0.751 [0.74–0.77] |
| wa · vision | 0.777 [0.75–0.81] | 0.550 [0.53–0.57] | 0.553 [0.54–0.57] | 0.545 [0.53–0.56] |
| wa · variadas | 0.730 [0.71–0.75] | 0.586 [0.56–0.61] | 0.612 [0.60–0.62] | 0.637 [0.62–0.65] |
| wa · mistura | 0.712 [0.68–0.74] | 0.546 [0.52–0.57] | 0.596 [0.58–0.61] | 0.613 [0.60–0.63] |

Dados: VISION (CC BY-SA 4.0); OpenFake (CC BY-NC 4.0), incluindo as fotos Pexels, Reddit e DOCCI que ele distribui; Synthbuster.
