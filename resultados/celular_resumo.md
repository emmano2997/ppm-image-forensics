# Experimento com fotos de celular (VISION) — resumo

Aparelhos de teste (nunca vistos no treino): D02_Apple_iPhone4s, D05_Apple_iPhone5c, D08_Samsung_GalaxyTab3, D16_Huawei_P9Lite, D18_Apple_iPhone5c, D24_Xiaomi_RedmiNote3, D35_Samsung_GalaxyTabA.
WhatsApp real medido no VISION: lado maior 1280 px, JPEG Q92.
Controle de escala `red`: foto nativa reduzida a 1024 px e regravada na qualidade do aparelho.

Acurácia balanceada no teste (IC 95% por bootstrap de cena). Conhecidos = stable-diffusion-1-3, stable-diffusion-1-4, stable-diffusion-2, stable-diffusion-xl, dalle2, glide; reservados = dalle3, midjourney-v5, firefly.

| Execução | Método | Geradores · nat | Geradores · wa | Geradores · red | Gerador · nat | Gerador · wa | Gerador · red |
|---|---|---|---|---|---|---|---|
| treino nat | A | 0.713 (0.67–0.75) | 0.595 (0.55–0.64) | 0.626 (0.59–0.67) | 0.689 (0.65–0.73) | 0.570 (0.53–0.61) | 0.603 (0.56–0.64) |
| treino nat | C | 0.769 (0.73–0.81) | 0.586 (0.54–0.63) | 0.654 (0.61–0.69) | 0.744 (0.71–0.78) | 0.604 (0.57–0.64) | 0.628 (0.59–0.67) |
| treino nat | D | 0.740 (0.70–0.78) | 0.593 (0.55–0.63) | 0.650 (0.61–0.69) | 0.731 (0.69–0.77) | 0.606 (0.57–0.65) | 0.641 (0.60–0.68) |
| treino wa | A | 0.725 (0.69–0.76) | 0.687 (0.65–0.73) | 0.676 (0.64–0.72) | 0.672 (0.63–0.71) | 0.626 (0.59–0.67) | 0.623 (0.58–0.67) |
| treino wa | C | 0.727 (0.69–0.76) | 0.764 (0.73–0.80) | 0.711 (0.67–0.75) | 0.656 (0.61–0.70) | 0.740 (0.70–0.78) | 0.639 (0.60–0.68) |
| treino wa | D | 0.722 (0.68–0.76) | 0.753 (0.72–0.79) | 0.718 (0.68–0.75) | 0.645 (0.60–0.69) | 0.714 (0.67–0.75) | 0.641 (0.60–0.68) |
| treino misto | A | 0.723 (0.68–0.76) | 0.626 (0.59–0.67) | 0.656 (0.61–0.70) | 0.674 (0.63–0.71) | 0.586 (0.54–0.63) | 0.606 (0.56–0.65) |
| treino misto | C | 0.751 (0.71–0.79) | 0.663 (0.62–0.70) | 0.692 (0.65–0.73) | 0.709 (0.67–0.75) | 0.637 (0.60–0.68) | 0.650 (0.61–0.69) |
| treino misto | D | 0.736 (0.70–0.77) | 0.689 (0.65–0.73) | 0.705 (0.67–0.74) | 0.687 (0.65–0.73) | 0.645 (0.60–0.69) | 0.656 (0.61–0.70) |
| roteado | A | 0.714 (0.67–0.75) | 0.687 (0.65–0.73) | 0.626 (0.59–0.67) | 0.687 (0.65–0.73) | 0.626 (0.59–0.67) | 0.599 (0.56–0.64) |
| roteado | C | 0.764 (0.73–0.80) | 0.764 (0.73–0.80) | 0.637 (0.60–0.68) | 0.742 (0.70–0.78) | 0.740 (0.70–0.78) | 0.615 (0.57–0.66) |
| roteado | D | 0.738 (0.70–0.77) | 0.753 (0.72–0.79) | 0.637 (0.60–0.68) | 0.727 (0.69–0.76) | 0.714 (0.67–0.75) | 0.626 (0.59–0.67) |


### Abstenção (limiar de |d| escolhido na validação)

| Treino | Método | Cenário | Cobertura alvo | Cobertura no teste | Acurácia bal. coberta |
|---|---|---|---|---|---|
| nat | A | Geradores conhecidos | 100% | 100% | 0.712 |
| nat | A | Gerador reservado | 100% | 100% | 0.689 |
| nat | A | Geradores conhecidos | 90% | 89% | 0.742 |
| nat | A | Gerador reservado | 90% | 88% | 0.709 |
| nat | A | Geradores conhecidos | 80% | 80% | 0.770 |
| nat | A | Gerador reservado | 80% | 81% | 0.721 |
| nat | A | Geradores conhecidos | 70% | 71% | 0.784 |
| nat | A | Gerador reservado | 70% | 71% | 0.731 |
| nat | C | Geradores conhecidos | 100% | 100% | 0.769 |
| nat | C | Gerador reservado | 100% | 100% | 0.744 |
| nat | C | Geradores conhecidos | 90% | 91% | 0.792 |
| nat | C | Gerador reservado | 90% | 91% | 0.772 |
| nat | C | Geradores conhecidos | 80% | 79% | 0.830 |
| nat | C | Gerador reservado | 80% | 78% | 0.819 |
| nat | C | Geradores conhecidos | 70% | 70% | 0.867 |
| nat | C | Gerador reservado | 70% | 70% | 0.847 |
| wa | A | Geradores conhecidos | 100% | 100% | 0.687 |
| wa | A | Gerador reservado | 100% | 100% | 0.626 |
| wa | A | Geradores conhecidos | 90% | 93% | 0.690 |
| wa | A | Gerador reservado | 90% | 90% | 0.636 |
| wa | A | Geradores conhecidos | 80% | 80% | 0.712 |
| wa | A | Gerador reservado | 80% | 77% | 0.671 |
| wa | A | Geradores conhecidos | 70% | 66% | 0.741 |
| wa | A | Gerador reservado | 70% | 62% | 0.678 |
| wa | C | Geradores conhecidos | 100% | 100% | 0.764 |
| wa | C | Gerador reservado | 100% | 100% | 0.740 |
| wa | C | Geradores conhecidos | 90% | 90% | 0.774 |
| wa | C | Gerador reservado | 90% | 85% | 0.762 |
| wa | C | Geradores conhecidos | 80% | 78% | 0.788 |
| wa | C | Gerador reservado | 80% | 74% | 0.783 |
| wa | C | Geradores conhecidos | 70% | 68% | 0.804 |
| wa | C | Gerador reservado | 70% | 62% | 0.795 |


Detalhes por fonte (aparelho / gerador): `erros_por_fonte.csv` e `metricas.md` em cada pasta.

Dados das fotos: VISION (Shullani et al., 2017, EURASIP J. on Information Security, doi:10.1186/s13635-017-0067-2), licença CC BY-SA 4.0.
