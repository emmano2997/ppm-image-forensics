
### Geradores conhecidos

| Condição | Método | K | Acurácia bal. (IC 95%) | Sens. IA | Espec. foto | ROC-AUC | VP | FN | VN | FP |
|---|---|---|---|---|---|---|---|---|---|---|
| WhatsApp | A | 2 | 0.833 (0.775–0.892) | 0.867 | 0.800 | 0.891 | 52 | 8 | 48 | 12 |
| WhatsApp | B | 0 | 0.617 (0.542–0.692) | 0.633 | 0.600 | 0.660 | 38 | 22 | 36 | 24 |
| WhatsApp | C | 2 | 0.725 (0.650–0.800) | 0.600 | 0.850 | 0.796 | 36 | 24 | 51 | 9 |
| WhatsApp | C0 | 0 | 0.617 (0.542–0.692) | 0.633 | 0.600 | 0.660 | 38 | 22 | 36 | 24 |

| Comparação | Diferença | IC 95% | Cruza zero? |
|---|---|---|---|
| C-A (whatsapp) | -0.108 | -0.192 a -0.025 | não |
| C-B (whatsapp) | +0.108 | +0.017 a +0.200 | não |
| C-C0 (whatsapp) | +0.108 | +0.017 a +0.200 | não |

### Gerador reservado

| Condição | Método | K | Acurácia bal. (IC 95%) | Sens. IA | Espec. foto | ROC-AUC | VP | FN | VN | FP |
|---|---|---|---|---|---|---|---|---|---|---|
| WhatsApp | A | 2 | 0.842 (0.783–0.900) | 0.883 | 0.800 | 0.924 | 53 | 7 | 48 | 12 |
| WhatsApp | B | 0 | 0.708 (0.642–0.775) | 0.817 | 0.600 | 0.833 | 49 | 11 | 36 | 24 |
| WhatsApp | C | 2 | 0.867 (0.800–0.925) | 0.883 | 0.850 | 0.935 | 53 | 7 | 51 | 9 |
| WhatsApp | C0 | 0 | 0.708 (0.642–0.775) | 0.817 | 0.600 | 0.833 | 49 | 11 | 36 | 24 |

| Comparação | Diferença | IC 95% | Cruza zero? |
|---|---|---|---|
| C-A (whatsapp) | +0.025 | -0.042 a +0.092 | sim |
| C-B (whatsapp) | +0.158 | +0.083 a +0.233 | não |
| C-C0 (whatsapp) | +0.158 | +0.083 a +0.233 | não |

### Erros por fonte — método C

| Fonte | Classe | WhatsApp |
|---|---|---|
| Nikon D40 | foto | 0/1 |
| Nikon D7000 | foto | 7/52 |
| Nikon D90 | foto | 2/7 |
| dalle2 | ia | 15/30 |
| midjourney_v5 | ia | 7/60 |
| sdxl | ia | 9/30 |
