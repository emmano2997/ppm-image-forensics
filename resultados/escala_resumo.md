# Testes de escala (VISION) — resumo

Acurácia balanceada no teste (IC 95% por bootstrap de cena); entre parênteses, a especificidade (fotos verdadeiras chamadas de foto). Método C; `—` = condição fora do propósito do treino.

## Geradores conhecidos

| Treino | Celular (nativa) | Foto reduzida a 1024 px | IA ampliada · foto nativa | IA ampliada · foto ampliada | Normalizada 1024 · nat | Normalizada 1024 · WhatsApp | Normalizada 256 · nat | Normalizada 256 · WhatsApp |
|---|---|---|---|---|---|---|---|---|
| nat | 0.769 (0.75) | 0.654 (0.52) | 0.500 (0.75) | 0.542 (0.83) | 0.646 (0.52) | 0.614 (0.51) | 0.610 (0.42) | 0.619 (0.43) |
| amp | 0.522 (0.97) | 0.529 (0.98) | 0.974 (0.97) | 0.516 (0.05) | 0.538 (1.00) | 0.533 (1.00) | 0.538 (1.00) | 0.535 (1.00) |
| n1024 | 0.782 (0.75) | 0.707 (0.60) | 0.758 (0.75) | 0.520 (0.27) | 0.731 (0.69) | 0.713 (0.62) | 0.685 (0.60) | 0.707 (0.63) |
| n256 | 0.683 (0.74) | 0.661 (0.70) | 0.859 (0.74) | 0.502 (0.03) | 0.685 (0.75) | 0.702 (0.73) | 0.703 (0.66) | 0.731 (0.69) |

## Geradores reservados

| Treino | Celular (nativa) | Foto reduzida a 1024 px | IA ampliada · foto nativa | IA ampliada · foto ampliada | Normalizada 1024 · nat | Normalizada 1024 · WhatsApp | Normalizada 256 · nat | Normalizada 256 · WhatsApp |
|---|---|---|---|---|---|---|---|---|
| nat | 0.744 (0.75) | 0.628 (0.52) | 0.430 (0.75) | 0.472 (0.83) | 0.626 (0.52) | 0.626 (0.51) | 0.623 (0.42) | 0.623 (0.43) |
| amp | 0.498 (0.97) | 0.505 (0.98) | 0.789 (0.97) | 0.332 (0.05) | 0.507 (1.00) | 0.507 (1.00) | 0.513 (1.00) | 0.511 (1.00) |
| n1024 | 0.742 (0.75) | 0.667 (0.60) | 0.590 (0.75) | 0.352 (0.27) | 0.652 (0.69) | 0.650 (0.62) | 0.689 (0.60) | 0.696 (0.63) |
| n256 | 0.617 (0.74) | 0.595 (0.70) | 0.767 (0.74) | 0.410 (0.03) | 0.619 (0.75) | 0.646 (0.73) | 0.718 (0.66) | 0.723 (0.69) |

