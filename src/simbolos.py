"""Imagem decodificada -> matrizes de símbolos (protocolo, p. 4).

Cada linha da matriz é uma linha da imagem, lida da esquerda para a direita;
o PPM reinicia o contexto a cada linha. As duas representações têm 255 colunas,
então ambas dão 256 × 255 = 65.280 símbolos num recorte de 256 × 256.
"""
import numpy as np
from PIL import Image

ALFABETO_PIXELS = 256      # 0..255
ALFABETO_RESIDUOS = 511    # -255..255 deslocado para 0..510


def luminancia(rgb: Image.Image) -> np.ndarray:
    return np.asarray(rgb.convert("L"), dtype=np.int16)


def pixels(Y: np.ndarray) -> np.ndarray:
    """Tons de cinza sem a primeira coluna (iguala o orçamento ao dos resíduos)."""
    return np.asarray(Y, dtype=np.int16)[:, 1:].astype(np.int32)


def residuos(Y: np.ndarray) -> np.ndarray:
    """Diferença horizontal com sinal, deslocada para 0..510."""
    Y = np.asarray(Y, dtype=np.int16)          # int16 evita 10 - 20 virar 246
    return (Y[:, 1:] - Y[:, :-1] + 255).astype(np.int32)


def residuos_med(Y: np.ndarray) -> np.ndarray:
    """Resíduo do preditor MED do LOCO-I / JPEG-LS (contexto 2D: esquerda a, cima b, diagonal c).

    pred = min(a, b) se c >= max(a, b); max(a, b) se c <= min(a, b); a + b - c caso contrário.
    A primeira linha não tem vizinho de cima e usa só a esquerda (igual a residuos()).
    Mesmo orçamento e alfabeto dos resíduos horizontais: 256 × 255 símbolos em 0..510.
    """
    Y = np.asarray(Y, dtype=np.int16)
    x = Y[:, 1:]
    a = Y[:, :-1]
    b = np.vstack([a[:1], Y[:-1, 1:]])        # 1ª linha: b = c = a -> pred = a
    c = np.vstack([a[:1], Y[:-1, :-1]])
    mx, mn = np.maximum(a, b), np.minimum(a, b)
    pred = np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c))
    return (x - pred + 255).astype(np.int32)


def extrair(rgb: Image.Image, representacao: str) -> np.ndarray:
    Y = luminancia(rgb)
    if representacao == "pixels":
        return pixels(Y)
    if representacao == "residuos":
        return residuos(Y)
    if representacao == "residuos_med":
        return residuos_med(Y)
    raise ValueError(representacao)
