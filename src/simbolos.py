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


def empilhar_recortes(Y: np.ndarray, lado: int = 256) -> np.ndarray:
    """Divide uma região (n·lado × n·lado) em recortes lado × lado e empilha as linhas.

    Como o PPM reinicia o contexto a cada linha e as duas representações são calculadas
    linha a linha, o custo da matriz empilhada é exatamente a soma dos custos dos recortes.
    Uma região de lado 256 volta inalterada.
    """
    h, w = Y.shape
    if h % lado or w % lado:
        raise ValueError(f"região {w}x{h} não é múltipla de {lado}")
    if (h, w) == (lado, lado):
        return Y
    blocos = [Y[i:i + lado, j:j + lado] for i in range(0, h, lado) for j in range(0, w, lado)]
    return np.concatenate(blocos, axis=0)


def pixels(Y: np.ndarray) -> np.ndarray:
    """Tons de cinza sem a primeira coluna (iguala o orçamento ao dos resíduos)."""
    return np.asarray(Y, dtype=np.int16)[:, 1:].astype(np.int32)


def residuos(Y: np.ndarray) -> np.ndarray:
    """Diferença horizontal com sinal, deslocada para 0..510."""
    Y = np.asarray(Y, dtype=np.int16)          # int16 evita 10 - 20 virar 246
    return (Y[:, 1:] - Y[:, :-1] + 255).astype(np.int32)


def extrair(rgb: Image.Image, representacao: str) -> np.ndarray:
    """Símbolos de um recorte 256 × 256 ou de uma região de vários recortes (empilhados)."""
    Y = empilhar_recortes(luminancia(rgb))
    if representacao == "pixels":
        return pixels(Y)
    if representacao == "residuos":
        return residuos(Y)
    raise ValueError(representacao)
