"""Parâmetros fixos do experimento (protocolo, seções 02 e 03).

Mudar qualquer valor aqui muda o experimento: registre a mudança no relatório.
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data"

# --- Dados brutos ---------------------------------------------------------------
RAISE_CSV = DATA / "raw" / "raise" / "RAISE_1k.csv"
RAISE_NEF = DATA / "raw" / "raise" / "nef"
SYNTHBUSTER = DATA / "raw" / "synthbuster"

# --- Saídas do preparar.py ------------------------------------------------------
MANIFESTO = DATA / "manifesto.csv"
EXCLUSOES = DATA / "exclusoes.csv"
DERIVADOS = DATA / "derivados"
DERIVADOS_CSV = DATA / "derivados.csv"
PARAMETROS = DATA / "derivados" / "parametros.json"
AUDITORIA = DATA / "auditoria.txt"

# --- Amostragem -----------------------------------------------------------------
SEMENTE = 42
N_PILOTO = 20                                   # cenas de desenvolvimento, separadas das 300
PARTICOES = {"treino": 180, "validacao": 60, "teste": 60}
LADO_MINIMO = 256
JANELA_SEQUENCIA_MIN = 2        # fotos da mesma câmera a ≤ 2 min uma da outra = mesma sequência

# Geradores (chave interna -> nomes de pasta aceitos, comparados sem
# maiúsculas, espaços, hífens, pontos e sublinhados).
GERADORES_CONHECIDOS = ["sdxl", "dalle2"]
GERADOR_RESERVADO = "midjourney_v5"
NOMES_PASTA = {
    "sdxl": ["stablediffusionxl", "sdxl", "stablediffusionxl10"],
    "dalle2": ["dalle2", "dalle_2", "dalle2"],
    "midjourney_v5": ["midjourneyv5", "midjourney5", "midjourney", "mjv5"],
}

# --- Representação --------------------------------------------------------------
RECORTE = 256
QUALIDADES_JPEG = [95, 85, 70]
SUBAMOSTRAGEM_JPEG = 2          # Pillow: 0=4:4:4, 1=4:2:2, 2=4:2:0

# Revelação RAW (rawpy/LibRaw): balanço da câmera, sem brilho automático, sRGB 8 bits.
RAW_PARAMS = dict(use_camera_wb=True, no_auto_bright=True, output_bps=8)
