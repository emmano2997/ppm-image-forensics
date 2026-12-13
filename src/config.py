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
N_PILOTO = 20                                   # cenas de desenvolvimento, separadas das 960
PARTICOES = {"treino": 580, "validacao": 190, "teste": 190}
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

# Controle de escala (plano de melhorias, item 1). "nativa": recorte da foto revelada em
# resolução original. "reduzida": antes do recorte, a foto é reduzida (LANCZOS) até o lado
# menor ficar igual ao da imagem sintética da mesma cena (gerador conhecido).
ESCALAS_FOTOS = ["nativa", "reduzida"]


def caminhos_derivados(escala: str = "nativa") -> tuple[Path, Path]:
    """(pasta, csv) dos derivados de cada escala das fotos."""
    if escala == "nativa":
        return DERIVADOS, DERIVADOS_CSV
    return DATA / f"derivados_{escala}", DATA / f"derivados_{escala}.csv"
