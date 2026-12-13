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

# Vários recortes por imagem (plano de melhorias, item 4). Com n = 4, os derivados guardam a
# região central de 2 × 2 recortes (512 × 512); o experimento a divide em 4 recortes de
# 256 × 256 não sobrepostos e soma custos e símbolos antes de dividir (h por imagem).
RECORTES_OPCOES = [1, 4]


def lado_regiao(recortes: int = 1) -> int:
    """Lado da região central que contém `recortes` recortes (grade quadrada)."""
    n = round(recortes ** 0.5)
    if n * n != recortes:
        raise ValueError(f"número de recortes deve ser quadrado perfeito: {recortes}")
    return RECORTE * n


def sufixo(escala: str = "nativa", recortes: int = 1) -> str:
    """Sufixo de pastas e arquivos: '' | '_reduzida' | '_r4' | '_reduzida_r4'."""
    return ("" if escala == "nativa" else f"_{escala}") + ("" if recortes == 1 else f"_r{recortes}")


def caminhos_derivados(escala: str = "nativa", recortes: int = 1) -> tuple[Path, Path]:
    """(pasta, csv) dos derivados de cada escala das fotos e número de recortes."""
    s = sufixo(escala, recortes)
    return DATA / f"derivados{s}", DATA / f"derivados{s}.csv"
