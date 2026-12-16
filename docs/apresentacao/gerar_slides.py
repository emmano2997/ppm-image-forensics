#!/usr/bin/env python3
"""Gera docs/apresentacao/slides.pdf a partir de slides.html (11 slides, 1920 × 1080).

    python docs/apresentacao/gerar_slides.py

Precisa do Microsoft Edge e de internet (fontes do Google Fonts). As figuras estão em img/.
"""
from pathlib import Path

from montar_slides import imprimir_html

AQUI = Path(__file__).resolve().parent

if __name__ == "__main__":
    imprimir_html(AQUI / "slides.html", AQUI / "slides.pdf")
    print(f"slides em {AQUI / 'slides.pdf'}")
