#!/usr/bin/env python3
"""Monta a versão anterior do deck (slides_v2.pdf, 18 slides): slides 1 a 11 do deck original + 12 a 18
de slides_extensao.html. O deck atual (11 slides) sai de gerar_slides.py.

    pip install pymupdf
    python docs/apresentacao/montar_slides.py docs/apresentacao/slides_v1.pdf docs/apresentacao/slides_v2.pdf

O HTML é impresso pelo Microsoft Edge em modo headless (páginas de 1920 × 1080 px, fontes do
Google Fonts, então precisa de internet) e cada página é encaixada no tamanho das páginas do deck
original (960 × 540 pt). Os slides antigos entram sem nenhuma alteração.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf

AQUI = Path(__file__).resolve().parent
MANTER = 11          # slides do deck original que continuam iguais
EDGE = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")]


def imprimir_html(html: Path, pdf: Path) -> None:
    edge = next((e for e in EDGE if e.exists()), None)
    if edge is None:
        sys.exit("Microsoft Edge não encontrado")
    with tempfile.TemporaryDirectory() as perfil:
        subprocess.run([str(edge), "--headless=new", "--disable-gpu", f"--user-data-dir={perfil}",
                        "--no-pdf-header-footer", "--virtual-time-budget=15000",
                        f"--print-to-pdf={pdf}", html.resolve().as_uri()], check=True, timeout=180)


def main():
    antigo, saida = Path(sys.argv[1]), Path(sys.argv[2])
    with tempfile.TemporaryDirectory() as tmp:
        novo_pdf = Path(tmp) / "novos.pdf"
        imprimir_html(AQUI / "slides_extensao.html", novo_pdf)
        velho, novo = pymupdf.open(antigo), pymupdf.open(novo_pdf)
        out = pymupdf.open()
        out.insert_pdf(velho, from_page=0, to_page=MANTER - 1)
        w, h = velho[0].rect.width, velho[0].rect.height
        for i in range(novo.page_count):
            pg = out.new_page(width=w, height=h)
            pg.show_pdf_page(pg.rect, novo, i)
        out.set_metadata({"title": "Fotografia ou imagem de IA? Classificação por compressão PPM"})
        out.save(saida, garbage=3, deflate=True)
        n_out, n_novo = out.page_count, novo.page_count
        for d in (out, velho, novo):
            d.close()
    print(f"{n_out} slides em {saida} ({MANTER} originais + {n_novo} novos)")


if __name__ == "__main__":
    main()
