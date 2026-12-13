#!/usr/bin/env python3
"""Classifica imagens avulsas com os modelos do experimento principal (demonstração).

    python src/classificar.py foto.jpg outra.png
    python src/classificar.py --escala-fotos reduzida foto.jpg     # modelos do controle de escala
    python src/classificar.py --pasta minhas_imagens/
    python src/classificar.py --recortes 4 foto.jpg                 # modelos e medida com 4 recortes
    python src/classificar.py foto.jpg --metodos C                 # --metodos vai depois das imagens

Treina os pares de modelos (foto × IA) nas referências do treino, com o K escolhido no experimento
(resultados/principal*/execucao.json), e aplica a mesma regra do experimento a cada imagem:
recorte central 256 × 256, luminância, d = h_foto − h_IA, d > 0 → IA. Aceita PNG, JPEG, WebP, TIFF
e NEF (revelado como no experimento). O treino leva alguns segundos; nada é gravado em disco.

A margem d é um custo de código em bits/símbolo, não uma probabilidade. Os modelos só viram fotos
de três câmeras Nikon e imagens de SDXL e DALL·E 2: fora dessas fontes, o resultado é uma
demonstração, não um veredito.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import config
import simbolos
from experimento import ALFABETO, METODOS, Histograma, Simbolos, carregar_tabela, treinar_par
from preparar import EXTENSOES, abrir_sintetica, recorte_central, revelar_raw

ROTULO = {"A": "A pixels", "B": "B histograma", "C": "C resíduos"}


def carregar_modelos(escala: str, metodos: list[str], recortes: int = 1) -> tuple[dict, dict]:
    pasta = config.RAIZ / "resultados" / f"principal{config.sufixo(escala, recortes)}"
    execucao = pasta / "execucao.json"
    if not execucao.exists():
        sys.exit(f"Rode antes o experimento: python src/experimento.py --escala-fotos {escala} --recortes {recortes}")
    K = json.loads(execucao.read_text(encoding="utf-8"))["K_escolhido"]
    linhas = carregar_tabela(config.caminhos_derivados(escala, recortes)[1])
    treino = [r for r in linhas if r["particao"] == "treino" and r["condicao"] == "ref"
              and r["cenario"] == "principal"]
    sim = Simbolos()
    return {m: treinar_par(m, K[m], treino, sim) for m in metodos}, K


def abrir(p: Path, recortes: int = 1):
    im = revelar_raw(p) if p.suffix.lower() == ".nef" else abrir_sintetica(p)
    return recorte_central(im, config.lado_regiao(recortes))[0], im.size


def pontuar(par: dict, metodo: str, rec) -> tuple[float, float]:
    x = simbolos.extrair(rec, METODOS[metodo][0])
    return par["foto"].custo(x) / x.size, par["ia"].custo(x) / x.size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("imagens", nargs="*", type=Path)
    ap.add_argument("--pasta", type=Path, help="classifica todas as imagens da pasta")
    ap.add_argument("--escala-fotos", default="nativa", choices=config.ESCALAS_FOTOS)
    ap.add_argument("--recortes", type=int, default=1, choices=config.RECORTES_OPCOES,
                    help="4: região central 512×512 dividida em 4 recortes (modelos de resultados/principal_r4)")
    ap.add_argument("--metodos", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    a = ap.parse_args()

    imagens = list(a.imagens)
    if a.pasta:
        imagens += sorted(p for p in a.pasta.iterdir() if p.suffix.lower() in EXTENSOES | {".nef"})
    if not imagens:
        ap.error("informe ao menos uma imagem ou --pasta")

    t0 = time.perf_counter()
    modelos, K = carregar_modelos(a.escala_fotos, a.metodos, a.recortes)
    print(f"Modelos treinados em {time.perf_counter() - t0:.1f} s (fotos em escala {a.escala_fotos}; "
          + ", ".join(f"{m} K={K[m]}" for m in a.metodos) + ")\n")

    for p in imagens:
        try:
            rec, tamanho = abrir(p, a.recortes)
        except Exception as e:  # noqa: BLE001
            print(f"{p.name}: não foi possível classificar ({e})")
            continue
        lado = config.lado_regiao(a.recortes)
        print(f"{p.name}  ({tamanho[0]} × {tamanho[1]}, região central {lado} × {lado}, {a.recortes} recorte(s))")
        for m in a.metodos:
            hf, hi = pontuar(modelos[m], m, rec)
            d = hf - hi
            print(f"   {ROTULO[m]:<13} h_foto = {hf:.3f}  h_IA = {hi:.3f}  d = {d:+.3f}  ->  "
                  f"{'IA' if d > 0 else 'fotografia'}")
        print()


if __name__ == "__main__":
    main()
