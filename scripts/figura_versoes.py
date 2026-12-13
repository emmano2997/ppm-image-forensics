#!/usr/bin/env python3
"""Figuras para comparar as versões do experimento (slides).

    python scripts/figura_versoes.py

Gera, em docs/apresentacao/:
  fig_versoes_acuracia.png  acurácia balanceada do método C (IC 95%) por condição, nas três versões,
                            para cada cenário (colunas) e escala das fotos (linhas);
  fig_versoes_pareado.png   diferença V3 − V2 (pareada por cena, IC 95%) para A, B e C.

Lê V1 de main, V2 de amostra-maior e V3 da pasta de trabalho (branch varios-recortes).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comparar_versoes as cv  # noqa: E402

SAIDA = cv.RAIZ / "docs" / "apresentacao"
CORES = ["#257de0", "#f47230", "#00b894"]          # paleta categorial, ordem fixa
TEXTO, TEXTO2, GRADE = "#191919", "#666666", "#e6e6e6"
VERSOES = {
    "nativa": [("V1 · 180/60/60", "main:resultados/principal"),
               ("V2 · 580/190/190", "amostra-maior:resultados/principal"),
               ("V3 · 580/190/190 + 4 recortes", "resultados/principal_r4")],
    "reduzida": [("V1 · 180/60/60", "main:resultados/principal_reduzida"),
                 ("V2 · 580/190/190", "amostra-maior:resultados/principal_reduzida"),
                 ("V3 · 580/190/190 + 4 recortes", "resultados/principal_reduzida_r4")],
}
ESCALAS = {"nativa": "Fotos em escala nativa", "reduzida": "Fotos reduzidas ao tamanho da IA"}


def estilo(ax):
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(TEXTO2)
    ax.tick_params(colors=TEXTO2, length=0)
    ax.grid(axis="y", color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)


def legenda(fig, axs):
    from matplotlib.lines import Line2D
    _, l = axs[0, 0].get_legend_handles_labels()
    h = [Line2D([], [], marker="o", ls="", ms=8, color=c, mec="white") for c in CORES[:len(l)]]
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, labelcolor=TEXTO, fontsize=11)


def fig_acuracia():
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5), sharey="row")
    conds = list(cv.CONDICOES)
    for li, (esc, versoes) in enumerate(VERSOES.items()):
        dados = [(r, cv.carregar(o)) for r, o in versoes]
        for ci, (cen, nome_cen) in enumerate(cv.CENARIOS.items()):
            ax = axs[li, ci]
            estilo(ax)
            for vi, (rot, v) in enumerate(dados):
                xs, ys, lo, hi = [], [], [], []
                for qi, q in enumerate(conds):
                    r = v["met"].get((cen, q, "C"))
                    if r:
                        xs.append(qi + (vi - 1) * 0.22)
                        y = 100 * float(r["acuracia_balanceada"])
                        ys.append(y)
                        lo.append(y - 100 * float(r["ic95_inf"]))
                        hi.append(100 * float(r["ic95_sup"]) - y)
                ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=7, color=CORES[vi], ecolor=CORES[vi],
                            elinewidth=2, capsize=0, label=rot, mec="white", mew=1.5)
            ax.axhline(50, color=TEXTO2, lw=1, ls=":")
            ax.set_xticks(range(len(conds)), [cv.CONDICOES[q] for q in conds], color=TEXTO)
            if li == 0:
                ax.set_title(nome_cen, color=TEXTO, fontsize=12, loc="left")
            if ci == 0:
                ax.set_ylabel(f"{ESCALAS[esc]}\nacurácia balanceada de C (%)", color=TEXTO)
    axs[0, 0].set_ylim(70, 100)
    axs[1, 0].set_ylim(45, 95)
    axs[1, 0].text(-0.45, 50.8, "acaso (50%)", color=TEXTO2, fontsize=9)
    legenda(fig, axs)
    fig.text(0.01, 0.005, "Pontos: acurácia balanceada; barras: IC 95% (bootstrap por cena, 2.000 réplicas). "
             "V1 testa 60 cenas; V2 e V3 testam as mesmas 190 cenas, diferentes das de V1.",
             color=TEXTO2, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(SAIDA / "fig_versoes_acuracia.png", dpi=150, facecolor="white")
    plt.close(fig)


def fig_pareado():
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey=True)
    conds = list(cv.CONDICOES)
    metodos = ["A", "B", "C"]
    for li, (esc, versoes) in enumerate(VERSOES.items()):
        dados = [(r, cv.carregar(o)) for r, o in versoes[1:]]
        res = cv.diferencas_pareadas(dados)
        for ci, (cen, nome_cen) in enumerate(cv.CENARIOS.items()):
            ax = axs[li, ci]
            estilo(ax)
            ax.axhline(0, color=TEXTO2, lw=1)
            for mi, m in enumerate(metodos):
                xs, ys, lo, hi = [], [], [], []
                for qi, q in enumerate(conds):
                    if (cen, q, m, 1) in res:
                        d, a, b = (100 * x for x in res[(cen, q, m, 1)])
                        xs.append(qi + (mi - 1) * 0.22)
                        ys.append(d)
                        lo.append(d - a)
                        hi.append(b - d)
                ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=7, color=CORES[mi], ecolor=CORES[mi],
                            elinewidth=2, capsize=0, label=f"método {m}", mec="white", mew=1.5)
            ax.set_xticks(range(len(conds)), [cv.CONDICOES[q] for q in conds], color=TEXTO)
            ax.tick_params(labelbottom=True)
            if li == 0:
                ax.set_title(nome_cen, color=TEXTO, fontsize=12, loc="left")
            if ci == 0:
                ax.set_ylabel(f"{ESCALAS[esc]}\nV3 − V2 (p.p.)", color=TEXTO)
    legenda(fig, axs)
    fig.text(0.01, 0.005, "Diferença de acurácia balanceada (4 recortes − 1 recorte) nas mesmas 190 cenas de teste; "
             "barras: IC 95% por bootstrap pareado por cena.\nBarra que não cruza o zero = diferença além do acaso.",
             color=TEXTO2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(SAIDA / "fig_versoes_pareado.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_acuracia()
    fig_pareado()
    print(f"Figuras em {SAIDA}")
