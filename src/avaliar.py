#!/usr/bin/env python3
"""Métricas, intervalos por bootstrap de cena e figuras (protocolo, seção 07).

    python src/avaliar.py                          # resultados/principal
    python src/avaliar.py resultados/piloto
    python src/avaliar.py resultados/principal_reduzida   # controle de escala

Classe positiva: IA. Falso positivo = foto classificada como IA.
Saídas na mesma pasta dos escores:
    metricas.csv / metricas.md    matriz de confusão, sensibilidade, especificidade,
                                  acurácia balanceada (IC 95%), ROC-AUC, empates
    comparacoes.csv               C−A, C−B, C−C0 por condição e Q70−ref por método, pareadas por cena
    erros_por_fonte.csv           taxa de erro por câmera e por gerador (onde os erros se concentram)
    fig1_exemplo.png, fig2_robustez.png, fig3_margens_<método>.png
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import config

N_REPLICAS = 2000
CONDICOES = ["ref"] + [f"q{q}" for q in config.QUALIDADES_JPEG]
ROTULO_COND = {"ref": "Referência", "q95": "Q95", "q85": "Q85", "q70": "Q70"}
ROTULO_MET = {"A": "A · PPM de pixels", "B": "B · Histograma de resíduos",
              "C": "C · PPM de resíduos", "C0": "C0 · PPM de resíduos, ordem 0",
              "D": "D · PPM de resíduos 2D (MED)"}
ROTULO_CEN = {"principal": "Geradores conhecidos", "externo": "Gerador reservado"}

# Paleta (slots 1–3 da paleta categórica validada; C0 é uma referência em cinza tracejado).
COR = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "C0": "#8c8c8c", "D": "#9b59b6"}
COR_CLASSE = {"foto": "#257de0", "ia": "#f47230"}
TEXTO, TEXTO2, GRADE = "#191919", "#666666", "#e6e6e6"


# =============================================================================
# Leitura e contagens
# =============================================================================
def ler(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def contagens(linhas):
    y = np.array([r["classe"] == "ia" for r in linhas])
    p = np.array([r["decisao"] == "ia" for r in linhas])
    return dict(VP=int(np.sum(y & p)), FN=int(np.sum(y & ~p)), VN=int(np.sum(~y & ~p)), FP=int(np.sum(~y & p)))


def bal(VP, FN, VN, FP):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (VP / (VP + FN) + VN / (VN + FP)) / 2


def auc(linhas):
    from sklearn.metrics import roc_auc_score
    y = [r["classe"] == "ia" for r in linhas]
    if len(set(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, [float(r["margem"]) for r in linhas]))


# =============================================================================
# Bootstrap pareado por cena
# =============================================================================
class Bootstrap:
    """Sorteia IDs de cena com reposição; cada réplica preserva todos os métodos,
    imagens e versões das cenas sorteadas. Calcula a acurácia balanceada de cada
    (condição, método) em cada réplica."""

    def __init__(self, linhas, n=N_REPLICAS, semente=config.SEMENTE):
        self.cenas = sorted({r["id_cena"] for r in linhas})
        idx = {c: i for i, c in enumerate(self.cenas)}
        S = len(self.cenas)
        rng = np.random.default_rng(semente)
        amostras = rng.integers(0, S, size=(n, S))
        self.W = np.stack([np.bincount(a, minlength=S) for a in amostras])     # n × S
        por = defaultdict(lambda: np.zeros((4, S)))
        for r in linhas:
            y, p = r["classe"] == "ia", r["decisao"] == "ia"
            k = 0 if (y and p) else 1 if y else 2 if not p else 3              # VP FN VN FP
            por[(r["qualidade"], r["metodo"])][k, idx[r["id_cena"]]] += 1
        self.dist = {key: bal(*(self.W @ m.T).T) for key, m in por.items()}   # n réplicas

    def ic(self, cond, met):
        d = self.dist.get((cond, met))
        return (np.nan, np.nan) if d is None else tuple(np.nanpercentile(d, [2.5, 97.5]))

    def diferenca(self, a, b):
        da, db = self.dist.get(a), self.dist.get(b)
        if da is None or db is None:
            return None
        return tuple(np.nanpercentile(da - db, [2.5, 97.5]))


# =============================================================================
def avaliar(pasta: Path, derivados_csv=None, figuras=True):
    if derivados_csv is None:    # mesmos derivados que o experimento usou (escala das fotos)
        execucao = pasta / "execucao.json"
        escala = json.loads(execucao.read_text(encoding="utf-8")).get("escala_fotos", "nativa") \
            if execucao.exists() else "nativa"
        derivados_csv = config.caminhos_derivados(escala)[1]
    linhas = ler(pasta / "escores.csv")
    metodos = [m for m in ROTULO_MET if any(r["metodo"] == m for r in linhas)]
    cenarios = [c for c in ROTULO_CEN if any(r["cenario"] == c for r in linhas)]
    conds = [c for c in CONDICOES if any(r["qualidade"] == c for r in linhas)]

    met_rows, comp_rows, boots = [], [], {}
    for cen in cenarios:
        sub = [r for r in linhas if r["cenario"] == cen]
        bs = boots[cen] = Bootstrap(sub)
        grupos = defaultdict(list)
        for r in sub:
            grupos[(r["qualidade"], r["metodo"])].append(r)
        for cond in conds:
            for m in metodos:
                g = grupos.get((cond, m), [])
                if not g:
                    continue
                c = contagens(g)
                lo, hi = bs.ic(cond, m)
                met_rows.append(dict(cenario=cen, qualidade=cond, metodo=m, ordem=g[0]["ordem"], n=len(g), **c,
                                     sensibilidade=c["VP"] / max(c["VP"] + c["FN"], 1),
                                     especificidade=c["VN"] / max(c["VN"] + c["FP"], 1),
                                     acuracia_balanceada=bal(**c), ic95_inf=lo, ic95_sup=hi,
                                     roc_auc=auc(g), empates=sum(int(r["empate"]) for r in g)))
        est = {(r["qualidade"], r["metodo"]): r["acuracia_balanceada"] for r in met_rows if r["cenario"] == cen}

        def comparar(nome, a, b):
            if a in est and b in est:
                lo, hi = bs.diferenca(a, b)
                comp_rows.append(dict(cenario=cen, comparacao=nome, diferenca=est[a] - est[b],
                                      ic95_inf=lo, ic95_sup=hi, cruza_zero=int(lo <= 0 <= hi)))
        for cond in conds:
            comparar(f"C-A ({cond})", (cond, "C"), (cond, "A"))
            comparar(f"C-B ({cond})", (cond, "C"), (cond, "B"))
            comparar(f"C-C0 ({cond})", (cond, "C"), (cond, "C0"))
            comparar(f"D-C ({cond})", (cond, "D"), (cond, "C"))
        for m in metodos:
            comparar(f"Q70-ref ({m})", ("q70", m), ("ref", m))

    fonte_rows = erros_por_fonte(linhas)
    _csv(pasta / "metricas.csv", met_rows)
    _csv(pasta / "comparacoes.csv", comp_rows)
    _csv(pasta / "erros_por_fonte.csv", fonte_rows)
    md = _markdown(met_rows, comp_rows) + _markdown_fontes(fonte_rows)
    (pasta / "metricas.md").write_text(md, encoding="utf-8")
    print(md)

    if figuras:
        fig_robustez(pasta, met_rows, cenarios, metodos, conds)
        for m in metodos:
            fig_margens(pasta, linhas, m, conds)
        if derivados_csv.exists():
            fig_exemplo(pasta, linhas, derivados_csv)
    return met_rows, comp_rows


def erros_por_fonte(linhas):
    """Taxa de erro por fonte (câmera ou gerador). Fotos reutilizadas no
    cenário externo não são contadas duas vezes."""
    g = defaultdict(lambda: [0, 0])
    for r in linhas:
        if r["classe"] == "foto" and r["cenario"] == "externo":
            continue
        k = (r["qualidade"], r["metodo"], r["classe"], r["fonte"])
        g[k][0] += 1
        g[k][1] += r["decisao"] != r["classe"]
    return [dict(qualidade=q, metodo=m, classe=c, fonte=f, n=n, erros=e, taxa_erro=e / n)
            for (q, m, c, f), (n, e) in sorted(g.items(), key=lambda kv: (CONDICOES.index(kv[0][0])
                                                                          if kv[0][0] in CONDICOES else 9, kv[0][1:]))]


def _markdown_fontes(rows, metodo="C"):
    rows = [r for r in rows if r["metodo"] == metodo]
    if not rows:
        return ""
    fontes = list(dict.fromkeys((r["classe"], r["fonte"]) for r in rows))
    conds = list(dict.fromkeys(r["qualidade"] for r in rows))
    idx = {(r["qualidade"], r["classe"], r["fonte"]): r for r in rows}
    out = [f"\n### Erros por fonte — método {metodo}\n",
           "| Fonte | Classe | " + " | ".join(ROTULO_COND.get(c, c) for c in conds) + " |",
           "|---|---|" + "---|" * len(conds)]
    for c, f in fontes:
        cel = []
        for q in conds:
            r = idx.get((q, c, f))
            cel.append(f"{r['erros']}/{r['n']}" if r else "—")
        out.append(f"| {f} | {c} | " + " | ".join(cel) + " |")
    return "\n".join(out) + "\n"


def _csv(p, rows):
    if not rows:
        return
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def _markdown(met, comp):
    out = []
    for cen in dict.fromkeys(r["cenario"] for r in met):
        out += [f"\n### {ROTULO_CEN[cen]}\n",
                "| Condição | Método | K | Acurácia bal. (IC 95%) | Sens. IA | Espec. foto | ROC-AUC | VP | FN | VN | FP |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in met:
            if r["cenario"] == cen:
                out.append(f"| {ROTULO_COND[r['qualidade']]} | {r['metodo']} | {r['ordem']} | "
                           f"{r['acuracia_balanceada']:.3f} ({r['ic95_inf']:.3f}–{r['ic95_sup']:.3f}) | "
                           f"{r['sensibilidade']:.3f} | {r['especificidade']:.3f} | {r['roc_auc']:.3f} | "
                           f"{r['VP']} | {r['FN']} | {r['VN']} | {r['FP']} |")
        out += ["", "| Comparação | Diferença | IC 95% | Cruza zero? |", "|---|---|---|---|"]
        for r in comp:
            if r["cenario"] == cen:
                out.append(f"| {r['comparacao']} | {r['diferenca']:+.3f} | {r['ic95_inf']:+.3f} a "
                           f"{r['ic95_sup']:+.3f} | {'sim' if r['cruza_zero'] else 'não'} |")
    return "\n".join(out) + "\n"


# =============================================================================
# Figuras
# =============================================================================
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRADE, "axes.labelcolor": TEXTO2,
                         "xtick.color": TEXTO2, "ytick.color": TEXTO2, "text.color": TEXTO,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "figure.dpi": 150})
    return plt


def fig_robustez(pasta, met, cenarios, metodos, conds):
    plt = _plt()
    fig, axs = plt.subplots(1, len(cenarios), figsize=(5.2 * len(cenarios), 4.2), sharey=True, squeeze=False)
    x = np.arange(len(conds))
    for ax, cen in zip(axs[0], cenarios):
        for m in metodos:
            rs = {r["qualidade"]: r for r in met if r["cenario"] == cen and r["metodo"] == m}
            y = np.array([rs[c]["acuracia_balanceada"] if c in rs else np.nan for c in conds])
            lo = np.array([rs[c]["ic95_inf"] if c in rs else np.nan for c in conds])
            hi = np.array([rs[c]["ic95_sup"] if c in rs else np.nan for c in conds])
            ls = "--" if m == "C0" else "-"
            ax.errorbar(x, y, yerr=[y - lo, hi - y], color=COR[m], lw=2, ls=ls, marker="o", ms=6,
                        capsize=3, elinewidth=1, label=ROTULO_MET[m], zorder=3)
        ax.axhline(0.5, color=TEXTO2, lw=1, ls=":", zorder=2)
        ax.text(len(conds) - 1, 0.5, "acaso ", ha="right", va="bottom", color=TEXTO2, fontsize=8)
        ax.set_xticks(x, [ROTULO_COND[c] for c in conds])
        ax.set_title(ROTULO_CEN[cen], loc="left", fontsize=11)
        ax.set_xlabel("Condição de teste")
        ax.grid(axis="x", visible=False)
    axs[0][0].set_ylabel("Acurácia balanceada")
    lo_y = min(0.4, np.nanmin([r["ic95_inf"] for r in met]) - 0.05)
    axs[0][0].set_ylim(lo_y, 1.02)
    fig.legend(*axs[0][0].get_legend_handles_labels(), loc="lower center", ncol=len(metodos),
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Robustez ao JPEG (barras: IC 95% por bootstrap de cena)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(pasta / "fig2_robustez.png", bbox_inches="tight")
    plt.close(fig)


def fig_margens(pasta, linhas, metodo, conds):
    plt = _plt()
    sub = [r for r in linhas if r["metodo"] == metodo and not (r["classe"] == "foto" and r["cenario"] == "externo")]
    if not sub:
        return
    grupos = ["foto"] + sorted({r["fonte"] for r in sub if r["classe"] == "ia"})
    rotulo = {"foto": "Fotografias"} | {g: g for g in grupos[1:]}
    fig, axs = plt.subplots(1, len(conds), figsize=(3.2 * len(conds), 3.8), sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, cond in zip(axs[0], conds):
        for i, g in enumerate(grupos):
            v = np.array([float(r["margem"]) for r in sub if r["qualidade"] == cond
                          and (r["classe"] == "foto" if g == "foto" else r["fonte"] == g and r["classe"] == "ia")])
            if not v.size:
                continue
            cor = COR_CLASSE["foto" if g == "foto" else "ia"]
            ax.scatter(i + rng.uniform(-0.18, 0.18, v.size), v, s=14, color=cor, alpha=0.75,
                       edgecolors="white", linewidths=0.5, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=TEXTO, lw=2, zorder=4)
        ax.axhline(0, color=TEXTO2, lw=1, zorder=2)
        ax.set_xticks(range(len(grupos)), [rotulo[g] for g in grupos], rotation=30, ha="right")
        ax.set_title(ROTULO_COND[cond], loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
    axs[0][0].set_ylabel("Margem d = h_foto − h_IA (bits/símbolo)")
    axs[0][0].text(-0.5, 0, " limiar", va="bottom", color=TEXTO2, fontsize=8)
    fig.suptitle(f"Distribuição das margens — {ROTULO_MET[metodo]}  (d > 0 → IA; traço = mediana)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(pasta / f"fig3_margens_{metodo}.png", bbox_inches="tight")
    plt.close(fig)


def fig_exemplo(pasta, linhas, derivados_csv, limite=24):
    """Uma cena de cada classe: recortes e resíduos na referência e em Q70,
    com a mesma escala de exibição dos resíduos (±limite) em todos os painéis."""
    from PIL import Image
    import simbolos
    plt = _plt()
    der = ler(derivados_csv)
    testadas = {r["id_imagem"] for r in linhas}
    caminho = {(r["id_imagem"], r["condicao"]): r["caminho"] for r in der}
    foto = next((r for r in der if r["classe"] == "foto" and r["id_imagem"] in testadas), None)
    ia = next((r for r in der if r["classe"] == "ia" and r["cenario"] == "principal" and r["id_imagem"] in testadas
               and foto and r["id_cena"] == foto["id_cena"]), None) or \
        next((r for r in der if r["classe"] == "ia" and r["cenario"] == "principal"
              and r["id_imagem"] in testadas), None)
    if not foto or not ia:
        return
    fig, axs = plt.subplots(2, 4, figsize=(11, 6))
    for lin, (r, nome) in enumerate([(foto, "Fotografia"), (ia, f"IA ({ia['fonte']})")]):
        for j, cond in enumerate(["ref", "q70"]):
            p = caminho.get((r["id_imagem"], cond))
            if not p:
                continue
            with Image.open(config.RAIZ / p) as im:
                rgb = im.convert("RGB")
            Y = simbolos.luminancia(rgb)
            res = simbolos.residuos(Y).astype(int) - 255
            axs[lin, 2 * j].imshow(rgb)
            axs[lin, 2 * j].set_title(f"{nome} · {ROTULO_COND[cond]}", loc="left", fontsize=9)
            imr = axs[lin, 2 * j + 1].imshow(res, cmap="gray", vmin=-limite, vmax=limite)
            axs[lin, 2 * j + 1].set_title(f"Resíduo · {ROTULO_COND[cond]}", loc="left", fontsize=9)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(imr, ax=axs, shrink=0.6, label=f"Resíduo horizontal (escala fixa ±{limite})")
    titulo = (f"Exemplo: cena {foto['id_cena']} (foto e versão sintética)" if foto["id_cena"] == ia["id_cena"]
              else f"Exemplo: cenas {foto['id_cena']} e {ia['id_cena']}")
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=12)
    fig.savefig(pasta / "fig1_exemplo.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pasta", nargs="?", type=Path, default=config.RAIZ / "resultados" / "principal")
    ap.add_argument("--sem-figuras", action="store_true")
    a = ap.parse_args()
    avaliar(a.pasta, figuras=not a.sem_figuras)


if __name__ == "__main__":
    main()
