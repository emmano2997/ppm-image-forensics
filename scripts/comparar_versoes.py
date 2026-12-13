#!/usr/bin/env python3
"""Compara resultados de versões do experimento lado a lado (tabelas em Markdown).

Cada versão é ROTULO=ORIGEM, em que ORIGEM é uma pasta de resultados ou REF:PASTA para ler
de um commit/branch do git sem trocar de branch:

    python scripts/comparar_versoes.py \\
        "180/60/60=main:resultados/principal" \\
        "580/190/190=resultados/principal" \\
        "580/190/190, 4 recortes=resultados/principal_r4" > comparacao.md

Lê metricas.csv, comparacoes.csv e execucao.json de cada versão. Mostra acurácia balanceada
(IC 95%), ROC-AUC e a largura do IC por método e condição, as comparações pareadas por cena
e a diferença de cada versão para a primeira.

Com --pareado, compara cada versão com a primeira por bootstrap pareado por cena (o mesmo do
avaliar.py: 2.000 réplicas, semente 42). Só vale quando as versões testam exatamente as mesmas
cenas (ex.: 1 recorte × 4 recortes na mesma amostra); o script confere e recusa se não for o caso.
"""
from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

RAIZ = Path.cwd()          # rode a partir da raiz do repositório
CENARIOS = {"principal": "Geradores conhecidos (SDXL, DALL·E 2)", "externo": "Gerador reservado (Midjourney v5)"}
CONDICOES = {"ref": "Referência", "q95": "Q95", "q85": "Q85", "q70": "Q70"}


def ler(origem: str, arquivo: str) -> str | None:
    if ":" in origem and not Path(origem).drive:
        ref, pasta = origem.split(":", 1)
        r = subprocess.run(["git", "show", f"{ref}:{pasta}/{arquivo}"], cwd=RAIZ, capture_output=True)
        return r.stdout.decode("utf-8") if r.returncode == 0 else None
    p = RAIZ / origem / arquivo
    return p.read_text(encoding="utf-8") if p.exists() else None


def carregar(origem: str) -> dict:
    met = ler(origem, "metricas.csv")
    if met is None:
        sys.exit(f"metricas.csv não encontrado em {origem}")
    comp = ler(origem, "comparacoes.csv")
    exe = ler(origem, "execucao.json")
    return dict(
        origem=origem,
        met={(r["cenario"], r["qualidade"], r["metodo"]): r for r in csv.DictReader(io.StringIO(met))},
        comp={(r["cenario"], r["comparacao"]): r for r in csv.DictReader(io.StringIO(comp))} if comp else {},
        exe=json.loads(exe) if exe else {},
    )


def pct(x) -> str:
    return f"{100 * float(x):.1f}".replace(".", ",")


def pp(x) -> str:
    return f"{100 * float(x):+.1f}".replace(".", ",")


def diferencas_pareadas(versoes) -> dict | None:
    """{(cenario, qualidade, metodo, i): (d, inf, sup)} para cada versão i ≥ 1 menos a primeira, por
    bootstrap pareado por cena. None se as versões não testam as mesmas imagens."""
    sys.path.insert(0, str(RAIZ / "src"))
    import avaliar
    esc = []
    for _, v in versoes:
        txt = ler(v["origem"], "escores.csv")
        if txt is None:
            sys.exit(f"escores.csv não encontrado em {v['origem']}")
        esc.append(list(csv.DictReader(io.StringIO(txt))))
    chaves = [{(r["id_imagem"], r["cenario"]) for r in e if r["metodo"] == "C"} for e in esc]
    if any(c != chaves[0] for c in chaves[1:]):
        return None
    res = {}
    for cen in CENARIOS:
        linhas = [{**r, "metodo": f"{i}|{r['metodo']}"} for i, e in enumerate(esc) for r in e
                  if r["cenario"] == cen]
        bs = avaliar.Bootstrap(linhas)
        for q in CONDICOES:
            for m in ("A", "B", "C"):
                db = bs.dist.get((q, f"0|{m}"))
                if db is None:
                    continue
                sub = lambda k: [r for r in linhas if r["qualidade"] == q and r["metodo"] == f"{k}|{m}"]
                for i in range(1, len(versoes)):
                    da = bs.dist.get((q, f"{i}|{m}"))
                    if da is None:
                        continue
                    d = avaliar.bal(**avaliar.contagens(sub(i))) - avaliar.bal(**avaliar.contagens(sub(0)))
                    lo, hi = np.nanpercentile(da - db, [2.5, 97.5])
                    res[(cen, q, m, i)] = (d, lo, hi)
    return res


def pareado(versoes) -> list[str]:
    """Tabela da diferença de acurácia balanceada (versão − primeira), pareada por cena."""
    res = diferencas_pareadas(versoes)
    if res is None:
        return ["## Comparação pareada entre versões\n",
                "Não se aplica: as versões não testam as mesmas imagens (comparar só pelos intervalos).\n"]
    rot = [r for r, _ in versoes]
    out = ["## Comparação pareada entre versões\n",
           f"Diferença de acurácia balanceada em p.p. em relação a **{rot[0]}**, com IC 95% por bootstrap "
           "pareado por cena (mesmas cenas e imagens de teste); ✓ = intervalo sem zero.\n"]
    for cen, nome_cen in CENARIOS.items():
        out.append(f"**{nome_cen}**\n")
        out.append("| Condição | Método | " + " | ".join(rot[1:]) + " |")
        out.append("|---|---|" + "---|" * (len(rot) - 1))
        for q, nome_q in CONDICOES.items():
            for m in ("A", "B", "C"):
                if not any((cen, q, m, i) in res for i in range(1, len(rot))):
                    continue
                cel = []
                for i in range(1, len(rot)):
                    if (cen, q, m, i) not in res:
                        cel.append("—")
                        continue
                    d, lo, hi = res[(cen, q, m, i)]
                    cel.append(f"{pp(d)} ({pp(lo)} a {pp(hi)})" + (" ✓" if lo > 0 or hi < 0 else ""))
                out.append(f"| {nome_q} | {m} | " + " | ".join(cel) + " |")
        out.append("")
    return out


def main(args: list[str]) -> None:
    com_pareado = "--pareado" in args
    args = [a for a in args if a != "--pareado"]
    if not args:
        sys.exit(__doc__)
    versoes = [(a.split("=", 1)[0], carregar(a.split("=", 1)[1])) for a in args]
    rot = [r for r, _ in versoes]
    out = ["# Comparação entre versões\n"]

    out.append("## Configuração\n")
    out.append("| | " + " | ".join(rot) + " |")
    out.append("|---|" + "---|" * len(rot))
    for campo, nome in [("n_treino", "imagens de treino"), ("n_validacao", "imagens de validação"),
                        ("recortes", "recortes por imagem"), ("escala_fotos", "escala das fotos"),
                        ("K_escolhido", "K escolhido (A, C)")]:
        vals = []
        for _, v in versoes:
            x = v["exe"].get(campo, {"recortes": 1, "escala_fotos": "nativa"}.get(campo, "—"))
            if campo == "K_escolhido" and isinstance(x, dict):
                x = f"A={x.get('A')}, C={x.get('C')}"
            vals.append(str(x))
        out.append(f"| {nome} | " + " | ".join(vals) + " |")
    n_teste = []
    for _, v in versoes:
        r = next((v["met"][k] for q in CONDICOES if (k := ("principal", q, "C")) in v["met"]), None)
        n_teste.append(f"{int(r['VP']) + int(r['FN'])} IA + {int(r['VN']) + int(r['FP'])} fotos" if r else "—")
    out.append("| teste por cenário | " + " | ".join(n_teste) + " |\n")

    for cen, nome_cen in CENARIOS.items():
        out.append(f"## {nome_cen}\n")
        out.append("Acurácia balanceada em % (IC 95%) · ROC-AUC. Δ = diferença para a primeira versão, em p.p.\n")
        cab = ["Condição", "Método"]
        for i, r in enumerate(rot):
            cab.append(r)
            if i:
                cab.append("Δ")
        out.append("| " + " | ".join(cab) + " |")
        out.append("|" + "---|" * len(cab))
        for q, nome_q in CONDICOES.items():
            for m in ("A", "B", "C"):
                if not any((cen, q, m) in v["met"] for _, v in versoes):
                    continue
                base = versoes[0][1]["met"].get((cen, q, m))
                cel = [nome_q, m]
                for i, (_, v) in enumerate(versoes):
                    r = v["met"].get((cen, q, m))
                    cel.append(f"{pct(r['acuracia_balanceada'])} ({pct(r['ic95_inf'])}–{pct(r['ic95_sup'])}) · "
                               f"{float(r['roc_auc']):.3f}".replace(".", ",") if r else "—")
                    if i:
                        cel.append(pp(float(r["acuracia_balanceada"]) - float(base["acuracia_balanceada"]))
                                   if r and base else "—")
                out.append("| " + " | ".join(cel) + " |")
        out.append("")

        out.append(f"**Comparações pareadas por cena — {nome_cen}**, diferença de acurácia balanceada "
                   "em p.p. (IC 95%); ✓ = intervalo sem zero.\n")
        nomes = [c for (cc, c) in versoes[0][1]["comp"] if cc == cen and not c.startswith("C-C0")]
        out.append("| Comparação | " + " | ".join(rot) + " |")
        out.append("|---|" + "---|" * len(rot))
        for c in nomes:
            cel = []
            for _, v in versoes:
                r = v["comp"].get((cen, c))
                cel.append(f"{pp(r['diferenca'])} ({pp(r['ic95_inf'])} a {pp(r['ic95_sup'])})"
                           + ("" if r["cruza_zero"] == "1" else " ✓") if r else "—")
            out.append(f"| {c} | " + " | ".join(cel) + " |")
        out.append("")

    out.append("## Largura média do IC 95% (p.p.)\n")
    out.append("| Cenário | " + " | ".join(rot) + " |")
    out.append("|---|" + "---|" * len(rot))
    for cen, nome_cen in CENARIOS.items():
        cel = []
        for _, v in versoes:
            w = [float(r["ic95_sup"]) - float(r["ic95_inf"]) for (c, _, m), r in v["met"].items()
                 if c == cen and m in ("A", "B", "C")]
            cel.append(f"{100 * sum(w) / len(w):.1f}".replace(".", ",") if w else "—")
        out.append(f"| {nome_cen} | " + " | ".join(cel) + " |")
    if com_pareado and len(versoes) > 1:
        out.append("")
        out += pareado(versoes)
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
