#!/usr/bin/env python3
"""Fotos verdadeiras mais variadas no treino: celulares (VISION) + Pexels + Reddit.

    python scripts/baixar_openfake.py core-treino --shards 0 3 --so-reais --modelos pexels
    python scripts/baixar_openfake.py reddit --shards 1 --so-reais
    python scripts/baixar_openfake.py core --shards 0 --so-reais --modelos docci
    python scripts/experimento_fotos.py preparar
    python scripts/experimento_fotos.py rodar
    python scripts/experimento_fotos.py mistura     # dois modelos de foto (celular, câmera) + limiar

Pré-requisito: experimento_openfake.py preparar (VISION, Synthbuster e OpenFake já recortados).

Por quê: com IA de 2025 no treino, o modelo passou a chamar de IA as fotos do Reddit (câmeras
dedicadas, fotos editadas): o modelo de "foto" só conhecia celulares de 2016 (VISION).

Fotos
    VISION   partição por aparelho, como antes.
    Pexels   banco de imagens (fotos profissionais, editadas): 60/15/25 por imagem.
    Reddit   fotos de subreddits de fotografia: arquivo 1 só em treino/validação (80/20); o
             arquivo 0 (o mesmo do teste anterior) só no teste — imagens nunca vistas.
    DOCCI    fotos de câmera de outra coleção: só teste (fonte nunca vista no treino).
    Todas entram como vieram (canal nat) ou pela simulação do WhatsApp (canal wa).
IA  Synthbuster + OpenFake (13 geradores de treino; 7 reservados e Reddit só no teste), como no
    experimento_openfake (treino `sbof`).
Treinos (método C): canal ∈ {nat, wa} × fotos de treino ∈ {vision, variadas}.
Saídas: resultados/fotos_<canal>_<fotos>/ e resultados/fotos_resumo.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import config  # noqa: E402
import experimento_celular as cel  # noqa: E402
import experimento_openfake as eof  # noqa: E402
import preparar  # noqa: E402

CSV_BASE = config.DATA / "derivados_fotos.csv"
RES = config.RAIZ / "resultados"
CANAIS = ["nat", "wa"]
SEMENTE = config.SEMENTE


def _indice(cfg):
    with open(eof.OF / cfg / "indice.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def preparar_dados():
    rng = random.Random(SEMENTE + 1)
    fotos = []
    for r in _indice("core-treino"):
        u = rng.random()
        fotos.append((r, "pexels", "treino" if u < 0.6 else "validacao" if u < 0.75 else "teste"))
    for r in _indice("reddit"):
        if r["label"] == "real" and r["shard"] == "1":
            fotos.append((r, "reddit_treino", "treino" if rng.random() < 0.8 else "validacao"))
    for r in _indice("core"):
        if r["label"] == "real" and r["model"] == "docci":
            fotos.append((r, "docci", "teste"))
    fotos = [(r, f, p) for r, f, p in fotos if min(int(r["largura"]), int(r["altura"])) >= config.RECORTE]
    print(f"Fotos novas: {Counter((f, p) for _, f, p in fotos)}")
    params = json.loads(cel.PARAMS.read_text(encoding="utf-8"))
    tarefas = [(dict(id=f"of_{r['row_id']}", classe="foto", fonte=f, cenario=f, particao=p,
                     arquivo=str(config.RAIZ / r["arquivo"])), None, params["qualidade_wa"], params["lado_wa"])
               for r, f, p in fotos]
    linhas, erros = [], []
    with ProcessPoolExecutor() as ex:
        for n, (out, e) in enumerate(ex.map(eof.processar, tarefas, chunksize=4), 1):
            linhas += [x for x in out if x["condicao"] in CANAIS]
            erros += [e] if e else []
            if n % 500 == 0 or n == len(tarefas):
                print(f"  {n}/{len(tarefas)} ({len(erros)} erros)", flush=True)
    for e in erros[:20]:
        print("  ERRO", e)
    base = [r for r in preparar.ler_csv(eof.CSV_BASE) if r["condicao"] in CANAIS]
    for r in base:
        if r["fonte"] == "reddit_real":
            r["cenario"] = "reddit_teste"
    preparar.escrever_csv(CSV_BASE, cel.CAMPOS, base + linhas)
    print(f"{len(base) + len(linhas)} recortes em {preparar.rel(CSV_BASE)}; {len(erros)} erros")


def rodar():
    import experimento
    base = preparar.ler_csv(CSV_BASE)
    novas = {"pexels", "reddit_treino"}
    for canal in CANAIS:
        for fotos in ("vision", "variadas"):
            linhas = []
            for r in base:
                if r["condicao"] != canal:
                    continue
                if r["classe"] == "foto":
                    treina = r["cenario"] == "vision" or (fotos == "variadas" and r["cenario"] in novas)
                else:
                    treina = r["cenario"] in ("sb_principal", "of_treino")
                if not treina and r["particao"] != "teste":
                    continue   # fotos novas fora do treino "vision": não entram
                linhas.append({**r, "cenario": "principal" if treina else "fora"})
                if r["particao"] in ("treino", "validacao") and treina:
                    linhas.append({**linhas[-1], "condicao": "ref", "id_imagem": f"{r['id_imagem']}@{canal}"})
            tmp = config.DATA / f"derivados_fotos_{canal}_{fotos}.csv"
            preparar.escrever_csv(tmp, cel.CAMPOS, linhas)
            experimento.CONDICOES = [canal]
            saida = RES / f"fotos_{canal}_{fotos}"
            print(f"\n===== Canal {canal}, fotos de treino {fotos} -> {preparar.rel(saida)}", flush=True)
            experimento.executar(derivados_csv=tmp, saida=saida, cond_treino="ref", metodos=("C",))
    resumo()


def mistura():
    """Dois modelos de foto (celular = VISION; câmera = Pexels + Reddit) e um de IA:
    d = min(h_celular, h_camera) − h_IA − τ; IA se d > 0. τ escolhido na validação maximizando a
    acurácia balanceada ((espec. celular + espec. câmera)/2 + sensibilidade)/2. Ordem K = 2 (a que a
    validação escolheu em todos os treinos acima)."""
    import experimento
    K, rep = 2, experimento.METODOS["C"][0]
    sim = experimento.Simbolos()
    novas = {"pexels", "reddit_treino"}
    todas = preparar.ler_csv(CSV_BASE)
    for canal in CANAIS:
        base = [r for r in todas if r["condicao"] == canal]
        ia_tr = [r for r in base if r["classe"] == "ia" and r["particao"] == "treino"
                 and r["cenario"] in ("sb_principal", "of_treino")]
        cel_tr = [r for r in base if r["classe"] == "foto" and r["particao"] == "treino" and r["cenario"] == "vision"]
        cam_tr = [r for r in base if r["classe"] == "foto" and r["particao"] == "treino" and r["cenario"] in novas]
        print(f"\n===== Mistura, canal {canal}: {len(cel_tr)} fotos de celular, {len(cam_tr)} de câmera, "
              f"{len(ia_tr)} IA", flush=True)
        m_cel = experimento.treinar_par("C", K, cel_tr + ia_tr, sim)
        m_cam = experimento.treinar_par("C", K, cam_tr, sim)
        aval = [r for r in base if r["particao"] in ("validacao", "teste")]
        pont = {}
        for n, r in enumerate(aval, 1):
            x = sim(r["caminho"], rep)
            pont[r["id_imagem"]] = (m_cel["foto"].custo(x) / x.size, m_cam["foto"].custo(x) / x.size,
                                    m_cel["ia"].custo(x) / x.size)
            if n % 2000 == 0:
                print(f"  {n}/{len(aval)}", flush=True)
        val = [r for r in aval if r["particao"] == "validacao"]
        grupos_val = [[r for r in val if r["classe"] == "foto" and r["cenario"] == "vision"],
                      [r for r in val if r["classe"] == "foto" and r["cenario"] in novas],
                      [r for r in val if r["classe"] == "ia"]]

        def margem(r, tau):
            hv, hc, hi = pont[r["id_imagem"]]
            return min(hv, hc) - hi - tau

        def objetivo(tau):   # acurácia balanceada: (média das duas especificidades + sensibilidade) / 2
            ac = [np.mean([(margem(r, tau) > 0) == (r["classe"] == "ia") for r in g]) for g in grupos_val]
            return ((ac[0] + ac[1]) / 2 + ac[2]) / 2

        cands = np.quantile([min(p[0], p[1]) - p[2] for p in pont.values()], np.linspace(0.01, 0.99, 197))
        tau = float(max(np.append(cands, 0.0), key=objetivo))
        print(f"  τ = {tau:+.4f} bit/símbolo (validação: {objetivo(tau):.3f}; com τ = 0: {objetivo(0.0):.3f})")
        saida = RES / f"fotos_{canal}_mistura"
        saida.mkdir(parents=True, exist_ok=True)
        with open(saida / "escores.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id_imagem", "qualidade", "particao", "foto_reutilizada", "h_celular", "h_camera", "h_IA",
                        "margem", "decisao"])
            for r in aval:
                hv, hc, hi = pont[r["id_imagem"]]
                d = margem(r, tau)
                w.writerow([r["id_imagem"], canal, r["particao"], 0, f"{hv:.6f}", f"{hc:.6f}", f"{hi:.6f}",
                            f"{d:.6f}", "ia" if d > 0 else "foto"])
        (saida / "execucao.json").write_text(json.dumps(dict(K=K, tau=tau, validacao=objetivo(tau),
                                                             n_celular=len(cel_tr), n_camera=len(cam_tr),
                                                             n_ia=len(ia_tr)), indent=2), encoding="utf-8")
    resumo()


def resumo():
    base = {(r["id_imagem"], r["condicao"]): r for r in preparar.ler_csv(CSV_BASE)}
    fontes_foto = [("vision", "Celulares VISION (aparelhos novos)"), ("pexels", "Pexels (imagens novas)"),
                   ("reddit_teste", "Reddit (imagens novas)"), ("docci", "DOCCI (fonte nunca vista)")]
    grupos_ia = [("sb_principal", "Synthbuster conhecidos"), ("sb_externo", "Synthbuster reservados"),
                 ("of_treino", "OpenFake (geradores do treino)"), ("of_reservado", "OpenFake reservados"),
                 ("reddit", "IA do Reddit")]
    out = ["# Fotos verdadeiras mais variadas no treino — resumo", "",
           "Método C, teste. `vision` = fotos de treino só dos celulares do VISION; `variadas` = VISION + "
           "Pexels + Reddit (arquivo 1). IA de treino: Synthbuster + 13 geradores do OpenFake.", "",
           "## Fotos verdadeiras reconhecidas como foto (especificidade)", "",
           "| Treino | " + " | ".join(n for _, n in fontes_foto) + " |", "|---|" + "---|" * len(fontes_foto)]
    sens_lin, bal_lin = [], []
    for canal in CANAIS:
        for fotos in ("vision", "variadas", "mistura"):
            p = RES / f"fotos_{canal}_{fotos}" / "escores.csv"
            if not p.exists():
                continue
            ac = defaultdict(list)
            for r in csv.DictReader(open(p, encoding="utf-8")):
                if r["foto_reutilizada"] == "1" or r["particao"] != "teste":
                    continue
                b = base[(r["id_imagem"], r["qualidade"])]
                ac[b["cenario"]].append(float((r["decisao"] == "ia") == (b["classe"] == "ia")))
            nome = f"{canal} · {fotos}"
            out.append(f"| {nome} | " + " | ".join(f"{np.mean(ac[k]):.2f} (n={len(ac[k])})" if ac[k] else "—"
                                                   for k, _ in fontes_foto) + " |")
            sens_lin.append(f"| {nome} | " + " | ".join(f"{np.mean(ac[k]):.2f}" if ac[k] else "—"
                                                        for k, _ in grupos_ia) + " |")
            ia_tudo = [x for k, _ in grupos_ia for x in ac[k]]
            bal_lin.append(f"| {nome} | " + " | ".join(
                "{:.3f} [{:.2f}–{:.2f}]".format(*eof._bal_boot(ac[k], ia_tudo)[:3]) if ac[k] else "—"
                for k, _ in fontes_foto) + " |")
    out += ["", "## IA reconhecida como IA (sensibilidade)", "",
            "| Treino | " + " | ".join(n for _, n in grupos_ia) + " |", "|---|" + "---|" * len(grupos_ia)] + sens_lin
    out += ["", "## Acurácia balanceada por fonte de foto (contra toda a IA de teste) [IC 95%]", "",
            "| Treino | " + " | ".join(n for _, n in fontes_foto) + " |", "|---|" + "---|" * len(fontes_foto)] + bal_lin
    out += ["", "Dados: VISION (CC BY-SA 4.0); OpenFake (CC BY-NC 4.0), incluindo as fotos Pexels, Reddit e "
            "DOCCI que ele distribui; Synthbuster."]
    (RES / "fotos_resumo.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("etapa", choices=["preparar", "rodar", "mistura", "tudo", "resumo"])
    a = ap.parse_args()
    if a.etapa in ("preparar", "tudo"):
        preparar_dados()
    if a.etapa in ("rodar", "tudo"):
        rodar()
    if a.etapa in ("mistura", "tudo"):
        mistura()
    if a.etapa == "resumo":
        resumo()


if __name__ == "__main__":
    main()
