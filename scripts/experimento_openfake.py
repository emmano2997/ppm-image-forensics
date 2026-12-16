#!/usr/bin/env python3
"""Imagens de IA grandes e recentes (OpenFake) contra as fotos de celular do VISION.

    python scripts/baixar_openfake.py core --shards 0
    python scripts/baixar_openfake.py reddit --shards 0 --reais
    python scripts/experimento_openfake.py preparar
    python scripts/experimento_openfake.py rodar

Pré-requisitos: experimento_celular.py preparar e experimento_escala.py preparar (fotos do VISION,
IA do Synthbuster e as versões normalizadas, com as mesmas partições).

Pergunta: com IA que já nasce grande (2–4 MP, geradores de 2025), o atalho de tamanho some? E o
modelo treinado só no Synthbuster (2022–23) reconhece geradores novos?

IA do OpenFake (core, teste OOD do próprio OpenFake)
    Geradores de treino (TREINO_OF): treino/validação/teste 60/15/25 por imagem.
    Geradores reservados: só no teste — nunca vistos por nenhum modelo.
    Como no VISION, a IA vai para o canal nat em JPEG com a qualidade sorteada das fotos da
    partição; o canal wa é a simulação medida do WhatsApp (1280 px, Q92) e n1024/n256 são as
    normalizações de escala.
Reddit (OpenFake `reddit`): IA e fotos postadas em subreddits, como circularam. Só teste; o canal nat
    é a imagem como veio (sem regravar), wa/n1024/n256 derivam dela.

Treinos (método C): canal ∈ {nat, wa, n1024, n256} × IA de treino ∈ {sb (só Synthbuster),
sbof (Synthbuster + OpenFake de treino)}. Saídas: resultados/openfake_<canal>_<ia>/ e
resultados/openfake_resumo.md.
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
import experimento_escala as esc  # noqa: E402
import preparar  # noqa: E402

OF = config.DATA / "raw" / "openfake"
PASTA = config.DATA / "derivados_openfake"
CSV_BASE = config.DATA / "derivados_openfake.csv"
RES = config.RAIZ / "resultados"
TREINO_OF = ["z-image-turbo", "flux.2-klein-9b", "illustrious", "veo-3", "wan-video-2.5", "recraft-v3",
             "ernie-image-turbo", "ernie-image", "lumina-17-2-25", "frames-23-1-25", "aurora-20-1-25",
             "recraft-v2", "halfmoon-4-4-25"]
CANAIS = {"nat": ["nat"], "wa": ["wa"], "n1024": ["n1024", "n1024wa"], "n256": ["n256", "n256wa"]}
CONDS = ["nat", "wa", "n1024", "n1024wa", "n256", "n256wa"]
METODOS = ("C",)
SEMENTE = config.SEMENTE


def processar(args):
    r, q, q_wa, lado_wa = args
    out = []
    try:
        im = preparar.abrir_sintetica(Path(r["arquivo"]))
        nat = im if q is None else cel.jpeg(im, q)          # reddit: como veio; core: JPEG de foto
        wa = cel.jpeg(cel.reduzir_lado_maior(nat, lado_wa), q_wa)
        versoes = dict(nat=nat, wa=wa, n1024=esc.norm1024(nat), n1024wa=esc.norm1024(wa),
                       n256=esc.norm256(nat), n256wa=esc.norm256(wa))
        for cond, img in versoes.items():
            rec, _, _ = preparar.recorte_central(img)
            p = PASTA / cond / f"{r['id']}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            rec.save(p, "PNG")
            out.append(dict(id_imagem=r["id"], id_cena=r["id"], classe=r["classe"], fonte=r["fonte"],
                            cenario=r["cenario"], particao=r["particao"], condicao=cond,
                            caminho=preparar.rel(p), qualidade_est=q or "", largura_orig=img.size[0],
                            altura_orig=img.size[1], luminancia=round(float(np.asarray(rec.convert("L")).mean()), 2)))
        return out, ""
    except Exception as e:  # noqa: BLE001
        return [], f"{r['id']}: {e}"


def preparar_dados():
    rng = random.Random(SEMENTE)
    params = json.loads(cel.PARAMS.read_text(encoding="utf-8"))
    q_part = {k: [q for q, n in v for _ in range(n)] for k, v in params["qualidade_nat_por_particao"].items()}
    imgs = []
    for cfg in ("core", "reddit"):
        with open(OF / cfg / "indice.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if min(int(r["largura"]), int(r["altura"])) < config.RECORTE:
                    continue
                if cfg == "core":
                    if r["label"] != "fake":
                        continue
                    u = rng.random()   # geradores de treino: 60/15/25 por imagem; reservados: só teste
                    part = (("treino" if u < 0.6 else "validacao" if u < 0.75 else "teste")
                            if r["model"] in TREINO_OF else "teste")
                    cen = "of_treino" if r["model"] in TREINO_OF else "of_reservado"
                elif r["shard"] != "0":
                    continue   # outros arquivos do Reddit são fotos de treino (experimento_fotos.py)
                else:
                    part, cen = "teste", "reddit"
                imgs.append(dict(id=f"of_{r['row_id']}", classe="ia" if r["label"] == "fake" else "foto",
                                 fonte=("reddit_" + r["label"]) if cfg == "reddit" else r["model"],
                                 cenario=cen, particao=part, arquivo=str(config.RAIZ / r["arquivo"]),
                                 cfg=cfg))
    # Reddit: tantas imagens de IA quanto fotos (sorteio com semente)
    rd_ia = [r for r in imgs if r["cfg"] == "reddit" and r["classe"] == "ia"]
    n_rd_foto = sum(r["cfg"] == "reddit" and r["classe"] == "foto" for r in imgs)
    fora = {r["id"] for r in rng.sample(rd_ia, max(len(rd_ia) - n_rd_foto, 0))}
    imgs = [r for r in imgs if r["id"] not in fora]
    print(f"OpenFake: {len(imgs)} imagens; {Counter((r['cenario'], r['particao'], r['classe']) for r in imgs)}")
    tarefas = [(r, None if r["cfg"] == "reddit" else rng.choice(q_part[r["particao"]]),
                params["qualidade_wa"], params["lado_wa"]) for r in imgs]
    linhas, erros = [], []
    with ProcessPoolExecutor() as ex:
        for n, (out, e) in enumerate(ex.map(processar, tarefas, chunksize=4), 1):
            linhas += out
            erros += [e] if e else []
            if n % 500 == 0 or n == len(tarefas):
                print(f"  {n}/{len(tarefas)} ({len(erros)} erros)", flush=True)
    for e in erros[:20]:
        print("  ERRO", e)
    # VISION + Synthbuster já preparados (mesmas partições do experimento de celular)
    base = [r for r in preparar.ler_csv(cel.CSV_BASE) if r["condicao"] in ("nat", "wa")]
    base += [r for r in preparar.ler_csv(esc.CSV_BASE) if r["condicao"] in ("n1024", "n1024wa", "n256", "n256wa")]
    for r in base:
        r["cenario"] = "sb_" + r["cenario"] if r["classe"] == "ia" else "vision"
    preparar.escrever_csv(CSV_BASE, cel.CAMPOS, base + linhas)
    print(f"{len(base) + len(linhas)} recortes em {preparar.rel(CSV_BASE)}; {len(erros)} erros")


def rodar():
    import experimento
    base = preparar.ler_csv(CSV_BASE)
    for canal, usar in CANAIS.items():
        for ia in ("sb", "sbof"):
            linhas = []
            for r in base:
                if r["condicao"] not in usar:
                    continue
                # o experimento só treina no cenário "principal"; o que não entra no treino vira "fora"
                treina = r["classe"] == "foto" or r["cenario"] == "sb_principal" or \
                    (ia == "sbof" and r["cenario"] == "of_treino")
                linhas.append({**r, "cenario": "principal" if treina else "fora"})
                if r["particao"] in ("treino", "validacao") and treina:
                    linhas.append({**linhas[-1], "condicao": "ref", "id_imagem": f"{r['id_imagem']}@{r['condicao']}"})
            tmp = config.DATA / f"derivados_openfake_{canal}_{ia}.csv"
            preparar.escrever_csv(tmp, cel.CAMPOS, linhas)
            experimento.CONDICOES = list(usar)
            saida = RES / f"openfake_{canal}_{ia}"
            print(f"\n===== Canal {canal}, IA de treino {ia} -> {preparar.rel(saida)}", flush=True)
            experimento.executar(derivados_csv=tmp, saida=saida, cond_treino="ref", metodos=METODOS)
    resumo()


def _bal_boot(fotos, ias, n=1000, rng=None):
    """Acurácia balanceada (especificidade nas fotos, sensibilidade na IA) e IC 95% por bootstrap."""
    fotos, ias = np.asarray(fotos, float), np.asarray(ias, float)
    rng = rng or np.random.default_rng(SEMENTE)
    b = [(rng.choice(fotos, len(fotos)).mean() + rng.choice(ias, len(ias)).mean()) / 2 for _ in range(n)]
    return (fotos.mean() + ias.mean()) / 2, np.quantile(b, 0.025), np.quantile(b, 0.975), fotos.mean(), ias.mean()


def resumo():
    base = {(r["id_imagem"], r["condicao"]): r for r in preparar.ler_csv(CSV_BASE)}
    grupos = [("Synthbuster conhecidos", "vision", "sb_principal"), ("Synthbuster reservados", "vision", "sb_externo"),
              ("OpenFake (geradores do treino sbof)", "vision", "of_treino"),
              ("OpenFake reservados (nunca vistos)", "vision", "of_reservado"),
              ("OpenFake ≥ 2000 px (tamanho de foto)", "vision", "of_grande"),
              ("Reddit: IA × fotos postadas", "reddit", "reddit")]
    out = ["# IA grande e recente (OpenFake) × fotos de celular (VISION) — resumo", "",
           "Método C. Acurácia balanceada no teste [IC 95% bootstrap]; entre parênteses especificidade / "
           "sensibilidade. Fotos: VISION (7 celulares de teste) ou fotos do Reddit; `sb` = treino com IA "
           "só do Synthbuster; `sbof` = Synthbuster + 13 geradores do OpenFake.", ""]
    cab = "| Treino | " + " | ".join(g[0] for g in grupos) + " |"
    out += [cab, "|---|" + "---|" * len(grupos)]
    por_fonte = []
    for canal, usar in CANAIS.items():
        for ia in ("sb", "sbof"):
            p = RES / f"openfake_{canal}_{ia}" / "escores.csv"
            if not p.exists():
                continue
            acerto = defaultdict(list)
            for r in csv.DictReader(open(p, encoding="utf-8")):
                if r["foto_reutilizada"] == "1":
                    continue
                b = base[(r["id_imagem"], r["qualidade"])]
                ok = float((r["decisao"] == "ia") == (b["classe"] == "ia"))
                chave = {"reddit_real": "reddit_foto", "reddit_fake": "reddit_ia"}.get(b["fonte"], b["cenario"])
                acerto[chave].append(ok)
                nat = base[(r["id_imagem"], "nat")]
                if b["cenario"].startswith("of_") and max(int(nat["largura_orig"]), int(nat["altura_orig"])) >= 2000:
                    acerto["of_grande"].append(ok)   # IA do OpenFake com tamanho de foto (≥ 2000 px)
                if b["classe"] == "ia":
                    acerto[("fonte", b["fonte"])].append(ok)
            cel_ = []
            for _, fot, ias in grupos:
                fotos = acerto["reddit_foto"] if fot == "reddit" else acerto["vision"]
                ia_ok = acerto["reddit_ia"] if ias == "reddit" else acerto[ias]
                cel_.append("—" if not fotos or not ia_ok else
                            "{:.3f} [{:.2f}–{:.2f}] ({:.2f} / {:.2f})".format(*_bal_boot(fotos, ia_ok)))
            out.append(f"| {canal} · {ia} | " + " | ".join(cel_) + " |")
            for (k, f), v in sorted((k, v) for k, v in acerto.items() if isinstance(k, tuple)):
                por_fonte.append((canal, ia, f, len(v), 1 - np.mean(v)))
    out += ["", "## Taxa de erro por gerador (IA chamada de foto), teste", "",
            "| Treino | Gerador | n | erro |", "|---|---|---|---|"]
    out += [f"| {c} · {i} | {f} | {n} | {e:.0%} |" for c, i, f, n, e in por_fonte]
    out += ["", "Dados: OpenFake (Livernoche et al., 2025, arXiv:2509.09495), licença CC BY-NC 4.0; "
            "VISION (Shullani et al., 2017), CC BY-SA 4.0; Synthbuster (Bammey, 2023)."]
    (RES / "openfake_resumo.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("etapa", choices=["preparar", "rodar", "tudo", "resumo"])
    a = ap.parse_args()
    if a.etapa in ("preparar", "tudo"):
        preparar_dados()
    if a.etapa in ("rodar", "tudo"):
        rodar()
    if a.etapa == "resumo":
        resumo()


if __name__ == "__main__":
    main()
