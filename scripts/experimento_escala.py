#!/usr/bin/env python3
"""Dois testes sobre o atalho de tamanho no experimento com celulares (VISION).

    python scripts/experimento_escala.py preparar   # gera os canais novos a partir do experimento_celular
    python scripts/experimento_escala.py rodar      # treinos nat, amp, n1024 e n256
    python scripts/experimento_escala.py resumo

Pré-requisito: `python scripts/experimento_celular.py preparar` (mesmas partições, mesmas imagens
de IA, mesmas qualidades de JPEG).

Teste 1 — ampliar a IA até o tamanho de foto (amp)
    amp    foto nativa do celular; IA ampliada (LANCZOS) até o lado maior mediano das fotos nativas e
           gravada em JPEG com a mesma qualidade do canal nat.
    ampF   mesma IA ampliada; a foto é reduzida a 1024 px e ampliada de volta ao tamanho original
           (zoom digital / foto ampliada num editor), JPEG na qualidade do aparelho.
           Se o modelo treinado em amp aprender "interpolação = IA", as fotos daqui viram IA.
    O modelo amp também é testado em nat (IA no tamanho em que o gerador a entrega).

Teste 2 — escala comum antes de medir (normalização no classificador)
    n1024    toda imagem (foto e IA, já como chega: JPEG do aparelho / JPEG do canal nat) é reduzida
             a lado maior 1024 px antes do recorte; nunca ampliada.
    n1024wa  idem a partir do canal WhatsApp (foto natWA; IA do canal wa).
    n256     redução até o lado menor 256 px: o recorte de 256 × 256 vê a cena inteira em todas as
             imagens (mesmo "campo de visão", nenhuma ampliada; GLIDE já tem 256 px).
    n256wa   idem a partir do canal WhatsApp.
    Um modelo único por nível (sem roteamento), treinado nas versões nat e wa juntas.

Saídas: resultados/escala_treino_{nat,amp,n1024,n256}/ e resultados/escala_resumo.md.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image  # noqa: E402

import config  # noqa: E402
import experimento_celular as cel  # noqa: E402
import preparar  # noqa: E402

PASTA = config.DATA / "derivados_escala"
CSV_BASE = config.DATA / "derivados_escala.csv"
RES = config.RAIZ / "resultados"
NOVAS = ["amp", "ampF", "n1024", "n1024wa", "n256", "n256wa"]
CONDS = ["nat", "red"] + NOVAS
TREINOS = {"nat": ["nat"], "amp": ["amp"], "n1024": ["n1024", "n1024wa"], "n256": ["n256", "n256wa"]}
METODOS = ("A", "C")
ROTULOS = dict(nat="Celular (nativa)", red="Foto reduzida a 1024 px", amp="IA ampliada · foto nativa",
               ampF="IA ampliada · foto ampliada", n1024="Normalizada 1024 · nat",
               n1024wa="Normalizada 1024 · WhatsApp", n256="Normalizada 256 · nat",
               n256wa="Normalizada 256 · WhatsApp")


def norm1024(im):
    return cel.reduzir_lado_maior(im, 1024)


def norm256(im):
    return preparar.reduzir(im, config.RECORTE)[0]


def salvar(im, cond, id_):
    rec, _, _ = preparar.recorte_central(im)
    p = PASTA / cond / f"{id_}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    rec.save(p, "PNG")
    return preparar.rel(p)


def processar(args):
    r, arq_nat, arq_wa, lado_foto, q_wa, lado_wa = args
    out = []
    try:
        q = int(r["qualidade_est"]) if r["qualidade_est"] else 95
        im = preparar.abrir_sintetica(Path(arq_nat))
        if r["classe"] == "ia":
            nat = cel.jpeg(im, q)                                    # igual ao canal nat
            wa = cel.jpeg(cel.reduzir_lado_maior(im, lado_wa), q_wa)  # igual ao canal wa
            f = lado_foto / max(im.size)
            amp = cel.jpeg(im.resize((round(im.size[0] * f), round(im.size[1] * f)),
                                     Image.Resampling.LANCZOS), q)
            versoes = dict(amp=amp, ampF=amp)
        else:
            nat = im
            wa = preparar.abrir_sintetica(Path(arq_wa))
            red = cel.reduzir_lado_maior(im, 1024)
            ampF = cel.jpeg(red.resize(im.size, Image.Resampling.LANCZOS), q)
            versoes = dict(amp=nat, ampF=ampF)
        versoes.update(n1024=norm1024(nat), n1024wa=norm1024(wa), n256=norm256(nat), n256wa=norm256(wa))
        for cond, img in versoes.items():
            out.append({**r, "condicao": cond, "caminho": salvar(img, cond, r["id_imagem"]),
                        "largura_orig": img.size[0], "altura_orig": img.size[1]})
        return out, ""
    except Exception as e:  # noqa: BLE001
        return [], f"{r['id_imagem']}: {e}"


def preparar_dados():
    base = preparar.ler_csv(cel.CSV_BASE)
    params = json.loads(cel.PARAMS.read_text(encoding="utf-8"))
    nat = [r for r in base if r["condicao"] == "nat"]
    lado_foto = int(statistics.median(max(int(r["largura_orig"]), int(r["altura_orig"]))
                                      for r in nat if r["classe"] == "foto"))
    print(f"IA ampliada até lado maior {lado_foto} px (mediana das fotos nativas)")
    synth = {}
    tarefas = []
    for r in nat:
        if r["classe"] == "foto":
            ap = cel.VISION / r["fonte"] / "images"
            arq = ap / "nat" / f"{r['id_imagem']}.jpg"
            wa = ap / "natWA" / f"{r['id_imagem'].replace('_I_nat_', '_I_natWA_')}.jpg"
        else:
            g = r["fonte"]
            if g not in synth:
                synth[g] = {p.stem.lower(): p for p in (cel.SYNTH / g).iterdir()}
            arq, wa = synth[g][r["id_cena"]], None
        tarefas.append((r, str(arq), str(wa) if wa else None, lado_foto, params["qualidade_wa"], params["lado_wa"]))
    linhas = [r for r in base if r["condicao"] in ("nat", "red")]
    erros = []
    with ProcessPoolExecutor() as ex:
        for n, (out, e) in enumerate(ex.map(processar, tarefas, chunksize=4), 1):
            linhas += out
            erros += [e] if e else []
            if n % 300 == 0 or n == len(tarefas):
                print(f"  {n}/{len(tarefas)} ({len(erros)} erros)", flush=True)
    for e in erros[:20]:
        print("  ERRO", e)
    preparar.escrever_csv(CSV_BASE, cel.CAMPOS, linhas)
    print(f"{len(linhas)} recortes em {preparar.rel(CSV_BASE)}: {Counter(r['condicao'] for r in linhas)}")
    (PASTA / "parametros.json").write_text(json.dumps(dict(lado_ia_ampliada=lado_foto, erros=erros),
                                                      indent=2, ensure_ascii=False), encoding="utf-8")


def rodar():
    import avaliar
    import experimento
    experimento.CONDICOES = list(CONDS)
    avaliar.CONDICOES = list(CONDS)
    avaliar.ROTULO_COND.update(ROTULOS)
    base = preparar.ler_csv(CSV_BASE)
    for treino, usar in TREINOS.items():
        linhas = []
        for r in base:
            linhas.append(r)
            if r["particao"] in ("treino", "validacao") and r["condicao"] in usar:
                linhas.append({**r, "condicao": "ref", "id_imagem": f"{r['id_imagem']}@{r['condicao']}"})
        tmp = config.DATA / f"derivados_escala_{treino}.csv"
        preparar.escrever_csv(tmp, cel.CAMPOS, linhas)
        saida = RES / f"escala_treino_{treino}"
        print(f"\n===== Treino {treino} -> {preparar.rel(saida)}", flush=True)
        experimento.executar(derivados_csv=tmp, saida=saida, cond_treino="ref", metodos=METODOS)
        (saida / "LEIA.txt").write_text(f"Treino e validação nos canais {', '.join(usar)}; teste em "
                                        f"{', '.join(CONDS)}.\n", encoding="utf-8")
        avaliar.avaliar(saida, derivados_csv=tmp, figuras=False)
    resumo()


def resumo():
    import avaliar
    out = ["# Testes de escala (VISION) — resumo", "",
           "Acurácia balanceada no teste (IC 95% por bootstrap de cena); entre parênteses, a especificidade "
           "(fotos verdadeiras chamadas de foto). Método C; `—` = condição fora do propósito do treino.", ""]
    for cen, nome in (("principal", "Geradores conhecidos"), ("externo", "Geradores reservados")):
        out += [f"## {nome}", "", "| Treino | " + " | ".join(ROTULOS[c] for c in CONDS) + " |",
                "|---|" + "---|" * len(CONDS)]
        for t in TREINOS:
            p = RES / f"escala_treino_{t}" / "metricas.csv"
            if not p.exists():
                continue
            met = {(r["cenario"], r["qualidade"], r["metodo"]): r for r in avaliar.ler(p)}
            cel_ = []
            for c in CONDS:
                r = met.get((cen, c, "C"))
                cel_.append(f"{float(r['acuracia_balanceada']):.3f} ({float(r['especificidade']):.2f})" if r else "—")
            out.append(f"| {t} | " + " | ".join(cel_) + " |")
        out.append("")
    (RES / "escala_resumo.md").write_text("\n".join(out) + "\n", encoding="utf-8")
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
