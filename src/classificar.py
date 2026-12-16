#!/usr/bin/env python3
"""Classifica imagens avulsas com os modelos do experimento principal (demonstração).

    python src/classificar.py foto.jpg outra.png
    python src/classificar.py --escala-fotos reduzida foto.jpg     # modelos do controle de escala
    python src/classificar.py --pasta minhas_imagens/
    python src/classificar.py foto.jpg --metodos C                 # --metodos vai depois das imagens

Treina os pares de modelos (foto × IA) nas referências do treino, com o K escolhido no experimento
(resultados/principal*/execucao.json), e aplica a mesma regra do experimento a cada imagem:
recorte central 256 × 256, luminância, d = h_foto − h_IA, d > 0 → IA. Aceita PNG, JPEG, WebP, TIFF
e NEF (revelado como no experimento). O treino leva alguns segundos; nada é gravado em disco.

A margem d é um custo de código em bits/símbolo, não uma probabilidade. Os modelos só viram fotos
de três câmeras Nikon e imagens de SDXL e DALL·E 2: fora dessas fontes, o resultado é uma
demonstração, não um veredito.

Modelo de celular (depois de scripts/experimento_celular.py):
    python src/classificar.py --modelo celular foto_do_celular.jpg imagem_do_whatsapp.jpg
Detecta o canal pelo arquivo (qualidade JPEG estimada e tamanho), usa o especialista do canal
(celular nativo ou WhatsApp, treinados com o VISION e 6 geradores do Synthbuster) e responde
"inconclusivo" quando |d| fica abaixo do limiar que, na validação, rejeita 20% das imagens.

Modelo geral (depois de scripts/experimento_fotos.py mistura):
    python src/classificar.py --modelo geral foto.jpg imagem_gerada.png
Mesmo detector de canal, mas com dois modelos de foto (celular e câmera/foto editada) e IA de
2022–2025 (Synthbuster + OpenFake): d = min(h_celular, h_câmera) − h_IA − τ. Recomendado para
imagens de origem desconhecida; no canal WhatsApp, fotos de câmera e IA ainda se confundem.

Modo interativo (apresentação): treina os dois canais uma vez (~2 min) e fica pedindo imagens:
    python src/classificar.py --modelo geral --interativo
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

ROTULO = {"A": "A pixels", "B": "B histograma", "C": "C resíduos", "D": "D resíduos 2D"}


def carregar_modelos(escala: str, metodos: list[str]) -> tuple[dict, dict]:
    pasta = config.RAIZ / "resultados" / ("principal" if escala == "nativa" else f"principal_{escala}")
    execucao = pasta / "execucao.json"
    if not execucao.exists():
        sys.exit(f"Rode antes o experimento: python src/experimento.py --escala-fotos {escala}")
    K = json.loads(execucao.read_text(encoding="utf-8"))["K_escolhido"]
    linhas = carregar_tabela(config.caminhos_derivados(escala)[1])
    treino = [r for r in linhas if r["particao"] == "treino" and r["condicao"] == "ref"
              and r["cenario"] == "principal"]
    sim = Simbolos()
    return {m: treinar_par(m, K[m], treino, sim) for m in metodos}, K


COBERTURA_CELULAR = 0.8      # fração da validação que recebe veredito (o resto é "inconclusivo")


def parametros_canal() -> dict:
    """Limiar de qualidade JPEG e lado do WhatsApp usados por canal_do_arquivo (experimento de celular)."""
    import numpy as np
    params_p = config.DATA / "derivados_celular" / "parametros.json"
    if not params_p.exists():
        sys.exit("Rode antes: python scripts/experimento_celular.py tudo")
    params = json.loads(params_p.read_text(encoding="utf-8"))
    base = carregar_tabela(config.DATA / "derivados_celular.csv")
    tr = [r for r in base if r["particao"] == "treino" and r["classe"] == "foto"]
    med = {c: float(np.median([int(r["qualidade_est"]) for r in tr if r["condicao"] == c])) for c in ("nat", "wa")}
    return dict(limiar_q=(med["nat"] + med["wa"]) / 2, lado_wa=params["lado_wa"])


def carregar_celular(metodos: list[str]) -> dict:
    """Especialistas por canal do experimento de celular + detector de canal + limiares de abstenção."""
    import numpy as np
    out = dict(parametros_canal(), canais={})
    sim = Simbolos()
    for canal in ("nat", "wa"):
        pasta = config.RAIZ / "resultados" / f"celular_treino_{canal}"
        K = json.loads((pasta / "execucao.json").read_text(encoding="utf-8"))["K_escolhido"]
        linhas = carregar_tabela(config.DATA / f"derivados_celular_{canal}.csv")
        treino = [r for r in linhas if r["particao"] == "treino" and r["condicao"] == "ref"
                  and r["cenario"] == "principal"]
        val = carregar_tabela(pasta / "validacao.csv")
        tau = {m: float(np.quantile([abs(float(r["margem"])) for r in val
                                     if r["metodo"] == m and int(r["ordem"]) == K[m]], 1 - COBERTURA_CELULAR))
               for m in metodos}
        out["canais"][canal] = dict(modelos={m: treinar_par(m, K[m], treino, sim) for m in metodos}, K=K, tau=tau)
    return out


FOTOS_CAMERA = {"pexels", "reddit_treino"}     # cenários das fotos de câmera no treino (experimento_fotos)


def carregar_geral(canal: str) -> dict:
    """Mistura de scripts/experimento_fotos.py, canal 'nat' ou 'wa': dois modelos de foto (celular =
    VISION; câmera = Pexels + Reddit) e um de IA (Synthbuster + 13 geradores do OpenFake), método C.
    d = min(h_celular, h_câmera) − h_IA − τ, com τ e K do execucao.json; o limiar de abstenção vem
    das margens da validação gravadas em escores.csv (mesma cobertura do modelo de celular)."""
    import numpy as np
    pasta = config.RAIZ / "resultados" / f"fotos_{canal}_mistura"
    if not (pasta / "execucao.json").exists():
        sys.exit("Rode antes: python scripts/experimento_fotos.py mistura")
    ex = json.loads((pasta / "execucao.json").read_text(encoding="utf-8"))
    base = [r for r in carregar_tabela(config.DATA / "derivados_fotos.csv")
            if r["condicao"] == canal and r["particao"] == "treino"]
    ia = [r for r in base if r["classe"] == "ia" and r["cenario"] in ("sb_principal", "of_treino")]
    cel = [r for r in base if r["classe"] == "foto" and r["cenario"] == "vision"]
    cam = [r for r in base if r["classe"] == "foto" and r["cenario"] in FOTOS_CAMERA]
    sim = Simbolos()
    m_cel = treinar_par("C", ex["K"], cel + ia, sim)
    m_cam = treinar_par("C", ex["K"], cam, sim)
    val = [abs(float(r["margem"])) for r in carregar_tabela(pasta / "escores.csv") if r["particao"] == "validacao"]
    return dict(celular=m_cel["foto"], camera=m_cam["foto"], ia=m_cel["ia"], tau=ex["tau"], K=ex["K"],
                abst=float(np.quantile(val, 1 - COBERTURA_CELULAR)), n=(len(cel), len(cam), len(ia)))


def treinar_canal(geral: dict, canal: str) -> dict:
    """Treina (uma vez) os modelos do canal e guarda em `geral`."""
    if canal not in geral:
        t1 = time.perf_counter()
        print(f"[treinando os modelos do canal {'WhatsApp' if canal == 'wa' else 'nativo'}...]", flush=True)
        g = geral[canal] = carregar_geral(canal)
        print(f"[canal {canal} pronto em {time.perf_counter() - t1:.1f} s: {g['n'][0]} fotos de celular, "
              f"{g['n'][1]} de câmera, {g['n'][2]} IA; K = {g['K']}, τ = {g['tau']:+.4f}]\n", flush=True)
    return geral[canal]


def classificar_geral(p: Path, canais_p: dict, geral: dict) -> str | None:
    """Classifica uma imagem com o modelo geral, imprime o resultado e devolve o veredito."""
    try:
        canal, desc = canal_do_arquivo(p, canais_p)
        rec, _ = abrir(p)
    except Exception as e:  # noqa: BLE001
        print(f"{p.name}: não foi possível classificar ({e})\n")
        return None
    g = treinar_canal(geral, canal)
    x = simbolos.extrair(rec, METODOS["C"][0])
    hv, hc, hi = (g[k].custo(x) / x.size for k in ("celular", "camera", "ia"))
    d = min(hv, hc) - hi - g["tau"]
    veredito = "inconclusivo" if abs(d) < g["abst"] else ("IA" if d > 0 else "fotografia")
    print(f"{p.name}  ({desc}) -> canal {'WhatsApp' if canal == 'wa' else 'nativo'}")
    print(f"   h_celular = {hv:.3f}  h_câmera = {hc:.3f}  h_IA = {hi:.3f}  "
          f"(foto mais parecida: {'celular' if hv <= hc else 'câmera'})")
    print(f"   d = {d:+.3f}  (limiar {g['abst']:.3f})  ->  {veredito}")
    if canal == "wa" and veredito == "IA" and hc < hv:
        print("   aviso: depois do WhatsApp, fotos de câmera e IA se confundem (acerto ~0,6 no teste)")
    print(flush=True)
    return veredito


def canal_do_arquivo(p: Path, cel: dict) -> tuple[str, str]:
    """('nat' | 'wa', descrição) pela qualidade JPEG estimada e pelo lado maior do arquivo."""
    import numpy as np
    from PIL import Image
    padrao = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57,
                       69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64,
                       81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99])
    with Image.open(p) as im:
        lado, q = max(im.size), None
        tabelas = getattr(im, "quantization", None)
        if tabelas:
            e = 100.0 * np.sum(tabelas[0]) / padrao.sum()
            q = round(max(1, min(100, (200 - e) / 2 if e <= 100 else 5000 / e)))
    wa = q is not None and q <= cel["limiar_q"] and lado <= 1.05 * cel["lado_wa"]
    desc = f"JPEG Q≈{q}" if q is not None else "sem JPEG"
    return ("wa" if wa else "nat"), f"{desc}, lado maior {lado} px"


def abrir(p: Path):
    im = revelar_raw(p) if p.suffix.lower() == ".nef" else abrir_sintetica(p)
    return recorte_central(im)[0], im.size


def pontuar(par: dict, metodo: str, rec) -> tuple[float, float]:
    x = simbolos.extrair(rec, METODOS[metodo][0])
    return par["foto"].custo(x) / x.size, par["ia"].custo(x) / x.size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("imagens", nargs="*", type=Path)
    ap.add_argument("--pasta", type=Path, help="classifica todas as imagens da pasta")
    ap.add_argument("--escala-fotos", default="nativa", choices=config.ESCALAS_FOTOS)
    ap.add_argument("--metodos", nargs="+", default=None, choices=["A", "B", "C", "D"],
                    help="padrão: A B C (principal) ou C (celular)")
    ap.add_argument("--modelo", default="principal", choices=["principal", "celular", "geral"])
    ap.add_argument("--interativo", action="store_true",
                    help="(--modelo geral) treina uma vez e fica pedindo caminhos de imagens")
    a = ap.parse_args()
    a.metodos = a.metodos or (["C"] if a.modelo == "celular" else ["A", "B", "C"])
    if a.modelo == "geral" and a.metodos != ["A", "B", "C"] and a.metodos != ["C"]:
        ap.error("--modelo geral usa só o método C")
    if a.interativo and a.modelo != "geral":
        ap.error("--interativo só existe com --modelo geral")

    imagens = list(a.imagens)
    if a.pasta:
        imagens += sorted(p for p in a.pasta.iterdir() if p.suffix.lower() in EXTENSOES | {".nef"})
    if not imagens and not a.interativo:
        ap.error("informe ao menos uma imagem, --pasta ou --interativo")

    t0 = time.perf_counter()
    if a.modelo == "geral":
        canais_p, geral = parametros_canal(), {}
        print(f"Canal WhatsApp se Q ≤ {canais_p['limiar_q']:.1f} e lado maior ≤ "
              f"{1.05 * canais_p['lado_wa']:.0f} px.\n")
        if a.interativo:
            for canal in ("nat", "wa"):
                treinar_canal(geral, canal)
            print("Pronto. Cole ou arraste o caminho de uma imagem e aperte Enter (Enter vazio ou 'sair' encerra).\n")
            while True:
                try:
                    linha = input("Imagem: ").replace("﻿", "").strip()
                    linha = linha.removeprefix("& ").strip().strip('"').strip("'").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if linha.lower() in ("", "sair", "q"):
                    break
                classificar_geral(Path(linha), canais_p, geral)
            return
        for p in imagens:
            classificar_geral(p, canais_p, geral)
        return
    if a.modelo == "celular":
        cel = carregar_celular(a.metodos)
        print(f"Especialistas de celular treinados em {time.perf_counter() - t0:.1f} s. Canal WhatsApp se "
              f"Q ≤ {cel['limiar_q']:.1f} e lado maior ≤ {1.05 * cel['lado_wa']:.0f} px.\n")
        for p in imagens:
            try:
                canal, desc = canal_do_arquivo(p, cel)
                rec, _ = abrir(p)
            except Exception as e:  # noqa: BLE001
                print(f"{p.name}: não foi possível classificar ({e})")
                continue
            esp = cel["canais"][canal]
            print(f"{p.name}  ({desc}) -> especialista {'WhatsApp' if canal == 'wa' else 'celular nativo'}")
            for m in a.metodos:
                hf, hi = pontuar(esp["modelos"][m], m, rec)
                d = hf - hi
                veredito = "inconclusivo" if abs(d) < esp["tau"][m] else ("IA" if d > 0 else "fotografia")
                print(f"   {ROTULO[m]:<13} d = {d:+.3f}  (limiar {esp['tau'][m]:.3f})  ->  {veredito}")
            print()
        return

    modelos, K = carregar_modelos(a.escala_fotos, a.metodos)
    print(f"Modelos treinados em {time.perf_counter() - t0:.1f} s (fotos em escala {a.escala_fotos}; "
          + ", ".join(f"{m} K={K[m]}" for m in a.metodos) + ")\n")

    for p in imagens:
        try:
            rec, tamanho = abrir(p)
        except Exception as e:  # noqa: BLE001
            print(f"{p.name}: não foi possível classificar ({e})")
            continue
        print(f"{p.name}  ({tamanho[0]} × {tamanho[1]}, recorte central 256 × 256)")
        for m in a.metodos:
            hf, hi = pontuar(modelos[m], m, rec)
            d = hf - hi
            print(f"   {ROTULO[m]:<13} h_foto = {hf:.3f}  h_IA = {hi:.3f}  d = {d:+.3f}  ->  "
                  f"{'IA' if d > 0 else 'fotografia'}")
        print()


if __name__ == "__main__":
    main()
