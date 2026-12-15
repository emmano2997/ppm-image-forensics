#!/usr/bin/env python3
"""Experimento com fotos de celular (VISION) e WhatsApp real contra 9 geradores do Synthbuster.

    python scripts/baixar_vision.py                  # amostra do VISION (nat + natWA)
    python scripts/experimento_celular.py preparar   # recortes dos dois canais
    python scripts/experimento_celular.py rodar      # treinos nat, wa e misto; roteamento; abstenção

Desenho
    Fotos     VISION (Shullani et al., 2017): 35 celulares de 11 marcas. Partição POR APARELHO
              (21 / 7 / 7): o teste só tem celulares que o modelo nunca viu.
    IA        Synthbuster. Geradores conhecidos (treino, validação e teste): SD 1.3, SD 1.4, SD 2,
              SDXL, DALL·E 2 e GLIDE. Reservados (só teste): DALL·E 3, Midjourney v5 e Firefly.
              Cenas do RAISE disjuntas entre partições (60/20/20).
    Canais    nat  foto como sai do celular (JPEG do aparelho); IA em JPEG com qualidade sorteada
                   da distribuição estimada nas fotos nat da mesma partição (4:2:0).
              wa   foto que passou pelo WhatsApp de verdade (natWA do VISION); IA reduzida ao
                   lado maior medido nas natWA e em JPEG com a qualidade medida nas natWA.
              red  controle de escala: foto nativa reduzida a 1024 px (tamanho típico da IA) e
                   regravada na qualidade do aparelho; IA igual à do canal nat. Se o desempenho
                   cair aqui, o modelo está usando "resolução de câmera" como atalho.
              Nos dois canais as duas classes passam pela mesma cadeia: o modelo não pode separar
              as classes por "tem JPEG ou não".
    Medida    recorte central 256 × 256, luminância; métodos A, B, C, C0 e D do experimento.py.
    Treinos   nat, wa e misto (nat + wa + red); depois roteamento por canal e abstenção.

Saídas: resultados/celular_treino_{nat,wa,misto}/, resultados/celular_roteado/ e
resultados/celular_resumo.md.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import config  # noqa: E402
import preparar  # noqa: E402

VISION = config.DATA / "raw" / "vision"  # baixar_vision.py grava D??_Aparelho/images/{nat,natWA}/
SYNTH = config.SYNTHBUSTER
PASTA = config.DATA / "derivados_celular"
CSV_BASE = config.DATA / "derivados_celular.csv"
PARAMS = PASTA / "parametros.json"
RES = config.RAIZ / "resultados"

CONHECIDOS = ["stable-diffusion-1-3", "stable-diffusion-1-4", "stable-diffusion-2",
              "stable-diffusion-xl", "dalle2", "glide"]
RESERVADOS = ["dalle3", "midjourney-v5", "firefly"]
CONDS = ["nat", "wa", "red"]
LADO_RED = 1024              # controle de escala: foto reduzida ao tamanho típico das imagens de IA
TREINOS = {"nat": ["nat"], "wa": ["wa"], "misto": ["nat", "wa", "red"]}
METODOS = ("A", "B", "C", "C0", "D")
DIV_APARELHOS = (21, 7, 7)
CAMPOS = ["id_imagem", "id_cena", "classe", "fonte", "cenario", "particao", "condicao", "caminho",
          "qualidade_est", "largura_orig", "altura_orig", "luminancia"]

# Tabela de quantização de luminância do padrão JPEG (Anexo K), base da escala de qualidade do libjpeg.
TABELA_PADRAO = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
                          14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                          18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                          49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99])


def qualidade_estimada(im: Image.Image) -> int | None:
    """Qualidade equivalente do libjpeg, pela soma da tabela de luminância (independe da ordem)."""
    q = getattr(im, "quantization", None)
    if not q:
        return None
    escala = 100.0 * np.sum(q[0]) / TABELA_PADRAO.sum()
    return int(round(max(1, min(100, (200 - escala) / 2 if escala <= 100 else 5000 / escala))))


def jpeg(im: Image.Image, qualidade: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=qualidade, subsampling=2, optimize=False)
    buf.seek(0)
    with Image.open(buf) as j:
        return j.convert("RGB")


def reduzir_lado_maior(im: Image.Image, lado: int) -> Image.Image:
    f = max(im.size) / lado
    return im if f <= 1 else im.resize((round(im.size[0] / f), round(im.size[1] / f)), Image.Resampling.LANCZOS)


def salvar_recorte(im: Image.Image, cond: str, id_: str) -> tuple[str, float]:
    rec, _, _ = preparar.recorte_central(im)
    p = PASTA / cond / f"{id_}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    rec.save(p, "PNG")
    return preparar.rel(p), float(np.asarray(rec.convert("L")).mean())


# =============================================================================
# Preparação
# =============================================================================
def medir_foto(p: Path):
    try:
        with Image.open(p) as im:
            q = qualidade_estimada(im)
            w, h = im.size
        return str(p), q, w, h, ""
    except Exception as e:  # noqa: BLE001
        return str(p), None, 0, 0, str(e)


def processar_foto(args):
    r = args
    out = []
    try:
        for cond, arq in (("nat", r["nat"]), ("wa", r["wa"]), ("red", r["nat"])):
            with Image.open(arq) as im0:
                q = qualidade_estimada(im0)
            im = preparar.abrir_sintetica(Path(arq))
            if cond == "red":   # mesma foto nativa, reduzida e regravada na qualidade do aparelho
                im = jpeg(reduzir_lado_maior(im, LADO_RED), q or 95)
            cam, lum = salvar_recorte(im, cond, r["id"])
            out.append(dict(id_imagem=r["id"], id_cena=r["id"], classe="foto", fonte=r["aparelho"],
                            cenario="principal", particao=r["particao"], condicao=cond, caminho=cam,
                            qualidade_est=q, largura_orig=im.size[0], altura_orig=im.size[1],
                            luminancia=round(lum, 2)))
        return out, ""
    except Exception as e:  # noqa: BLE001
        return [], f"{r['id']}: {e}"


def processar_ia(args):
    r, q_nat, lado_wa, q_wa = args
    out = []
    try:
        im = preparar.abrir_sintetica(Path(r["arquivo"]))
        versoes = {"nat": (jpeg(im, q_nat), q_nat), "wa": (jpeg(reduzir_lado_maior(im, lado_wa), q_wa), q_wa)}
        for cond, (img, q) in versoes.items():
            cam, lum = salvar_recorte(img, cond, r["id"])
            out.append(dict(id_imagem=r["id"], id_cena=r["cena"], classe="ia", fonte=r["gerador"],
                            cenario=r["cenario"], particao=r["particao"], condicao=cond, caminho=cam,
                            qualidade_est=q, largura_orig=img.size[0], altura_orig=img.size[1],
                            luminancia=round(lum, 2)))
        # no controle de escala só as fotos mudam: a IA é a mesma do canal nat
        out.append({**out[0], "condicao": "red"})
        return out, ""
    except Exception as e:  # noqa: BLE001
        return [], f"{r['id']}: {e}"


def preparar_dados():
    rng = random.Random(config.SEMENTE)
    # --- fotos: pares nat / natWA já baixados -------------------------------------------------
    pares = defaultdict(list)
    for nat in sorted(VISION.glob("D*/images/nat/*.jpg")):
        wa = nat.parent.parent / "natWA" / nat.name.replace("_I_nat_", "_I_natWA_")
        if wa.exists():
            pares[nat.parts[-4]].append((nat, wa))
    aparelhos = sorted(pares)
    if len(aparelhos) < sum(DIV_APARELHOS):
        sys.exit(f"Só {len(aparelhos)} aparelhos com pares nat/natWA. Rode scripts/baixar_vision.py")
    rng.shuffle(aparelhos)
    n1, n2, _ = DIV_APARELHOS
    part_ap = {a: ("treino" if i < n1 else "validacao" if i < n1 + n2 else "teste")
               for i, a in enumerate(aparelhos)}
    fotos = [dict(id=nat.stem, aparelho=ap, particao=part_ap[ap], nat=str(nat), wa=str(wa))
             for ap in sorted(pares) for nat, wa in pares[ap]]

    # --- medidas dos canais reais (qualidade e tamanho) -------------------------------------------
    with ProcessPoolExecutor() as ex:
        med = {p: (q, w, h) for p, q, w, h, e in ex.map(medir_foto, [f["nat"] for f in fotos] +
                                                         [f["wa"] for f in fotos], chunksize=8) if not e}
    q_nat_part = defaultdict(list)
    for f in fotos:
        if med.get(f["nat"], (None,))[0]:
            q_nat_part[f["particao"]].append(med[f["nat"]][0])
    q_wa = [med[f["wa"]][0] for f in fotos if med.get(f["wa"], (None,))[0]]
    lado_wa = [max(med[f["wa"]][1:]) for f in fotos if f["wa"] in med]
    lado_nat = [max(med[f["nat"]][1:]) for f in fotos if f["nat"] in med]
    Q_WA, LADO_WA = int(statistics.median(q_wa)), int(statistics.median(lado_wa))
    print(f"Fotos: {len(fotos)} pares de {len(aparelhos)} aparelhos "
          f"({Counter(part_ap.values())})")
    print(f"  nat: qualidade estimada {Counter(sum(q_nat_part.values(), [])).most_common(6)}; "
          f"lado maior mediano {statistics.median(lado_nat):.0f} px")
    print(f"  WhatsApp real: qualidade {Counter(q_wa).most_common(4)}; lado maior {Counter(lado_wa).most_common(4)}")
    print(f"  -> IA no canal wa: lado maior {LADO_WA} px, JPEG Q{Q_WA}")

    # --- imagens de IA: cenas do RAISE disjuntas entre partições ---------------------------------
    excl = {r["id_cena"] for r in preparar.ler_csv(config.EXCLUSOES)} if config.EXCLUSOES.exists() else set()
    disponiveis = {g: {p.stem.lower(): p for p in (SYNTH / g).iterdir()
                       if p.suffix.lower() in preparar.EXTENSOES and isinstance(preparar.info_imagem(p), tuple)}
                   for g in CONHECIDOS + RESERVADOS}
    cenas = sorted(set.intersection(*[set(d) for d in disponiveis.values()]) - excl)
    rng.shuffle(cenas)
    a, b = int(len(cenas) * 0.6), int(len(cenas) * 0.8)
    cenas_part = {"treino": cenas[:a], "validacao": cenas[a:b], "teste": cenas[b:]}
    n_fotos = Counter(f["particao"] for f in fotos)
    ias = []
    for part, lista in cenas_part.items():
        # Uma imagem de IA por foto. Se houver mais fotos que cenas, a cena volta com outro gerador
        # (i e i + len(lista) caem em geradores diferentes); cenas nunca cruzam partições e o
        # bootstrap reamostra por cena, então as imagens da mesma cena ficam juntas.
        n = n_fotos[part]
        if n > len(lista) * (len(RESERVADOS) if part == "teste" else len(CONHECIDOS)):
            sys.exit(f"Cenas insuficientes em {part}: {len(lista)} para {n} fotos")
        for i in range(n):
            c, g = lista[i % len(lista)], CONHECIDOS[i % len(CONHECIDOS)]
            ias.append(dict(id=f"{c}_{g}", cena=c, gerador=g, cenario="principal", particao=part,
                            arquivo=str(disponiveis[g][c])))
        if part == "teste":
            for i in range(n):
                c, g = lista[i % len(lista)], RESERVADOS[i % len(RESERVADOS)]
                ias.append(dict(id=f"{c}_{g}", cena=c, gerador=g, cenario="externo", particao=part,
                                arquivo=str(disponiveis[g][c])))
    repetidas = [k for k, v in Counter(r["id"] for r in ias).items() if v > 1]
    if repetidas:  # acontece se len(cenas da partição) e o número de geradores não forem coprimos
        sys.exit(f"Imagens de IA repetidas: {repetidas[:5]}")
    print(f"IA: {len(ias)} imagens ({Counter((r['particao'], r['cenario']) for r in ias)})")

    # --- processamento -----------------------------------------------------------------------------
    tarefas_ia = [(r, rng.choice(q_nat_part[r["particao"]]), LADO_WA, Q_WA) for r in ias]
    linhas, erros = [], []
    with ProcessPoolExecutor() as ex:
        for n, (out, e) in enumerate(ex.map(processar_foto, fotos, chunksize=4), 1):
            linhas += out
            erros += [e] if e else []
            if n % 200 == 0 or n == len(fotos):
                print(f"  fotos {n}/{len(fotos)} ({len(erros)} erros)", flush=True)
        for n, (out, e) in enumerate(ex.map(processar_ia, tarefas_ia, chunksize=4), 1):
            linhas += out
            erros += [e] if e else []
            if n % 200 == 0 or n == len(tarefas_ia):
                print(f"  IA {n}/{len(tarefas_ia)} ({len(erros)} erros)", flush=True)
    for e in erros[:20]:
        print("  ERRO", e)
    preparar.escrever_csv(CSV_BASE, CAMPOS, linhas)
    PARAMS.parent.mkdir(parents=True, exist_ok=True)
    PARAMS.write_text(json.dumps(dict(
        aparelhos={p: sorted(a for a, x in part_ap.items() if x == p) for p in ("treino", "validacao", "teste")},
        conhecidos=CONHECIDOS, reservados=RESERVADOS, qualidade_wa=Q_WA, lado_wa=LADO_WA,
        qualidade_nat_por_particao={k: Counter(v).most_common() for k, v in q_nat_part.items()},
        n_linhas=len(linhas), erros=erros), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(linhas)} recortes em {preparar.rel(CSV_BASE)}; {len(erros)} erros")
    luminancia(linhas)


def luminancia(linhas):
    print("\nLuminância média dos recortes (0–255):")
    g = defaultdict(list)
    for r in linhas:
        g[(r["condicao"], r["classe"])].append(float(r["luminancia"]))
    for k, v in sorted(g.items()):
        print(f"  {k[0]:4s} {k[1]:5s} {np.mean(v):6.1f} ± {np.std(v):5.1f}  (n={len(v)})")


# =============================================================================
# Experimentos
# =============================================================================
def _modulos():
    import avaliar
    import experimento
    experimento.CONDICOES = list(CONDS)
    avaliar.CONDICOES = list(CONDS)
    avaliar.ROTULO_COND.update(nat="Celular (nativa)", wa="WhatsApp real", red=f"Foto reduzida a {LADO_RED} px")
    return experimento, avaliar


def rodar():
    experimento, avaliar = _modulos()
    base = preparar.ler_csv(CSV_BASE)
    for treino, usar in TREINOS.items():
        linhas = []
        for r in base:
            linhas.append(r)
            if r["particao"] in ("treino", "validacao") and r["condicao"] in usar:
                linhas.append({**r, "condicao": "ref", "id_imagem": f"{r['id_imagem']}@{r['condicao']}"})
        tmp = config.DATA / f"derivados_celular_{treino}.csv"
        preparar.escrever_csv(tmp, CAMPOS, linhas)
        saida = RES / f"celular_treino_{treino}"
        print(f"\n===== Treino {treino} -> {preparar.rel(saida)}")
        experimento.executar(derivados_csv=tmp, saida=saida, cond_treino="ref", metodos=METODOS)
        (saida / "LEIA.txt").write_text(f"Treino e validação nos canais {', '.join(usar)}; teste em "
                                        f"{', '.join(CONDS)} (execucao.json diz 'ref' por construção).\n",
                                        encoding="utf-8")
        avaliar.avaliar(saida, derivados_csv=tmp, figuras=False)
    roteamento(avaliar)
    abstencao(avaliar)
    resumo()


def detector_canal(linhas_base) -> dict[tuple[str, str], str]:
    """Canal previsto a partir do arquivo: WhatsApp se a qualidade estimada for baixa (≤ limiar)
    e o lado maior ≤ ~1600 px. Limiar = ponto médio entre as medianas de nat e wa no treino."""
    tr = [r for r in linhas_base if r["particao"] == "treino" and r["classe"] == "foto"]
    q = {c: statistics.median(int(r["qualidade_est"]) for r in tr if r["condicao"] == c) for c in CONDS}
    lim = (q["nat"] + q["wa"]) / 2
    lado = json.loads(PARAMS.read_text(encoding="utf-8"))["lado_wa"]
    pred = {}
    for r in linhas_base:
        wa = int(r["qualidade_est"]) <= lim and max(int(r["largura_orig"]), int(r["altura_orig"])) <= lado * 1.05
        pred[(r["id_imagem"], r["condicao"])] = "wa" if wa else "nat"
    print(f"\nDetector de canal: WhatsApp se qualidade ≤ {lim:.1f} e lado maior ≤ {lado * 1.05:.0f} px")
    return pred


def roteamento(avaliar):
    base = preparar.ler_csv(CSV_BASE)
    pred = detector_canal(base)
    teste = [r for r in base if r["particao"] == "teste"]
    # o controle red não é um canal que o detector prevê: o acerto só conta nat e wa
    real = [r for r in teste if r["condicao"] in ("nat", "wa")]
    ok = sum(pred[(r["id_imagem"], r["condicao"])] == r["condicao"] for r in real)
    print(f"  acerto do detector no teste (nat e wa): {ok}/{len(real)}")
    por_classe = Counter((r["classe"], r["condicao"], pred[(r["id_imagem"], r["condicao"])]) for r in teste)
    for k, v in sorted(por_classe.items()):
        print(f"    {k[0]:5s} canal real {k[1]:3s} -> previsto {k[2]:3s}: {v}")
    escores = {t: avaliar.ler(RES / f"celular_treino_{t}" / "escores.csv") for t in ("nat", "wa")}
    saida = RES / "celular_roteado"
    saida.mkdir(parents=True, exist_ok=True)
    linhas = [r for t, rs in escores.items() for r in rs
              if pred[(r["id_imagem"], r["qualidade"])] == t]
    with open(saida / "escores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    (saida / "execucao.json").write_text(json.dumps(dict(
        modo="roteado: cada imagem de teste pontuada pelo especialista do canal previsto",
        acerto_detector_nat_wa=f"{ok}/{len(real)}"), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n===== Roteado (especialista do canal previsto) -> {preparar.rel(saida)}")
    avaliar.avaliar(saida, derivados_csv=CSV_BASE, figuras=False)


def abstencao(avaliar, coberturas=(1.0, 0.9, 0.8, 0.7)):
    """Rejeita as imagens com |d| abaixo de um limiar escolhido na validação para cada cobertura."""
    out = ["| Treino | Método | Cenário | Cobertura alvo | Cobertura no teste | Acurácia bal. coberta |",
           "|---|---|---|---|---|---|"]
    for t in ("nat", "wa"):
        pasta = RES / f"celular_treino_{t}"
        K = json.loads((pasta / "execucao.json").read_text(encoding="utf-8"))["K_escolhido"]
        val = avaliar.ler(pasta / "validacao.csv")
        tes = [r for r in avaliar.ler(pasta / "escores.csv") if r["qualidade"] == t]
        for m in ("A", "C"):
            mv = np.abs([float(r["margem"]) for r in val if r["metodo"] == m and int(r["ordem"]) == K[m]])
            for cob in coberturas:
                tau = 0.0 if cob >= 1 else float(np.quantile(mv, 1 - cob))
                for cen in ("principal", "externo"):
                    sub = [r for r in tes if r["metodo"] == m and r["cenario"] == cen]
                    cob_ = [r for r in sub if abs(float(r["margem"])) >= tau]
                    ab = avaliar.bal(**avaliar.contagens(cob_)) if cob_ else float("nan")
                    out.append(f"| {t} | {m} | {avaliar.ROTULO_CEN[cen]} | {cob:.0%} | "
                               f"{len(cob_) / max(len(sub), 1):.0%} | {ab:.3f} |")
    txt = "\n### Abstenção (limiar de |d| escolhido na validação)\n\n" + "\n".join(out) + "\n"
    print(txt)
    (RES / "celular_abstencao.md").write_text(txt, encoding="utf-8")


def resumo():
    """Tabela compacta (acurácia balanceada e IC 95%) de todas as execuções -> celular_resumo.md."""
    import avaliar
    params = json.loads(PARAMS.read_text(encoding="utf-8"))
    execs = [(f"treino {t}", RES / f"celular_treino_{t}") for t in TREINOS] + [("roteado", RES / "celular_roteado")]
    cab = [(cen, c) for cen in ("principal", "externo") for c in CONDS]
    out = ["# Experimento com fotos de celular (VISION) — resumo", "",
           f"Aparelhos de teste (nunca vistos no treino): {', '.join(params['aparelhos']['teste'])}.",
           f"WhatsApp real medido no VISION: lado maior {params['lado_wa']} px, JPEG Q{params['qualidade_wa']}.",
           f"Controle de escala `red`: foto nativa reduzida a {LADO_RED} px e regravada na qualidade do aparelho.",
           "", "Acurácia balanceada no teste (IC 95% por bootstrap de cena). Conhecidos = "
           + ", ".join(params["conhecidos"]) + "; reservados = " + ", ".join(params["reservados"]) + ".", "",
           "| Execução | Método | " + " | ".join(f"{avaliar.ROTULO_CEN[cen].split()[0]} · {c}" for cen, c in cab) + " |",
           "|---|---|" + "---|" * len(cab)]
    for nome, pasta in execs:
        if not (pasta / "metricas.csv").exists():
            continue
        met = {(r["cenario"], r["qualidade"], r["metodo"]): r for r in avaliar.ler(pasta / "metricas.csv")}
        for m in ("A", "C", "D"):
            cel = []
            for cen, c in cab:
                r = met.get((cen, c, m))
                cel.append(f"{float(r['acuracia_balanceada']):.3f} ({float(r['ic95_inf']):.2f}–{float(r['ic95_sup']):.2f})"
                           if r else "—")
            out.append(f"| {nome} | {m} | " + " | ".join(cel) + " |")
    ab = RES / "celular_abstencao.md"
    if ab.exists():
        out += ["", ab.read_text(encoding="utf-8")]
    out += ["", "Detalhes por fonte (aparelho / gerador): `erros_por_fonte.csv` e `metricas.md` em cada pasta.",
            "", "Dados das fotos: VISION (Shullani et al., 2017, EURASIP J. on Information Security, "
            "doi:10.1186/s13635-017-0067-2), licença CC BY-SA 4.0."]
    (RES / "celular_resumo.md").write_text("\n".join(out) + "\n", encoding="utf-8")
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
        _modulos()
        resumo()


if __name__ == "__main__":
    main()
