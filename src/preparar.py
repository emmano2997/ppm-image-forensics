#!/usr/bin/env python3
"""Preparação dos dados (protocolo, seções 02 e 03).

Etapas, nesta ordem:

    python src/preparar.py sortear     # manifesto.csv: cenas, partições e geradores (semente 42)
    python scripts/baixar_raise.py     # baixa só os NEF sorteados
    python src/preparar.py derivados   # recortes 256×256 (PNG) + JPEG Q95/Q85/Q70
    python src/preparar.py auditar     # checagens antes do treino + amostra visual

`sortear` só precisa do CSV do RAISE-1k e do Synthbuster descompactado.
Use `derivados --particoes piloto` para rodar só as 20 cenas do piloto.
Controle de escala: `derivados --escala-fotos reduzida` e `auditar --escala-fotos reduzida`
gravam em data/derivados_reduzida/ (fotos reduzidas ao tamanho das sintéticas da mesma cena).
Vários recortes: `derivados --recortes 4` e `auditar --recortes 4` guardam a região central de
512 × 512 (2 × 2 recortes de 256) em data/derivados_r4/ (ou data/derivados_reduzida_r4/).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import platform
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps, features

import config

RE_ID = re.compile(r"(r[0-9a-f]{8}t)", re.IGNORECASE)
EXTENSOES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
IGNORAR_NA_ASSINATURA = {"File", "NEF", "TIFF", "Date Created"}

CAMPOS_MANIFESTO = ["id_imagem", "id_cena", "classe", "fonte", "cenario", "caminho", "formato",
                    "largura", "altura", "historico_jpeg", "particao", "sha256",
                    "grupo_sequencia", "assuntos"]
CAMPOS_DERIVADOS = ["id_imagem", "id_cena", "classe", "fonte", "cenario", "particao", "condicao",
                    "caminho", "x0", "y0", "largura_orig", "altura_orig", "fator_escala"]


# =============================================================================
# Utilidades
# =============================================================================
def normalizar(nome: str) -> str:
    return re.sub(r"[\s\-_.·]", "", nome.lower())


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(config.RAIZ).as_posix()
    except ValueError:
        return Path(p).as_posix()


def ler_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def escrever_csv(p: Path, campos: list[str], linhas: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)


# =============================================================================
# 1. Descoberta dos arquivos
# =============================================================================
def ler_raise(csv_path: Path) -> dict[str, dict]:
    """id -> {dispositivo, largura, altura} a partir do CSV do RAISE-1k."""
    out = {}
    for r in ler_csv(csv_path):
        m = re.search(r"(\d+)\s*x\s*(\d+)", r.get("Image Size", ""))
        try:   # "Date Modified" do CSV guarda a data da foto, com resolução de minutos
            momento = datetime.strptime(r.get("Date Modified", "").strip(), "%m/%d/%Y %H:%M")
        except ValueError:
            momento = None
        # Assinatura: todos os metadados, menos ID, links e data de cadastro no RAISE.
        # Só existe para fotos com data de disparo (sem ela não dá para dizer que é o mesmo clique).
        com_disparo = momento and r.get("Date Shot", "").strip()
        out[r["File"].strip()] = {
            "dispositivo": r.get("Device", "").strip(),
            "largura": int(m.group(1)) if m else "",
            "altura": int(m.group(2)) if m else "",
            "momento": momento,
            "assuntos": "; ".join(sorted(k.strip().lower() for k in r.get("Keywords", "").split(";") if k.strip())),
            "assinatura": tuple(sorted((k, (v or "").strip()) for k, v in r.items()
                                       if k not in IGNORAR_NA_ASSINATURA)) if com_disparo else None,
        }
    return out


def duplicatas_raise(fotos: dict[str, dict]) -> dict[str, str]:
    """id -> id mantido. O RAISE-1k repete algumas fotos com IDs diferentes (mesmo
    NEF, metadados idênticos); de cada grupo fica o menor ID."""
    por_assinatura = defaultdict(list)
    for i in sorted(fotos):
        if fotos[i]["assinatura"]:
            por_assinatura[fotos[i]["assinatura"]].append(i)
    return {i: ids[0] for ids in por_assinatura.values() for i in ids[1:]}


def grupos_de_sequencia(fotos: dict[str, dict], ids: list[str],
                        janela_min: float = config.JANELA_SEQUENCIA_MIN) -> dict[str, str]:
    """Agrupa fotos da mesma câmera tiradas com até `janela_min` minutos de
    diferença entre fotos consecutivas (sequências / rajadas). Cada grupo vai
    inteiro para uma única partição. Fotos sem data formam grupos de um só."""
    grupo = {}
    com_data = sorted((fotos[i]["dispositivo"], fotos[i]["momento"], i) for i in ids if fotos[i]["momento"])
    anterior = None
    for disp, t, i in com_data:
        if anterior and anterior[0] == disp and (t - anterior[1]).total_seconds() <= janela_min * 60:
            grupo[i] = grupo[anterior[2]]
        else:
            grupo[i] = f"g_{i}"
        anterior = (disp, t, i)
    for i in ids:
        grupo.setdefault(i, f"g_{i}")
    return grupo


def achar_pastas_geradores(raiz: Path, desejados: list[str]) -> dict[str, Path]:
    """Procura, até 3 níveis abaixo de `raiz`, as pastas de cada gerador."""
    candidatas = [d for d in raiz.rglob("*") if d.is_dir() and len(d.relative_to(raiz).parts) <= 3]
    achadas = {}
    for g in desejados:
        nomes = {normalizar(n) for n in config.NOMES_PASTA[g]}
        hits = [d for d in candidatas if normalizar(d.name) in nomes]
        if len(hits) != 1:
            existentes = sorted({d.name for d in candidatas})
            raise SystemExit(
                f"Pasta do gerador '{g}' {'não encontrada' if not hits else 'ambígua'} em {raiz}.\n"
                f"Pastas vistas: {existentes}\nAjuste config.NOMES_PASTA.")
        achadas[g] = hits[0]
    return achadas


def mapa_prompts(raiz: Path) -> dict[str, str]:
    """Plano B: se um arquivo não tem o ID do RAISE no nome, tenta achar a
    relação nome_do_arquivo -> id no prompts.csv (qualquer coluna)."""
    mapa = {}
    for p in raiz.rglob("prompts.csv"):
        for r in ler_csv(p):
            ids = [RE_ID.search(v).group(1).lower() for v in r.values() if v and RE_ID.search(v)]
            if not ids:
                continue
            for v in r.values():
                if v and Path(v).suffix.lower() in EXTENSOES:
                    mapa[Path(v).stem.lower()] = ids[0]
    return mapa


def indexar_gerador(pasta: Path, prompts: dict[str, str]) -> tuple[dict[str, Path], list[str]]:
    """id_cena -> arquivo, e lista de arquivos sem correspondência."""
    idx, sem_id = {}, []
    for f in sorted(pasta.rglob("*")):
        if f.suffix.lower() not in EXTENSOES:
            continue
        m = RE_ID.search(f.stem)
        id_ = m.group(1).lower() if m else prompts.get(f.stem.lower())
        if id_ is None:
            sem_id.append(f.name)
        elif id_ in idx:
            sem_id.append(f"{f.name} (ID repetido {id_})")
        else:
            idx[id_] = f
    return idx, sem_id


def info_imagem(p: Path) -> tuple[str, int, int] | str:
    """(formato, largura, altura) lendo só o cabeçalho, ou a mensagem de erro."""
    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            w, h = im.size
            if im.getexif().get(0x0112, 1) in (5, 6, 7, 8):   # rotação de 90°
                w, h = h, w
            return im.format, w, h
    except Exception as e:  # noqa: BLE001
        return f"ilegível: {e.__class__.__name__}"


# =============================================================================
# 2. Sorteio (manifesto)
# =============================================================================
def sortear(raise_csv=config.RAISE_CSV, synth=config.SYNTHBUSTER, manifesto=config.MANIFESTO,
            exclusoes=config.EXCLUSOES, n_piloto=config.N_PILOTO, particoes=None, semente=config.SEMENTE):
    particoes = particoes or dict(config.PARTICOES)
    fotos = ler_raise(raise_csv)
    geradores = config.GERADORES_CONHECIDOS + [config.GERADOR_RESERVADO]
    pastas = achar_pastas_geradores(synth, geradores)
    prompts = mapa_prompts(synth)

    indices, info = {}, {}
    for g, pasta in pastas.items():
        idx, sem_id = indexar_gerador(pasta, prompts)
        indices[g] = idx
        print(f"{g:15s} {rel(pasta)}: {len(idx)} imagens com ID do RAISE"
              + (f", {len(sem_id)} sem correspondência (ex.: {sem_id[:3]})" if sem_id else ""))

    duplicata_de = duplicatas_raise(fotos)
    excl = []
    elegiveis = []
    for id_ in sorted(fotos):
        motivo = None
        if id_ in duplicata_de:
            excl.append({"id_cena": id_, "motivo": f"duplicata de {duplicata_de[id_]} no RAISE-1k (metadados idênticos)"})
            continue
        for g in geradores:
            f = indices[g].get(id_)
            if f is None:
                motivo = f"sem imagem de {g}"
                break
            res = info_imagem(f)
            if isinstance(res, str):
                motivo = f"{g}: {res}"
                break
            if min(res[1], res[2]) < config.LADO_MINIMO:
                motivo = f"{g}: {res[1]}x{res[2]} menor que {config.LADO_MINIMO}"
                break
            info[(g, id_)] = res
        if motivo:
            excl.append({"id_cena": id_, "motivo": motivo})
        else:
            elegiveis.append(id_)

    necessario = n_piloto + sum(particoes.values())
    print(f"\nCenas elegíveis: {len(elegiveis)} de {len(fotos)} (necessárias: {necessario}); "
          f"{len(duplicata_de)} duplicatas do RAISE excluídas")
    if len(elegiveis) < necessario:
        raise SystemExit("Cenas elegíveis insuficientes. Veja " + rel(exclusoes))

    # Sorteio por grupo de sequência: fotos quase idênticas da mesma rajada
    # nunca ficam em partições diferentes.
    grupo = grupos_de_sequencia(fotos, elegiveis)
    membros = defaultdict(list)
    for id_ in elegiveis:
        membros[grupo[id_]].append(id_)
    multiplos = {g: m for g, m in membros.items() if len(m) > 1}
    print(f"Grupos de sequência com mais de uma foto: {len(multiplos)} "
          f"({sum(map(len, multiplos.values()))} fotos)")

    rng = np.random.default_rng(semente)
    nomes_grupos = sorted(membros)
    ordem = [nomes_grupos[i] for i in rng.permutation(len(nomes_grupos))]
    usados, blocos = set(), {}
    for nome, n in [("piloto", n_piloto), *particoes.items()]:
        bloco = []
        for g in ordem:
            if g not in usados and len(bloco) + len(membros[g]) <= n:
                bloco += membros[g]
                usados.add(g)
            if len(bloco) == n:
                break
        if len(bloco) < n:
            raise SystemExit(f"Não foi possível completar a partição {nome} respeitando os grupos de sequência.")
        blocos[nome] = sorted(bloco)

    linhas = []
    for part, cenas in blocos.items():
        # Sorteio balanceado: metade das cenas com cada gerador conhecido.
        k = len(config.GERADORES_CONHECIDOS)
        rotulos = [config.GERADORES_CONHECIDOS[i % k] for i in range(len(cenas))]
        rotulos = [rotulos[i] for i in rng.permutation(len(cenas))]
        for id_, g in zip(cenas, rotulos):
            fo = fotos[id_]
            nef = config.RAISE_NEF / f"{id_}.NEF"
            linhas.append(dict(id_imagem=f"{id_}_foto", id_cena=id_, classe="foto",
                               fonte=fo["dispositivo"], cenario="principal", caminho=rel(nef),
                               formato="NEF", largura=fo["largura"], altura=fo["altura"],
                               historico_jpeg="nenhum (RAW)", particao=part, sha256="",
                               grupo_sequencia=grupo[id_], assuntos=fo["assuntos"]))
            gerados = [(g, "principal")]
            if part in ("teste", "piloto"):
                gerados.append((config.GERADOR_RESERVADO, "externo"))
            for gg, cen in gerados:
                f = indices[gg][id_]
                fmt, w, h = info[(gg, id_)]
                linhas.append(dict(id_imagem=f"{id_}_{gg}", id_cena=id_, classe="ia", fonte=gg,
                                   cenario=cen, caminho=rel(f), formato=fmt, largura=w, altura=h,
                                   historico_jpeg="jpeg do gerador" if fmt == "JPEG" else "desconhecido",
                                   particao=part, sha256=sha256(f),
                                   grupo_sequencia=grupo[id_], assuntos=fo["assuntos"]))

    escrever_csv(manifesto, CAMPOS_MANIFESTO, linhas)
    escrever_csv(exclusoes, ["id_cena", "motivo"], excl)
    resumo = Counter((r["particao"], r["classe"], r["fonte"] if r["classe"] == "ia" else "") for r in linhas)
    for (p, c, f), n in sorted(resumo.items()):
        print(f"  {p:10s} {c:5s} {f:15s} {n}")
    print(f"\nManifesto: {rel(manifesto)} ({len(linhas)} linhas). Exclusões: {len(excl)}.")
    return linhas


# =============================================================================
# 3. Derivados: referência sRGB 8 bits, recorte central, JPEG
# =============================================================================
def revelar_raw(p: Path) -> Image.Image:
    import rawpy
    with rawpy.imread(str(p)) as raw:
        rgb = raw.postprocess(output_color=rawpy.ColorSpace.sRGB, **config.RAW_PARAMS)
    return Image.fromarray(rgb, "RGB")


def abrir_sintetica(p: Path) -> Image.Image:
    """Aplica orientação EXIF, converte o perfil ICC para sRGB e devolve RGB 8 bits."""
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im)
        icc = im.info.get("icc_profile")
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            fundo = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(fundo, im)
        im = im.convert("RGB")
        if icc:
            try:
                origem = ImageCms.ImageCmsProfile(io.BytesIO(icc))
                im = ImageCms.profileToProfile(im, origem, ImageCms.createProfile("sRGB"), outputMode="RGB")
            except ImageCms.PyCMSError:
                pass   # perfil inválido: mantém os valores como sRGB
        return im.copy()


def recorte_central(im: Image.Image, lado: int = config.RECORTE):
    w, h = im.size
    if min(w, h) < lado:
        raise ValueError(f"imagem {w}x{h} menor que {lado}")
    x0, y0 = (w - lado) // 2, (h - lado) // 2
    return im.crop((x0, y0, x0 + lado, y0 + lado)), x0, y0


def reduzir(im: Image.Image, lado_menor: int) -> tuple[Image.Image, float]:
    """Reduz (LANCZOS) até o lado menor valer `lado_menor`; nunca amplia. Devolve (imagem, fator)."""
    fator = min(im.size) / lado_menor
    if fator <= 1:
        return im, 1.0
    novo = (round(im.size[0] / fator), round(im.size[1] / fator))
    return im.resize(novo, Image.Resampling.LANCZOS), fator


def processar(linha: dict, saida: Path, lado_alvo: int | None = None,
              lado: int = config.RECORTE) -> tuple[list[dict], str, str]:
    """Gera referência + JPEGs de uma imagem. Com `lado_alvo`, reduz a imagem antes do
    recorte (controle de escala). `lado` é o lado da região central (256, ou 512 com 4
    recortes). Devolve (linhas, sha256, erro)."""
    src = config.RAIZ / linha["caminho"]
    if not src.exists():
        return [], "", f"arquivo ausente: {linha['caminho']}"
    try:
        im = revelar_raw(src) if linha["formato"] == "NEF" else abrir_sintetica(src)
        im, fator = reduzir(im, lado_alvo) if lado_alvo else (im, 1.0)
        rec, x0, y0 = recorte_central(im, lado)
    except Exception as e:  # noqa: BLE001
        return [], "", f"{e.__class__.__name__}: {e}"

    # x0, y0, largura_orig e altura_orig referem-se à imagem recortada (já reduzida, se for o caso)
    base = dict(id_imagem=linha["id_imagem"], id_cena=linha["id_cena"], classe=linha["classe"],
                fonte=linha["fonte"], cenario=linha["cenario"], particao=linha["particao"],
                x0=x0, y0=y0, largura_orig=im.size[0], altura_orig=im.size[1],
                fator_escala=round(fator, 4))
    out = []
    ref = saida / "ref" / f"{linha['id_imagem']}.png"
    ref.parent.mkdir(parents=True, exist_ok=True)
    rec.save(ref, "PNG")
    out.append({**base, "condicao": "ref", "caminho": rel(ref)})
    for q in config.QUALIDADES_JPEG:
        j = saida / f"q{q}" / f"{linha['id_imagem']}.jpg"
        j.parent.mkdir(parents=True, exist_ok=True)
        rec.save(j, "JPEG", quality=q, subsampling=config.SUBAMOSTRAGEM_JPEG, optimize=False)
        with Image.open(j) as chk:                          # reabre para validar
            if chk.size != (lado, lado) or chk.mode != "RGB":
                return [], "", f"JPEG Q{q} inválido: {chk.size} {chk.mode}"
        out.append({**base, "condicao": f"q{q}", "caminho": rel(j)})
    return out, sha256(src), ""


def _processar_tupla(args):
    return processar(*args)


def derivados(manifesto=config.MANIFESTO, saida=None, derivados_csv=None,
              particoes=None, trabalhadores=None, escala="nativa", recortes=1):
    pasta_padrao, csv_padrao = config.caminhos_derivados(escala, recortes)
    lado = config.lado_regiao(recortes)
    saida, derivados_csv = saida or pasta_padrao, derivados_csv or csv_padrao
    linhas = ler_csv(manifesto)
    alvo = [r for r in linhas if not particoes or r["particao"] in particoes]
    print(f"Processando {len(alvo)} imagens -> {rel(saida)} (fotos em escala {escala}; "
          f"região {lado}×{lado}, {recortes} recorte(s))")

    # Escala reduzida: lado menor da imagem sintética da mesma cena (gerador conhecido).
    lado_sintetica = {r["id_cena"]: min(int(r["largura"]), int(r["altura"])) for r in linhas
                      if r["classe"] == "ia" and r["cenario"] == "principal"} if escala == "reduzida" else {}
    tarefas = [(r, saida, lado_sintetica.get(r["id_cena"]) if r["classe"] == "foto" else None, lado)
               for r in alvo]

    # Reaproveita derivados de rodadas anteriores, menos os de imagens que saíram do manifesto.
    no_manifesto = {r["id_imagem"] for r in linhas}
    anteriores = {(r["id_imagem"], r["condicao"]): r for r in ler_csv(derivados_csv)
                  if r["id_imagem"] in no_manifesto} if derivados_csv.exists() else {}
    novos, erros = {}, []
    # Com 1 trabalhador roda no próprio processo: no Windows (spawn) os processos filhos
    # reimportam config e perderiam monkeypatches/estado do processo principal.
    with (contextlib.nullcontext(None) if trabalhadores == 1 else ProcessPoolExecutor(trabalhadores)) as ex:
        resultados = map(_processar_tupla, tarefas) if ex is None else ex.map(_processar_tupla, tarefas, chunksize=2)
        for n, (linha, (out, sha, erro)) in enumerate(zip(alvo, resultados), 1):
            if erro:
                erros.append((linha["id_imagem"], erro))
            else:
                if linha["classe"] == "foto":
                    linha["sha256"] = sha
                for o in out:
                    novos[(o["id_imagem"], o["condicao"])] = o
            if n % 20 == 0 or n == len(alvo):
                print(f"  {n}/{len(alvo)} ({len(erros)} erros)", flush=True)

    anteriores.update(novos)
    escrever_csv(derivados_csv, CAMPOS_DERIVADOS, list(anteriores.values()))
    escrever_csv(manifesto, CAMPOS_MANIFESTO, linhas)        # grava o SHA-256 das fotos

    try:
        import rawpy
        versoes_raw = dict(rawpy=rawpy.__version__, libraw=".".join(map(str, rawpy.libraw_version)))
    except ImportError:
        versoes_raw = dict(rawpy="não instalado")
    params = dict(**versoes_raw,
                  pillow=Image.__version__, libjpeg=features.version("jpg"),
                  numpy=np.__version__, python=platform.python_version(),
                  revelacao={**config.RAW_PARAMS, "output_color": "sRGB"},
                  jpeg=dict(qualidades=config.QUALIDADES_JPEG, subamostragem="4:2:0", optimize=False),
                  recorte=dict(lado=config.RECORTE, regra="central, (w-256)//2, (h-256)//2") if recortes == 1 else
                  dict(lado=config.RECORTE, recortes=recortes, regiao=lado,
                       regra=f"região central {lado}×{lado}, (w-{lado})//2, (h-{lado})//2, dividida em "
                             f"{recortes} recortes {config.RECORTE}×{config.RECORTE} não sobrepostos"),
                  escala_fotos=escala if escala == "nativa" else
                  f"{escala}: LANCZOS até o lado menor da imagem sintética da mesma cena, antes do recorte")
    (saida / "parametros.json").parent.mkdir(parents=True, exist_ok=True)
    (saida / "parametros.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")

    for i, e in erros:
        print(f"  ERRO {i}: {e}")
    print(f"\n{len(novos)} derivados gravados em {rel(derivados_csv)}; {len(erros)} imagens com erro.")
    return erros


# =============================================================================
# 4. Auditoria
# =============================================================================
def auditar(manifesto=config.MANIFESTO, derivados_csv=None, relatorio=None,
            amostra_visual=True, escala="nativa", recortes=1):
    import simbolos
    sufixo = config.sufixo(escala, recortes)
    derivados_csv = derivados_csv or config.caminhos_derivados(escala, recortes)[1]
    relatorio = relatorio or config.DATA / f"auditoria{sufixo}.txt"
    linhas = ler_csv(manifesto)
    msgs, problemas = [], 0

    def ok(cond, txt):
        nonlocal problemas
        problemas += not cond
        msgs.append(("OK   " if cond else "FALHA") + " " + txt)

    part_por_cena = defaultdict(set)
    for r in linhas:
        part_por_cena[r["id_cena"]].add(r["particao"])
    vaz = [c for c, ps in part_por_cena.items() if len(ps) > 1]
    ok(not vaz, f"nenhuma cena em duas partições ({len(vaz)} violações: {vaz[:5]})")

    part_por_grupo = defaultdict(set)
    for r in linhas:
        if r.get("grupo_sequencia"):
            part_por_grupo[r["grupo_sequencia"]].add(r["particao"])
    gvaz = [g for g, ps in part_por_grupo.items() if len(ps) > 1]
    ok(not gvaz, f"nenhuma sequência de fotos dividida entre partições ({len(gvaz)} violações)")
    n_seq = Counter(r["grupo_sequencia"] for r in linhas if r["classe"] == "foto" and r.get("grupo_sequencia"))
    msgs.append(f"      {sum(1 for n in n_seq.values() if n > 1)} grupos de sequência com mais de uma foto")

    shas = defaultdict(set)
    for r in linhas:
        if r["sha256"]:
            shas[r["sha256"]].add((r["particao"], r["id_imagem"]))
    dup = [v for v in shas.values() if len(v) > 1]
    sem_sha = sum(1 for r in linhas if not r["sha256"])
    ok(not dup, f"nenhuma duplicata exata (SHA-256) ({len(dup)} grupos)")
    msgs.append(f"      {sem_sha} originais ainda sem SHA-256 (fotos não processadas)")

    cont = Counter((r["particao"], r["classe"], r["cenario"]) for r in linhas)
    msgs.append("\nContagens (partição, classe, cenário):")
    msgs += [f"      {k[0]:10s} {k[1]:5s} {k[2]:10s} {n}" for k, n in sorted(cont.items())]
    for p, n in [("piloto", config.N_PILOTO), *config.PARTICOES.items()]:
        ok(cont[(p, "foto", "principal")] == n == cont[(p, "ia", "principal")],
           f"{p}: {n} fotos e {n} sintéticas")
    for p in ("teste", "piloto"):
        ok(cont[(p, "ia", "externo")] == cont[(p, "foto", "principal")], f"{p}: gerador reservado completo")

    msgs.append("\nFontes por partição (câmeras e geradores):")
    fontes = Counter((r["particao"], r["fonte"]) for r in linhas)
    msgs += [f"      {p:10s} {f:20s} {n}" for (p, f), n in sorted(fontes.items())]

    msgs.append("\nAssuntos por partição (% das cenas; uma cena pode ter vários):")
    cenas = {(r["particao"], r["id_cena"]): r.get("assuntos", "") for r in linhas if r["classe"] == "foto"}
    parts = [p for p in ["piloto", *config.PARTICOES] if any(k[0] == p for k in cenas)]
    todos = sorted({a for v in cenas.values() for a in v.split("; ") if a})
    msgs.append("      " + "assunto".ljust(12) + "".join(p.rjust(11) for p in parts))
    for a in todos:
        lin = []
        for p in parts:
            vs = [v for (pp, _), v in cenas.items() if pp == p]
            lin.append(f"{100 * sum(a in v.split('; ') for v in vs) / max(len(vs), 1):10.0f}%")
        msgs.append("      " + a.ljust(12) + "".join(lin))

    jpeg = Counter(r["fonte"] for r in linhas if r["classe"] == "ia" and r["formato"] == "JPEG")
    if jpeg:
        msgs.append(f"AVISO imagens sintéticas já em JPEG antes do estudo: {dict(jpeg)}. "
                    "A referência não é 'sem JPEG prévio' para essas fontes (ver Grommelt et al., 2024).")
    else:
        msgs.append("OK    nenhuma imagem sintética usada está em JPEG na origem")

    if derivados_csv.exists():
        der = ler_csv(derivados_csv)
        esperado = {(r["id_imagem"], c) for r in linhas for c in ["ref"] + [f"q{q}" for q in config.QUALIDADES_JPEG]}
        feito = {(r["id_imagem"], r["condicao"]) for r in der}
        msgs.append(f"\nDerivados: {len(feito & esperado)} de {len(esperado)}")
        herd = {r["id_imagem"]: (r["id_cena"], r["particao"]) for r in linhas}
        ok(all(herd.get(r["id_imagem"]) == (r["id_cena"], r["particao"]) for r in der),
           "todo derivado herda cena e partição do original")
        amostra = der[:: max(1, len(der) // 25)]
        n_simb = {simbolos.extrair(Image.open(config.RAIZ / r["caminho"]).convert("RGB"), rep).size
                  for r in amostra for rep in ("pixels", "residuos")}
        esperado_simb = 65_280 * recortes
        ok(n_simb <= {esperado_simb},
           f"{esperado_simb:_} símbolos por imagem ({recortes} × 65.280) (amostra de {len(amostra)}: {sorted(n_simb)})"
           .replace("_", "."))

        # Brilho: a revelação sem brilho automático tende a escurecer as fotos, e o método A
        # (pixels) poderia separar as classes só por isso (plano de melhorias, item 1).
        lum = defaultdict(list)
        for r in der:
            if r["condicao"] == "ref":
                with Image.open(config.RAIZ / r["caminho"]) as im:
                    y = float(np.asarray(im.convert("L")).mean())
                lum[(r["classe"], r["fonte"])].append(y)
                lum[(r["classe"], "(todas)")].append(y)
        msgs.append("\nLuminância média dos recortes de referência (0–255):")
        msgs += [f"      {c:5s} {f:20s} {np.mean(v):6.1f} ± {np.std(v):5.1f}  (n={len(v)})"
                 for (c, f), v in sorted(lum.items())]
        fatores = [float(r["fator_escala"]) for r in der
                   if r["classe"] == "foto" and r["condicao"] == "ref" and r.get("fator_escala")]
        if fatores:
            msgs.append(f"      fator de redução das fotos: {min(fatores):.2f} a {max(fatores):.2f} "
                        f"(mediana {np.median(fatores):.2f})")
        if amostra_visual:
            p = folha_pareamento(linhas, der, destino=config.DATA / f"amostra_pareamento{sufixo}.png")
            if p:
                msgs.append(f"\nAmostra visual do pareamento: {rel(p)} (confira a correspondência de tema)")

    texto = "\n".join(msgs) + f"\n\n{problemas} problema(s).\n"
    relatorio.write_text(texto, encoding="utf-8")
    print(texto)
    return problemas


def folha_pareamento(linhas, der, n=8, destino=None):
    """Grade com cenas lado a lado: foto | gerador conhecido | gerador reservado."""
    refs = {r["id_imagem"]: r["caminho"] for r in der if r["condicao"] == "ref"}
    por_cena = defaultdict(dict)
    for r in linhas:
        if r["id_imagem"] in refs:
            chave = "foto" if r["classe"] == "foto" else r["cenario"]
            por_cena[r["id_cena"]][chave] = refs[r["id_imagem"]]
    cenas = [c for c, d in sorted(por_cena.items()) if "foto" in d and "principal" in d][:n]
    if not cenas:
        return None
    L = config.RECORTE
    folha = Image.new("RGB", (3 * L, len(cenas) * L), "white")
    for i, c in enumerate(cenas):
        for j, k in enumerate(["foto", "principal", "externo"]):
            if k in por_cena[c]:
                im = Image.open(config.RAIZ / por_cena[c][k]).convert("RGB")
                folha.paste(recorte_central(im, L)[0], (j * L, i * L))   # região de 4 recortes: o centro
    destino = destino or config.DATA / "amostra_pareamento.png"
    folha.save(destino)
    return destino


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="etapa", required=True)
    sub.add_parser("sortear", help="cria data/manifesto.csv")
    d = sub.add_parser("derivados", help="recortes e JPEGs")
    d.add_argument("--particoes", nargs="+", help="ex.: piloto  |  treino validacao teste")
    d.add_argument("--trabalhadores", type=int, help="processos em paralelo (padrão: nº de CPUs)")
    au = sub.add_parser("auditar", help="checagens antes do treino")
    for p in (d, au):
        p.add_argument("--escala-fotos", default="nativa", choices=config.ESCALAS_FOTOS,
                       help="reduzida: controle de escala (fotos no tamanho das sintéticas)")
        p.add_argument("--recortes", type=int, default=1, choices=config.RECORTES_OPCOES,
                       help="4: região central 512×512 com 4 recortes de 256 (plano de melhorias, item 4)")
    a = ap.parse_args()

    if a.etapa == "sortear":
        sortear()
    elif a.etapa == "derivados":
        erros = derivados(particoes=a.particoes, trabalhadores=a.trabalhadores, escala=a.escala_fotos,
                          recortes=a.recortes)
        sys.exit(1 if erros else 0)
    else:
        sys.exit(1 if auditar(escala=a.escala_fotos, recortes=a.recortes) else 0)


if __name__ == "__main__":
    main()
