#!/usr/bin/env python3
"""Baixa os arquivos NEF (RAW) do RAISE-1k.

Por padrão baixa só as fotos listadas no manifesto (as cenas sorteadas pelo
preparar.py), não as 1.000. Downloads interrompidos são retomados.

Exemplos:
    python scripts/baixar_raise.py                       # fotos do manifesto
    python scripts/baixar_raise.py --particoes piloto    # só as 20 do piloto
    python scripts/baixar_raise.py --todos               # as 1.000 (~15 GB)
    python scripts/baixar_raise.py --ids r000da54ft r001d260dt
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402

CABECALHOS_TIFF = (b"II*\x00", b"MM\x00*")   # NEF é um TIFF


def ler_csv_raise(caminho: Path) -> dict[str, str]:
    with open(caminho, newline="", encoding="utf-8-sig") as f:
        return {r["File"].strip(): r["NEF"].strip() for r in csv.DictReader(f) if r.get("NEF")}


def ids_do_manifesto(particoes: list[str] | None) -> list[str]:
    if not config.MANIFESTO.exists():
        sys.exit(f"Manifesto não encontrado em {config.MANIFESTO}. Rode antes: python src/preparar.py sortear")
    with open(config.MANIFESTO, newline="", encoding="utf-8") as f:
        linhas = [r for r in csv.DictReader(f) if r["classe"] == "foto"]
    if particoes:
        linhas = [r for r in linhas if r["particao"] in particoes]
    return [r["id_cena"] for r in linhas]


def nef_valido(p: Path) -> bool:
    try:
        with open(p, "rb") as f:
            return p.stat().st_size > 1_000_000 and f.read(4) in CABECALHOS_TIFF
    except OSError:
        return False


def baixar(id_: str, url: str, destino: Path, tentativas: int = 4) -> tuple[str, str]:
    final = destino / f"{id_}.NEF"
    if nef_valido(final):
        return id_, "já existe"
    parcial = final.with_suffix(".NEF.part")
    for t in range(1, tentativas + 1):
        try:
            inicio = parcial.stat().st_size if parcial.exists() else 0
            req = urllib.request.Request(url, headers={"User-Agent": "ppm-image-forensics"})
            if inicio:
                req.add_header("Range", f"bytes={inicio}-")
            with urllib.request.urlopen(req, timeout=60) as r:
                modo = "ab" if inicio and r.status == 206 else "wb"
                with open(parcial, modo) as f:
                    while bloco := r.read(1 << 20):
                        f.write(bloco)
            parcial.replace(final)
            if not nef_valido(final):
                final.replace(parcial.with_suffix(".invalido"))
                return id_, "ERRO: arquivo baixado não parece um NEF"
            return id_, "ok"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if t == tentativas:
                return id_, f"ERRO: {e}"
            time.sleep(2 * t)
    return id_, "ERRO"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=config.RAISE_CSV)
    ap.add_argument("--destino", type=Path, default=config.RAISE_NEF)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--todos", action="store_true", help="baixa as 1.000 imagens")
    g.add_argument("--ids", nargs="+", help="IDs específicos (coluna File do CSV)")
    ap.add_argument("--particoes", nargs="+", help="só estas partições do manifesto (ex.: piloto teste)")
    ap.add_argument("--paralelo", type=int, default=4)
    a = ap.parse_args()

    urls = ler_csv_raise(a.csv)
    ids = list(urls) if a.todos else (a.ids or ids_do_manifesto(a.particoes))
    faltando = [i for i in ids if i not in urls]
    if faltando:
        sys.exit(f"IDs fora do CSV: {faltando[:5]}...")
    a.destino.mkdir(parents=True, exist_ok=True)
    print(f"{len(ids)} arquivos NEF -> {a.destino}")

    erros = []
    with ThreadPoolExecutor(a.paralelo) as ex:
        futs = [ex.submit(baixar, i, urls[i], a.destino) for i in ids]
        for n, fut in enumerate(as_completed(futs), 1):
            id_, st = fut.result()
            print(f"[{n:4d}/{len(ids)}] {id_}: {st}", flush=True)
            if st.startswith("ERRO"):
                erros.append(id_)
    if erros:
        print(f"\n{len(erros)} falharam; rode de novo para tentar outra vez: {' '.join(erros)}")
        sys.exit(1)
    print("\nConcluído.")


if __name__ == "__main__":
    main()
