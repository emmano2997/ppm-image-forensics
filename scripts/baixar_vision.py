#!/usr/bin/env python3
"""Baixa uma amostra do VISION (Shullani et al., 2017): fotos de 35 celulares, na versão
nativa (nat) e na versão compartilhada pelo WhatsApp (natWA, mesma foto).

    python scripts/baixar_vision.py                 # 40 fotos por aparelho (nat + natWA)
    python scripts/baixar_vision.py --por-aparelho 80

A lista oficial (VISION_files.txt) é baixada de lesc.dinfo.unifi.it/VISION. O sorteio usa a
semente do projeto e é o mesmo para nat e natWA (pares). Downloads interrompidos são refeitos.
Licença do VISION: CC BY-SA 4.0 (cite o artigo; veja data/raw/vision/README.txt).
"""
from __future__ import annotations

import argparse
import random
import re
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402

BASE = "https://lesc.dinfo.unifi.it/VISION/"
DESTINO = config.DATA / "raw" / "vision"
PADRAO = re.compile(r"/dataset/(D\d\d)_([^/]+)/images/nat/(D\d\d_I_nat_(\d+)\.jpg)$")


def lista(destino: Path) -> list[str]:
    p = destino / "VISION_files.txt"
    if not p.exists():
        destino.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE + "VISION_files.txt", p)
    return p.read_text().split()


def baixar(url: str, final: Path, tentativas: int = 8) -> str:
    if final.exists() and final.stat().st_size > 10_000:
        return "já existe"
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_suffix(".part")
    for t in range(1, tentativas + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ppm-image-forensics"})
            with urllib.request.urlopen(req, timeout=90) as r, open(tmp, "wb") as f:
                while b := r.read(1 << 20):
                    f.write(b)
            with open(tmp, "rb") as f:
                if f.read(2) != b"\xff\xd8":
                    raise ValueError("não é JPEG")
            tmp.replace(final)
            return "ok"
        except Exception as e:  # noqa: BLE001
            if t == tentativas:
                return f"ERRO: {e}"
            # 429 (limite de requisições do servidor): espera bem mais antes de tentar de novo
            espera = 30 * t if "429" in str(e) else 3 * t
            time.sleep(espera)
    return "ERRO"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--por-aparelho", type=int, default=40)
    # o servidor é lento por conexão (~30 KB/s) e às vezes responde 429: 6 conexões com espera longa no 429
    ap.add_argument("--paralelo", type=int, default=6)
    ap.add_argument("--destino", type=Path, default=DESTINO)
    a = ap.parse_args()

    urls = set(lista(a.destino))
    por_ap = defaultdict(list)
    for u in urls:
        m = PADRAO.search(u)
        if m:
            wa = u.replace("/images/nat/", "/images/natWA/").replace("_I_nat_", "_I_natWA_")
            if wa in urls:
                por_ap[f"{m.group(1)}_{m.group(2)}"].append((u, wa))
    rng = random.Random(config.SEMENTE)
    sorteio = {}
    for ap_, pares in sorted(por_ap.items()):
        pares.sort()
        sorteio[ap_] = rng.sample(pares, min(a.por_aparelho, len(pares)))
    # ordem intercalada entre aparelhos (1º par de cada aparelho, depois o 2º...): se o download
    # parar no meio, a amostra continua equilibrada entre aparelhos
    tarefas = []
    for i in range(a.por_aparelho):
        for ap_ in sorted(sorteio):
            if i < len(sorteio[ap_]):
                for u in sorteio[ap_][i]:
                    tarefas.append((u, a.destino / u.split("/dataset/")[1]))
    print(f"{len(por_ap)} aparelhos, {len(tarefas)} arquivos -> {a.destino}")
    erros = []
    with ThreadPoolExecutor(a.paralelo) as ex:
        futs = {ex.submit(baixar, u, p): u for u, p in tarefas}
        for n, f in enumerate(as_completed(futs), 1):
            st = f.result()
            if st.startswith("ERRO"):
                erros.append((futs[f], st))
            if n % 100 == 0 or n == len(tarefas):
                print(f"  {n}/{len(tarefas)} ({len(erros)} erros)", flush=True)
    for u, e in erros[:20]:
        print("  ", u, e)
    sys.exit(1 if erros else 0)


if __name__ == "__main__":
    main()
