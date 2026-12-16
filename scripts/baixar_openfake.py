#!/usr/bin/env python3
"""Baixa uma amostra do OpenFake (Livernoche et al., 2025; CC BY-NC 4.0) e grava as imagens soltas.

    python scripts/baixar_openfake.py core --shards 0            # geradores recentes (teste OOD)
    python scripts/baixar_openfake.py reddit --shards 0 --reais  # IA e fotos "no mundo" (Reddit)
    python scripts/baixar_openfake.py reddit --shards 1 --so-reais                 # mais fotos do Reddit
    python scripts/baixar_openfake.py core-treino --shards 0 3 --so-reais --modelos pexels   # fotos Pexels
    python scripts/baixar_openfake.py core --shards 0 --so-reais --modelos docci   # fotos DOCCI

O OpenFake está no Hugging Face em parquet (~5 GB por arquivo). O script lê cada grupo de linhas
pela rede (sem guardar o parquet), mantém os bytes originais da imagem (PNG/JPEG/WebP como vieram)
e grava em data/raw/openfake/<config>/<modelo>/<row_id>.<ext>, com um índice CSV por config.
Imagens de IA sempre; fotos reais só com --reais (o `core` usa ImageNet/DOCCI como reais, que não
servem aqui: baixa resolução / outro domínio).
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import HfFileSystem  # noqa: E402
from PIL import Image  # noqa: E402

import config  # noqa: E402

REPO = "datasets/ComplexDataLab/OpenFake"
DESTINO = config.DATA / "raw" / "openfake"
ARQUIVOS = {"core": "core/test-{i:05d}-of-00013.parquet", "reddit": "reddit/test-{i:05d}-of-00005.parquet",
            "core-treino": "core/train-{i:05d}-of-00032-{i:05d}.parquet"}   # Pexels e LAION como reais
EXT = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "MPO": ".jpg"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", choices=sorted(ARQUIVOS))
    ap.add_argument("--shards", type=int, nargs="+", default=[0])
    ap.add_argument("--reais", action="store_true", help="grava também as fotos reais")
    ap.add_argument("--so-reais", action="store_true", help="grava só as fotos reais")
    ap.add_argument("--modelos", nargs="+", help="só estas fontes (coluna model), ex.: pexels docci")
    ap.add_argument("--max-por-modelo", type=int, default=0, help="0 = sem limite")
    a = ap.parse_args()

    fs = HfFileSystem()
    pasta = DESTINO / a.config
    indice = pasta / "indice.csv"
    vistos = set()
    if indice.exists():
        with open(indice, encoding="utf-8") as f:
            vistos = {r["row_id"] for r in csv.DictReader(f)}
    novo = not indice.exists()
    pasta.mkdir(parents=True, exist_ok=True)
    cont = Counter()
    with open(indice, "a", newline="", encoding="utf-8") as fi:
        w = csv.writer(fi)
        if novo:
            w.writerow(["row_id", "label", "model", "type", "formato", "largura", "altura", "arquivo", "shard"])
        for s in a.shards:
            nome = ARQUIVOS[a.config].format(i=s)
            pf = pq.ParquetFile(fs.open(f"{REPO}/{nome}", block_size=64 * 2**20))
            meta = pf.read(columns=["label", "model"]).to_pydict()
            print(f"{nome}: {pf.metadata.num_rows} linhas, {pf.num_row_groups} grupos", flush=True)
            inicio = 0
            for g in range(pf.num_row_groups):
                n = pf.metadata.row_group(g).num_rows
                rot, mod = meta["label"][inicio:inicio + n], meta["model"][inicio:inicio + n]
                inicio += n
                quer = [((l == "fake" and not a.so_reais) or (l == "real" and (a.reais or a.so_reais)))
                        and (not a.modelos or m in a.modelos)
                        and (not a.max_por_modelo or cont[(l, m)] < a.max_por_modelo)
                        for l, m in zip(rot, mod)]
                if not any(quer):
                    continue
                t = pf.read_row_group(g, columns=["image", "label", "model", "type", "row_id"]).to_pydict()
                for k, ok in enumerate(quer):
                    rid = t["row_id"][k]
                    if not ok or rid in vistos:
                        continue
                    b = t["image"][k]["bytes"]
                    try:
                        with Image.open(io.BytesIO(b)) as im:
                            fmt, (lw, lh) = im.format, im.size
                    except Exception as e:  # noqa: BLE001
                        print("  ilegível", rid, e)
                        continue
                    lab, m = t["label"][k], t["model"][k]
                    p = pasta / ("real_" + m if lab == "real" else m) / f"{rid}{EXT.get(fmt, '.bin')}"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b)
                    w.writerow([rid, lab, m, t["type"][k], fmt, lw, lh, p.relative_to(config.RAIZ).as_posix(), s])
                    vistos.add(rid)
                    cont[(lab, m)] += 1
                fi.flush()
                print(f"  grupo {g + 1}/{pf.num_row_groups}: {sum(cont.values())} imagens", flush=True)
    print(sorted(cont.items(), key=lambda kv: -kv[1]))


if __name__ == "__main__":
    main()
