#!/usr/bin/env python3
"""Simula o envio pelo WhatsApp (qualidade padrão) e mede o efeito nos métodos A, B, C e C0.

Condições novas, aplicadas à imagem INTEIRA antes do recorte central de 256 px:
    wa_redim   lado maior reduzido a 1600 px (LANCZOS), sem JPEG  -> isola o redimensionamento
    whatsapp   lado maior reduzido a 1600 px + JPEG Q75 4:2:0 + decodificação

Rodadas:
    resultados/whatsapp_treino_ref       treina na referência (como o principal), testa em
                                         ref, q95, q85, q70, wa_redim, whatsapp
    resultados/whatsapp_treino_whatsapp  treina, valida e testa em whatsapp

    python scripts/simular_whatsapp.py [--lado 1600] [--qualidade 75]

Os parâmetros (1600 px, Q75) são uma aproximação do envio padrão do WhatsApp; para
calibrar, envie algumas imagens de verdade e compare dimensões e tabelas de quantização.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from PIL import Image  # noqa: E402

import config  # noqa: E402
import preparar  # noqa: E402

PASTA = config.DATA / "derivados_whatsapp"
CSV_COMBINADO = config.DATA / "derivados_whatsapp.csv"
CONDS_WA = ["wa_redim", "whatsapp"]


def redimensionar(im: Image.Image, lado: int) -> Image.Image:
    f = max(im.size) / lado
    if f <= 1:
        return im
    return im.resize((round(im.size[0] / f), round(im.size[1] / f)), Image.Resampling.LANCZOS)


def processar(args):
    linha, lado, qualidade = args
    try:
        src = config.RAIZ / linha["caminho"]
        im = preparar.revelar_raw(src) if linha["formato"] == "NEF" else preparar.abrir_sintetica(src)
        im = redimensionar(im, lado)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=qualidade, subsampling=2, optimize=False)
        buf.seek(0)
        with Image.open(buf) as j:
            wa = j.convert("RGB")
        out = []
        for cond, img in (("wa_redim", im), ("whatsapp", wa)):
            rec, x0, y0 = preparar.recorte_central(img)
            p = PASTA / cond / f"{linha['id_imagem']}.png"      # PNG: guarda o resultado decodificado
            p.parent.mkdir(parents=True, exist_ok=True)
            rec.save(p, "PNG")
            out.append(dict(id_imagem=linha["id_imagem"], id_cena=linha["id_cena"], classe=linha["classe"],
                            fonte=linha["fonte"], cenario=linha["cenario"], particao=linha["particao"],
                            condicao=cond, caminho=preparar.rel(p), x0=x0, y0=y0,
                            largura_orig=img.size[0], altura_orig=img.size[1], fator_escala=""))
        return out, ""
    except Exception as e:  # noqa: BLE001
        return [], f"{linha['id_imagem']}: {e.__class__.__name__}: {e}"


def gerar(lado, qualidade):
    manifesto = preparar.ler_csv(config.MANIFESTO)
    alvo = [r for r in manifesto if r["particao"] in ("treino", "validacao", "teste")]
    print(f"Simulando WhatsApp (lado maior {lado} px, JPEG Q{qualidade}) em {len(alvo)} imagens")
    novas, erros = [], []
    with ProcessPoolExecutor() as ex:
        for n, (out, erro) in enumerate(ex.map(processar, [(r, lado, qualidade) for r in alvo], chunksize=2), 1):
            novas += out
            if erro:
                erros.append(erro)
            if n % 100 == 0 or n == len(alvo):
                print(f"  {n}/{len(alvo)} ({len(erros)} erros)", flush=True)
    for e in erros:
        print("  ERRO", e)
    base = preparar.ler_csv(config.DERIVADOS_CSV)
    preparar.escrever_csv(CSV_COMBINADO, preparar.CAMPOS_DERIVADOS, base + novas)
    print(f"{len(novas)} derivados novos; tabela combinada em {preparar.rel(CSV_COMBINADO)}")


def rodar():
    import avaliar
    import experimento

    experimento.CONDICOES = experimento.CONDICOES + CONDS_WA
    avaliar.CONDICOES = avaliar.CONDICOES + CONDS_WA
    avaliar.ROTULO_COND.update(wa_redim="Só redim.", whatsapp="WhatsApp")
    raiz = config.RAIZ / "resultados"

    for treino in ("ref", "whatsapp"):
        saida = raiz / f"whatsapp_treino_{treino}"
        print(f"\n===== Treino em {treino} -> {preparar.rel(saida)}")
        experimento.executar(derivados_csv=CSV_COMBINADO, saida=saida, cond_treino=treino)
        try:
            avaliar.avaliar(saida, derivados_csv=CSV_COMBINADO, figuras=(treino == "ref"))
        except Exception as e:  # noqa: BLE001  (figuras pressupõem ref/q70)
            print(f"  (figuras não geradas: {e})")
            avaliar.avaliar(saida, derivados_csv=CSV_COMBINADO, figuras=False)
        if treino == "ref":
            comparar_whatsapp(saida, avaliar)


def rodar_misto():
    """Treino e validação com as duas versões de cada imagem (ref + whatsapp); teste em todas
    as condições. Implementação: nas partições de treino e validação, as linhas whatsapp são
    rotuladas como 'ref' numa tabela à parte, e o experimento roda no modo padrão."""
    import avaliar
    import experimento

    experimento.CONDICOES = experimento.CONDICOES + CONDS_WA
    avaliar.CONDICOES = avaliar.CONDICOES + CONDS_WA
    avaliar.ROTULO_COND.update(wa_redim="Só redim.", whatsapp="WhatsApp")
    linhas = preparar.ler_csv(CSV_COMBINADO)
    misto = []
    for r in linhas:
        misto.append(r)
        if r["condicao"] == "whatsapp" and r["particao"] in ("treino", "validacao"):
            misto.append({**r, "condicao": "ref", "id_imagem": r["id_imagem"] + "_wa"})
    csv_misto = config.DATA / "derivados_misto.csv"
    preparar.escrever_csv(csv_misto, preparar.CAMPOS_DERIVADOS, misto)
    saida = config.RAIZ / "resultados" / "whatsapp_treino_misto"
    print(f"\n===== Treino misto (ref + whatsapp) -> {preparar.rel(saida)}")
    experimento.executar(derivados_csv=csv_misto, saida=saida, cond_treino="ref")
    (saida / "LEIA.txt").write_text("Treino e validação misto: cada imagem em ref e em whatsapp "
                                    "(1600 px + JPEG Q75). execucao.json diz 'ref' por construção.\n",
                                    encoding="utf-8")
    avaliar.avaliar(saida, derivados_csv=csv_misto, figuras=False)
    comparar_whatsapp(saida, avaliar)


def comparar_whatsapp(pasta, avaliar):
    """Queda da acurácia balanceada (WhatsApp − ref, só redim. − ref), pareada por cena."""
    linhas = avaliar.ler(pasta / "escores.csv")
    print("\n### Queda em relação à referência (bootstrap pareado por cena)\n")
    print("| Cenário | Método | Comparação | Diferença | IC 95% | Cruza zero? |\n|---|---|---|---|---|---|")
    for cen in ("principal", "externo"):
        sub = [r for r in linhas if r["cenario"] == cen]
        bs = avaliar.Bootstrap(sub)
        for m in ("A", "B", "C", "C0"):
            for cond in CONDS_WA:
                a = [r for r in sub if r["metodo"] == m and r["qualidade"] == cond]
                b = [r for r in sub if r["metodo"] == m and r["qualidade"] == "ref"]
                d = avaliar.bal(**avaliar.contagens(a)) - avaliar.bal(**avaliar.contagens(b))
                lo, hi = bs.diferenca((cond, m), ("ref", m))
                print(f"| {avaliar.ROTULO_CEN[cen]} | {m} | {cond}-ref | {d:+.3f} | {lo:+.3f} a {hi:+.3f} | "
                      f"{'sim' if lo <= 0 <= hi else 'não'} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lado", type=int, default=1600)
    ap.add_argument("--qualidade", type=int, default=75)
    ap.add_argument("--so-rodar", action="store_true", help="reaproveita os derivados já gerados")
    ap.add_argument("--misto", action="store_true", help="só a rodada com treino misto (ref + whatsapp)")
    a = ap.parse_args()
    if not a.so_rodar:
        gerar(a.lado, a.qualidade)
    rodar_misto() if a.misto else rodar()


if __name__ == "__main__":
    main()
