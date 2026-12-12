"""Ensaio de ponta a ponta com dados falsos: sortear -> derivados -> experimento -> avaliar.

As "fotos" têm ruído de sensor; as imagens de "IA" são suaves. O teste não mede
nada sobre imagens reais: só garante que as etapas se encaixam e que um sinal
óbvio é detectado.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config       # noqa: E402
import preparar     # noqa: E402
import experimento  # noqa: E402
import avaliar      # noqa: E402

PART = {"treino": 6, "validacao": 4, "teste": 4}
N_PILOTO = 4
PASTAS = {"sdxl": "stable-diffusion-xl", "dalle2": "dalle2", "midjourney_v5": "midjourney-v5"}


def _cena(rng, ruido, lado=(300, 340)):
    yy, xx = np.mgrid[0:lado[0], 0:lado[1]]
    base = 128 + 60 * np.sin(xx / rng.uniform(15, 40)) * np.cos(yy / rng.uniform(15, 40))
    img = base[..., None] + rng.normal(0, ruido, (*lado, 3))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


@pytest.fixture(scope="module")
def mundo(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fluxo")
    rng = np.random.default_rng(7)
    ids = [f"r{i:08x}t" for i in range(N_PILOTO + sum(PART.values()) + 2)]
    with open(tmp / "RAISE_1k.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["File", "NEF", "Image Size", "Device"])
        for i in ids:
            w.writerow([i, "", "L (340 x 300)", "Nikon D90"])
    (tmp / "nef").mkdir()
    for i in ids:
        _cena(rng, ruido=6).save(tmp / "nef" / f"{i}.NEF", "PNG")      # "RAW" falso
        for g, pasta in PASTAS.items():
            (tmp / "synth" / pasta).mkdir(parents=True, exist_ok=True)
            _cena(rng, ruido=0.6).save(tmp / "synth" / pasta / f"{i}.png")

    mp = pytest.MonkeyPatch()
    mp.setattr(config, "RAIZ", tmp)
    mp.setattr(config, "DATA", tmp)
    mp.setattr(config, "RAISE_NEF", tmp / "nef")
    mp.setattr(config, "N_PILOTO", N_PILOTO)
    mp.setattr(config, "PARTICOES", dict(PART))
    mp.setattr(preparar, "revelar_raw", lambda p: Image.open(p).convert("RGB"))

    preparar.sortear(raise_csv=tmp / "RAISE_1k.csv", synth=tmp / "synth", manifesto=tmp / "manifesto.csv",
                     exclusoes=tmp / "exclusoes.csv", n_piloto=N_PILOTO, particoes=dict(PART))
    erros = preparar.derivados(manifesto=tmp / "manifesto.csv", saida=tmp / "derivados",
                               derivados_csv=tmp / "derivados.csv", trabalhadores=1)
    assert not erros
    assert preparar.auditar(manifesto=tmp / "manifesto.csv", derivados_csv=tmp / "derivados.csv",
                            relatorio=tmp / "auditoria.txt") == 0
    yield tmp
    mp.undo()


def test_experimento_e_avaliacao(mundo):
    saida = experimento.executar(derivados_csv=mundo / "derivados.csv", saida=mundo / "res")
    esc = list(csv.DictReader(open(saida / "escores.csv", encoding="utf-8")))
    n_teste = PART["teste"]
    # por método e condição: n fotos (principal) + n fotos (externo, reutilizadas) + n IA + n Midjourney
    for m in ("A", "B", "C", "C0"):
        for q in ("ref", "q95", "q85", "q70"):
            g = [r for r in esc if r["metodo"] == m and r["qualidade"] == q]
            assert len(g) == 4 * n_teste
            assert sum(r["foto_reutilizada"] == "1" for r in g) == n_teste
    assert all(int(r["N"]) == 65_280 for r in esc)
    info = json.loads((saida / "execucao.json").read_text(encoding="utf-8"))
    assert set(info["K_escolhido"]) == {"A", "B", "C", "C0"} and info["K_escolhido"]["A"] in (1, 2)

    met, comp = avaliar.avaliar(saida, derivados_csv=mundo / "derivados.csv")
    c_ref = next(r for r in met if r["cenario"] == "principal" and r["metodo"] == "C" and r["qualidade"] == "ref")
    assert c_ref["acuracia_balanceada"] >= 0.75          # sinal óbvio nos dados falsos
    assert c_ref["ic95_inf"] <= c_ref["acuracia_balanceada"] <= c_ref["ic95_sup"]
    assert any(r["comparacao"] == "C-A (ref)" for r in comp)
    assert "pico_memoria_mb" in info
    fontes = list(csv.DictReader(open(saida / "erros_por_fonte.csv", encoding="utf-8")))
    assert {r["fonte"] for r in fontes} >= {"sdxl", "dalle2", "midjourney_v5", "Nikon D90"}
    assert all(int(r["n"]) == n_teste for r in fontes if r["classe"] == "foto")   # sem dupla contagem
    for f in ("fig1_exemplo.png", "fig2_robustez.png", "fig3_margens_C.png", "metricas.md", "erros_por_fonte.csv"):
        assert (saida / f).exists()


def test_modo_piloto(mundo):
    saida = experimento.executar(derivados_csv=mundo / "derivados.csv", saida=mundo / "piloto",
                                 piloto=True, metodos=("B", "C"))
    esc = list(csv.DictReader(open(saida / "escores.csv", encoding="utf-8")))
    assert {r["particao"] for r in esc} == {"teste"}
    assert len({r["id_cena"] for r in esc}) == N_PILOTO - N_PILOTO // 2 - N_PILOTO // 4


def test_treino_q85(mundo):
    saida = experimento.executar(derivados_csv=mundo / "derivados.csv", saida=mundo / "q85",
                                 cond_treino="q85", metodos=("C",))
    esc = list(csv.DictReader(open(saida / "escores.csv", encoding="utf-8")))
    assert {r["qualidade"] for r in esc} == {"q85"}


def test_bootstrap_identico_para_metodos_iguais():
    linhas = [dict(id_cena=f"c{i}", classe=c, decisao=d, qualidade="ref", metodo=m)
              for i in range(10) for c, d in (("ia", "ia" if i % 3 else "foto"), ("foto", "foto"))
              for m in ("A", "C")]
    bs = avaliar.Bootstrap(linhas, n=200)
    lo, hi = bs.diferenca(("ref", "C"), ("ref", "A"))
    assert lo == hi == 0
