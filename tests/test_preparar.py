"""Testes do preparar.py com um RAISE/Synthbuster falso em miniatura."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config      # noqa: E402
import preparar    # noqa: E402

N_CENAS = 14
PASTAS = {"sdxl": "stable-diffusion-xl", "dalle2": "dalle2", "midjourney_v5": "midjourney-v5"}


@pytest.fixture
def mundo(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    ids = [f"r{i:08x}t" for i in range(N_CENAS)]
    raise_csv = tmp_path / "RAISE_1k.csv"
    with open(raise_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["File", "NEF", "Image Size", "Device"])
        for i in ids:
            w.writerow([i, f"http://x/{i}.NEF", "L (4288 x 2848)", "Nikon D90"])
    synth = tmp_path / "synthbuster"
    for g, pasta in PASTAS.items():
        (synth / pasta).mkdir(parents=True)
        for n, i in enumerate(ids):
            if g == "dalle2" and n == 0:
                continue                                      # cena sem DALL·E 2 -> excluída
            lado = 200 if (g == "sdxl" and n == 1) else 300   # pequena demais -> excluída
            arr = rng.integers(0, 256, (lado, lado + 20, 3), dtype=np.uint8)
            Image.fromarray(arr).save(synth / pasta / f"{i}.png")
    (synth / "prompts.csv").write_text("method,prompt\nx,y\n")
    monkeypatch.setattr(config, "RAIZ", tmp_path)
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "RAISE_NEF", tmp_path / "nef")
    monkeypatch.setattr(config, "N_PILOTO", 2)
    monkeypatch.setattr(config, "PARTICOES", {"treino": 4, "validacao": 2, "teste": 2})
    return dict(tmp=tmp_path, raise_csv=raise_csv, synth=synth, ids=ids)


def _sortear(m):
    return preparar.sortear(raise_csv=m["raise_csv"], synth=m["synth"],
                            manifesto=m["tmp"] / "manifesto.csv", exclusoes=m["tmp"] / "exclusoes.csv",
                            n_piloto=2, particoes={"treino": 4, "validacao": 2, "teste": 2})


def test_sorteio(mundo):
    linhas = _sortear(mundo)
    excl = {r["id_cena"]: r["motivo"] for r in preparar.ler_csv(mundo["tmp"] / "exclusoes.csv")}
    assert set(excl) == {mundo["ids"][0], mundo["ids"][1]}

    cenas = {}
    for r in linhas:
        cenas.setdefault(r["id_cena"], set()).add(r["particao"])
    assert all(len(p) == 1 for p in cenas.values())                    # sem vazamento
    fotos = [r for r in linhas if r["classe"] == "foto"]
    assert len(fotos) == 10
    treino_ia = [r["fonte"] for r in linhas if r["particao"] == "treino" and r["classe"] == "ia"]
    assert sorted(treino_ia) == ["dalle2", "dalle2", "sdxl", "sdxl"]   # balanceado
    externos = [r for r in linhas if r["cenario"] == "externo"]
    assert {r["particao"] for r in externos} == {"teste", "piloto"} and len(externos) == 4
    assert all(r["sha256"] for r in linhas if r["classe"] == "ia")


def test_sorteio_reprodutivel(mundo):
    a = [r["id_imagem"] + r["particao"] for r in _sortear(mundo)]
    b = [r["id_imagem"] + r["particao"] for r in _sortear(mundo)]
    assert a == b


def test_derivados_sinteticos(mundo):
    _sortear(mundo)
    erros = preparar.derivados(manifesto=mundo["tmp"] / "manifesto.csv", saida=mundo["tmp"] / "der",
                               derivados_csv=mundo["tmp"] / "derivados.csv", trabalhadores=1)
    assert all("ausente" in e for _, e in erros)                       # só os NEF faltam
    der = preparar.ler_csv(mundo["tmp"] / "derivados.csv")
    assert {r["condicao"] for r in der} == {"ref", "q95", "q85", "q70"}
    for r in der:
        with Image.open(mundo["tmp"] / r["caminho"]) as im:
            assert im.size == (256, 256) and im.mode == "RGB"
    r0 = next(r for r in der if r["condicao"] == "ref")
    assert (int(r0["x0"]), int(r0["y0"])) == ((320 - 256) // 2, (300 - 256) // 2)


def test_reduzir_ate_o_lado_da_sintetica():
    im, fator = preparar.reduzir(Image.new("RGB", (4288, 2848)), 1024)
    assert min(im.size) == 1024 and im.size[0] == round(4288 / fator) and fator == pytest.approx(2848 / 1024)
    im, fator = preparar.reduzir(Image.new("RGB", (800, 600)), 1024)    # nunca amplia
    assert im.size == (800, 600) and fator == 1.0


def test_processar_reduz_so_com_lado_alvo(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAIZ", tmp_path)
    Image.new("RGB", (1200, 900)).save(tmp_path / "a.png")
    linha = dict(id_imagem="a", id_cena="c", classe="foto", fonte="x", cenario="principal",
                 particao="treino", caminho="a.png", formato="PNG")
    out, _, erro = preparar.processar(linha, tmp_path / "der", lado_alvo=300)
    assert not erro and float(out[0]["fator_escala"]) == 3.0
    assert (out[0]["largura_orig"], out[0]["altura_orig"]) == (400, 300)
    out, _, _ = preparar.processar(linha, tmp_path / "der")
    assert float(out[0]["fator_escala"]) == 1.0 and out[0]["largura_orig"] == 1200


def test_recorte_central_rejeita_pequena():
    with pytest.raises(ValueError):
        preparar.recorte_central(Image.new("RGB", (255, 400)))


def test_icc_e_alfa_viram_rgb(tmp_path):
    from PIL import ImageCms
    im = Image.new("RGBA", (300, 300), (10, 20, 30, 128))
    perfil = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    im.save(tmp_path / "a.png", icc_profile=perfil)
    out = preparar.abrir_sintetica(tmp_path / "a.png")
    assert out.mode == "RGB" and out.size == (300, 300)


def test_id_pelo_prompts_csv(tmp_path):
    (tmp_path / "g").mkdir()
    Image.new("RGB", (300, 300)).save(tmp_path / "g" / "img_0001.png")
    (tmp_path / "prompts.csv").write_text("image,raise_id\nimg_0001.png,r0abc1234t\n")
    idx, sem = preparar.indexar_gerador(tmp_path / "g", preparar.mapa_prompts(tmp_path))
    assert list(idx) == ["r0abc1234t"] and not sem


def test_grupos_de_sequencia():
    from datetime import datetime
    f = {"a": dict(dispositivo="D90", momento=datetime(2012, 1, 1, 10, 0)),
         "b": dict(dispositivo="D90", momento=datetime(2012, 1, 1, 10, 2)),     # 2 min depois de a
         "c": dict(dispositivo="D90", momento=datetime(2012, 1, 1, 10, 3)),     # encadeia com b
         "d": dict(dispositivo="D7000", momento=datetime(2012, 1, 1, 10, 1)),   # outra câmera
         "e": dict(dispositivo="D90", momento=datetime(2012, 1, 1, 11, 0)),     # longe
         "x": dict(dispositivo="D90", momento=None)}
    g = preparar.grupos_de_sequencia(f, list(f), janela_min=2)
    assert g["a"] == g["b"] == g["c"]
    assert len({g["a"], g["d"], g["e"], g["x"]}) == 4


def test_duplicatas_do_raise_sao_excluidas(mundo):
    # ids[5] e ids[9] têm os mesmos metadados (o RAISE-1k repete fotos com IDs diferentes);
    # só a data de cadastro muda. ids[7] e ids[8] não têm data de disparo: não comparam.
    linhas = list(csv.DictReader(open(mundo["raise_csv"])))
    for n, r in enumerate(linhas):
        r["Date Created"] = f"9/20/2014 21:{n:02d}"
        r["Date Modified"] = f"3/19/2012 {9 + n}:14"
        r["Date Shot"] = "" if n in (7, 8) else f"{n:02d}:32.0"
    linhas[9]["Date Modified"], linhas[9]["Date Shot"] = linhas[5]["Date Modified"], linhas[5]["Date Shot"]
    linhas[8]["Date Modified"] = linhas[7]["Date Modified"]
    with open(mundo["raise_csv"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader(); w.writerows(linhas)

    fotos = preparar.ler_raise(mundo["raise_csv"])
    assert preparar.duplicatas_raise(fotos) == {mundo["ids"][9]: mundo["ids"][5]}
    out = _sortear(mundo)
    excl = {r["id_cena"]: r["motivo"] for r in preparar.ler_csv(mundo["tmp"] / "exclusoes.csv")}
    assert excl[mundo["ids"][9]].startswith(f"duplicata de {mundo['ids'][5]}")
    assert mundo["ids"][9] not in {r["id_cena"] for r in out}


def test_sequencia_fica_na_mesma_particao(mundo):
    # As 4 primeiras cenas viram uma rajada da mesma câmera.
    linhas = list(csv.DictReader(open(mundo["raise_csv"])))
    for n, r in enumerate(linhas):
        r["Date Modified"] = f"1/1/2012 10:{n if n < 6 else 30 + 5 * n:02d}"
    with open(mundo["raise_csv"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader(); w.writerows(linhas)
    out = _sortear(mundo)
    rajada = {r["particao"] for r in out if r["id_cena"] in mundo["ids"][2:6]}
    assert len(rajada) == 1
