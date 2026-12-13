"""Vários recortes por imagem (plano de melhorias, item 4)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config       # noqa: E402
import experimento  # noqa: E402
import preparar     # noqa: E402
import simbolos     # noqa: E402
from ppm import PPM  # noqa: E402


def test_lado_e_sufixo():
    assert config.lado_regiao(1) == 256 and config.lado_regiao(4) == 512
    with pytest.raises(ValueError):
        config.lado_regiao(3)
    assert config.sufixo() == "" and config.sufixo("reduzida") == "_reduzida"
    assert config.sufixo("nativa", 4) == "_r4" and config.sufixo("reduzida", 4) == "_reduzida_r4"
    assert config.caminhos_derivados()[1] == config.DERIVADOS_CSV


def test_empilhar_recortes_ordem_e_tamanho():
    Y = np.arange(512 * 512).reshape(512, 512)
    E = simbolos.empilhar_recortes(Y)
    assert E.shape == (1024, 256)
    assert (E[:256] == Y[:256, :256]).all() and (E[256:512] == Y[:256, 256:]).all()
    assert (E[512:768] == Y[256:, :256]).all() and (E[768:] == Y[256:, 256:]).all()
    assert (simbolos.empilhar_recortes(Y[:256, :256]) == Y[:256, :256]).all()
    with pytest.raises(ValueError):
        simbolos.empilhar_recortes(Y[:300, :300])


@pytest.mark.parametrize("rep", ["pixels", "residuos"])
def test_custo_da_regiao_e_soma_dos_recortes(rep):
    rng = np.random.default_rng(3)
    Y = rng.integers(0, 256, (512, 512)) // 8 * 8 + rng.integers(0, 3, (512, 512))
    f = simbolos.pixels if rep == "pixels" else simbolos.residuos
    alfabeto = experimento.ALFABETO[rep]
    m = PPM(alfabeto, 2)
    m.treinar(f(rng.integers(0, 256, (256, 256)) // 8 * 8))
    regiao = f(simbolos.empilhar_recortes(Y))
    recortes = [f(Y[i:i + 256, j:j + 256]) for i in (0, 256) for j in (0, 256)]
    assert regiao.size == 4 * 65_280 == sum(r.size for r in recortes)
    assert m.custo(regiao) == pytest.approx(sum(m.custo(r) for r in recortes), rel=1e-12)


def test_processar_com_4_recortes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAIZ", tmp_path)
    arr = np.random.default_rng(0).integers(0, 256, (600, 700, 3), dtype=np.uint8)
    Image.fromarray(arr).save(tmp_path / "x.png")
    linha = dict(id_imagem="x_sdxl", id_cena="x", classe="ia", fonte="sdxl", cenario="principal",
                 particao="teste", caminho="x.png", formato="PNG")
    out, _, erro = preparar.processar(linha, tmp_path / "der", lado=512)
    assert not erro and {o["condicao"] for o in out} == {"ref", "q95", "q85", "q70"}
    r0 = next(o for o in out if o["condicao"] == "ref")
    assert (r0["x0"], r0["y0"]) == ((700 - 512) // 2, (600 - 512) // 2)
    for o in out:
        with Image.open(tmp_path / o["caminho"]) as im:
            assert im.size == (512, 512)
    ref = experimento.Simbolos()(r0["caminho"], "residuos")
    assert ref.shape == (1024, 255)
    # o recorte de cima à esquerda é o mesmo da imagem original
    Y = simbolos.luminancia(Image.fromarray(arr))
    x0, y0 = r0["x0"], r0["y0"]
    assert (ref[:256] == simbolos.residuos(Y[y0:y0 + 256, x0:x0 + 256])).all()
