"""Testes da página 6 do protocolo. Rode com:  python -m pytest -q"""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ppm import PPM                      # noqa: E402
from ppm_referencia import PPMReferencia  # noqa: E402
import simbolos                          # noqa: E402

A, B, C, D = 0, 1, 2, 3


# --- Aritmética dos resíduos ---------------------------------------------------
def test_residuos_exemplo():
    Y = np.array([[120, 121, 120, 122]])
    assert (simbolos.residuos(Y) - 255).tolist() == [[1, -1, 2]]
    assert simbolos.residuos(Y).tolist() == [[256, 254, 257]]


def test_residuo_sem_estouro():
    Y = np.array([[10, 20, 0, 255, 0]], dtype=np.uint8)   # uint8 de propósito
    assert (simbolos.residuos(Y) - 255).tolist() == [[10, -20, 255, -255]]


def test_orcamento_65280_simbolos():
    Y = np.random.default_rng(0).integers(0, 256, (256, 256))
    assert simbolos.pixels(Y).size == simbolos.residuos(Y).size == simbolos.residuos_med(Y).size == 65_280


@pytest.mark.parametrize("Y, esperado", [
    ([[10, 20], [30, 35]], [[10], [5]]),    # c <= min(a, b) -> pred = max(a, b) = 30
    ([[50, 20], [30, 25]], [[-30], [5]]),   # c >= max(a, b) -> pred = min(a, b) = 20
    ([[25, 20], [30, 28]], [[-5], [3]]),    # caso plano    -> pred = a + b - c = 25
])
def test_residuos_med_exemplos(Y, esperado):
    # 1ª linha: só o vizinho da esquerda (igual a residuos)
    assert (simbolos.residuos_med(np.array(Y, dtype=np.uint8)) - 255).tolist() == esperado


def test_residuos_med_alfabeto():
    Y = np.random.default_rng(1).integers(0, 256, (64, 64), dtype=np.uint8)
    r = simbolos.residuos_med(Y)
    assert r.min() >= 0 and r.max() <= 510


# --- Exemplo para conferir à mão (p. 5) ----------------------------------------
def test_exemplo_a_mao():
    m = PPM(alfabeto=3, K=0)
    m.treinar([[A, A, A, B]])               # ordem 0: A=3, B=1
    assert m.probabilidade([], A) == pytest.approx(3 / 6)
    assert m.probabilidade([], B) == pytest.approx(1 / 6)
    assert m.probabilidade([], C) == pytest.approx(2 / 6)


# --- Normalização ----------------------------------------------------------------
@pytest.mark.parametrize("K", [0, 1, 2])
def test_probabilidades_somam_um(K):
    rng = np.random.default_rng(K)
    alf = 7
    m = PPM(alf, K)
    m.treinar(rng.integers(0, alf, (5, 30)))
    historicos = [[], [0], [6, 6], [3, 1, 4], [5, 5, 5]] + [rng.integers(0, alf, 3).tolist() for _ in range(20)]
    for h in historicos:
        ps = [m.probabilidade(h, s) for s in range(alf)]
        assert sum(ps) == pytest.approx(1.0, abs=1e-12)
        assert min(ps) > 0


def test_contexto_completo_escape_zero():
    # Contexto vazio (ordem 0) com todos os símbolos vistos: escape = 0.
    m = PPM(2, 0)
    m.treinar([[0, 1, 1]])
    assert m.probabilidade([], 0) + m.probabilidade([], 1) == pytest.approx(1.0, abs=1e-12)
    assert m.probabilidade([], 1) == pytest.approx(2 / 3)


def test_modelo_vazio_e_uniforme():
    m = PPM(511, 2)
    assert m.probabilidade([10, 20], 5) == pytest.approx(1 / 511)


# --- Concordância com a referência em Python -----------------------------------
@pytest.mark.parametrize("K", [0, 1, 2])
def test_igual_a_referencia(K):
    rng = np.random.default_rng(100 + K)
    alf = 9
    treino = rng.integers(0, alf, (6, 40))
    m, ref = PPM(alf, K), PPMReferencia(alf, K)
    m.treinar(treino); ref.treinar(treino)
    teste = rng.integers(0, alf, (3, 25))
    custo_ref = 0.0
    for linha in teste:
        for i in range(len(linha)):
            p_ref = ref.probabilidade(int(linha[i]), linha[:i])
            assert m.probabilidade(linha[:i], int(linha[i])) == pytest.approx(p_ref, rel=1e-12)
            custo_ref -= np.log2(p_ref)
    assert m.custo(teste) == pytest.approx(custo_ref, rel=1e-12)


# --- Estado ---------------------------------------------------------------------
def test_pontuar_nao_altera_modelo():
    rng = np.random.default_rng(1)
    m = PPM(511, 2)
    m.treinar(rng.integers(0, 511, (10, 50)))
    n_ctx = m.num_contextos
    x = rng.integers(0, 511, (4, 50))
    c1, c2 = m.custo(x), m.custo(x)
    assert c1 == c2
    assert m.num_contextos == n_ctx


def test_sem_transicao_entre_linhas():
    m = PPM(4, 1)
    m.treinar([[A, B], [C, D]])
    assert m.contagem([A], B) == 1
    assert m.contagem([C], D) == 1
    assert m.contagem([B], C) == 0          # B -> C nunca é registrado


def test_custo_reinicia_contexto_por_linha():
    m = PPM(4, 1)
    m.treinar([[A, B], [C, D]])
    # Custo de [[A,B],[C,D]] = custo de cada linha isolada
    assert m.custo([[A, B], [C, D]]) == pytest.approx(m.custo([[A, B]]) + m.custo([[C, D]]))


def test_simbolo_fora_do_alfabeto():
    m = PPM(256, 1)
    with pytest.raises(ValueError):
        m.treinar([[0, 256]])


# --- Custo (cronometragem informativa) ------------------------------------------
def test_desempenho_piloto(capsys):
    rng = np.random.default_rng(42)
    imgs = [simbolos.residuos(rng.integers(0, 256, (256, 256))) for _ in range(4)]
    m = PPM(511, 2)
    t0 = time.perf_counter()
    for x in imgs:
        m.treinar(x)
    t1 = time.perf_counter()
    h = m.custo(imgs[0]) / imgs[0].size
    t2 = time.perf_counter()
    with capsys.disabled():
        print(f"\n  treino: {len(imgs)/(t1-t0):.1f} img/s | custo: {1/(t2-t1):.1f} img/s | "
              f"contextos: {m.num_contextos} | h={h:.3f} bits/símbolo")
    assert 0 < h < np.log2(511) + 1
