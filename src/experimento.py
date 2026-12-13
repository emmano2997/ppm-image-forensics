#!/usr/bin/env python3
"""Treino, escolha de K e escores por imagem (protocolo, seções 05 e 06).

    python src/experimento.py                   # experimento principal (treino na referência)
    python src/experimento.py --piloto          # 20 cenas de piloto: 10 treino / 5 validação / 5 teste
    python src/experimento.py --treino q85      # diagnóstico: treina, valida e testa em Q85
    python src/experimento.py --escala-fotos reduzida   # controle de escala (fotos reduzidas)
    python src/experimento.py --recortes 4      # 4 recortes por imagem (resultados/principal_r4)

Métodos (mesmas cenas, condições e regra de decisão para todos):
    A   PPM de pixels (tons de cinza)          K escolhido na validação
    B   histograma dos resíduos (Laplace)      sem contexto
    C   PPM de resíduos                         K escolhido na validação
    C0  PPM de resíduos de ordem 0 (opcional)  separa contexto de suavização

Saídas em resultados/ (ou resultados/piloto/, resultados/treino_q85/):
    escores.csv     uma linha por imagem × método × condição × cenário
    validacao.csv   escores da validação para cada K candidato
    execucao.json   K escolhidos, acurácias de validação, tempos e versões
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import config
import simbolos
from ppm import PPM

ORDENS = [1, 2]
CONDICOES = ["ref"] + [f"q{q}" for q in config.QUALIDADES_JPEG]
CAMPOS = ["id_imagem", "id_cena", "fonte", "classe", "cenario", "foto_reutilizada", "particao",
          "qualidade", "metodo", "ordem", "N", "h_foto", "h_IA", "margem", "decisao", "empate"]


def pico_memoria_mb():
    """Pico de memória residente do processo (inclui o núcleo C++), em MB."""
    try:
        import resource, sys
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(kb / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
    except ImportError:                    # Windows
        try:
            import psutil
            return round(psutil.Process().memory_info().peak_wset / 2**20, 1)
        except Exception:                  # noqa: BLE001
            return None


# =============================================================================
# Dados
# =============================================================================
def carregar_tabela(derivados_csv: Path) -> list[dict]:
    with open(derivados_csv, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def reparticionar_piloto(linhas: list[dict]) -> list[dict]:
    """No modo piloto, divide as 20 cenas de piloto em 10/5/5 (ordem dos IDs)."""
    cenas = sorted({r["id_cena"] for r in linhas if r["particao"] == "piloto"})
    if not cenas:
        raise SystemExit("Nenhuma cena de piloto nos derivados. Rode preparar.py derivados --particoes piloto")
    n = len(cenas)
    nt, nv = n // 2, n // 4
    nova = {c: ("treino" if i < nt else "validacao" if i < nt + nv else "teste") for i, c in enumerate(cenas)}
    out = []
    for r in linhas:
        if r["id_cena"] in nova:
            out.append({**r, "particao": nova[r["id_cena"]]})
    return out


class Simbolos:
    """Lê cada recorte uma vez e devolve pixels ou resíduos (com cache pequeno).

    Uma região com vários recortes (512 × 512 com --recortes 4) é dividida em recortes de
    256 × 256 empilhados: o custo e o número de símbolos da imagem são as somas dos recortes.
    """

    def __init__(self):
        self._cache: dict[str, np.ndarray] = {}

    def __call__(self, caminho: str, rep: str) -> np.ndarray:
        Y = self._cache.get(caminho)
        if Y is None:
            with Image.open(config.RAIZ / caminho) as im:
                Y = simbolos.empilhar_recortes(simbolos.luminancia(im.convert("RGB")))
            if len(self._cache) > 2000:
                self._cache.clear()
            self._cache[caminho] = Y
        return simbolos.pixels(Y) if rep == "pixels" else simbolos.residuos(Y)


# =============================================================================
# Modelos
# =============================================================================
class Histograma:
    """Método B: distribuição marginal com Laplace, P(s) = (n_s + 1)/(N + A)."""

    def __init__(self, alfabeto: int):
        self.cont = np.zeros(alfabeto, dtype=np.int64)
        self.A = alfabeto

    def treinar(self, x: np.ndarray) -> None:
        self.cont += np.bincount(x.ravel(), minlength=self.A)

    def congelar(self) -> None:
        self.log2p = np.log2((self.cont + 1) / (self.cont.sum() + self.A))

    def custo(self, x: np.ndarray) -> float:
        return float(-self.log2p[x.ravel()].sum())


METODOS = {   # nome -> (representação, tipo, ordens candidatas)
    "A": ("pixels", "ppm", ORDENS),
    "B": ("residuos", "hist", [0]),
    "C": ("residuos", "ppm", ORDENS),
    "C0": ("residuos", "ppm", [0]),
}
ALFABETO = {"pixels": simbolos.ALFABETO_PIXELS, "residuos": simbolos.ALFABETO_RESIDUOS}


def treinar_par(metodo: str, K: int, treino: list[dict], sim: Simbolos) -> dict:
    rep, tipo, _ = METODOS[metodo]
    modelos = {}
    for classe in ("foto", "ia"):
        m = PPM(ALFABETO[rep], K) if tipo == "ppm" else Histograma(ALFABETO[rep])
        for r in treino:
            if r["classe"] == classe:
                m.treinar(sim(r["caminho"], rep))
        if tipo == "hist":
            m.congelar()
        modelos[classe] = m
    return modelos


def pontuar(modelos: dict, r: dict, rep: str, sim: Simbolos) -> dict:
    x = sim(r["caminho"], rep)
    N = x.size
    hf = modelos["foto"].custo(x) / N
    hi = modelos["ia"].custo(x) / N
    d = hf - hi
    return dict(N=N, h_foto=hf, h_IA=hi, margem=d, decisao="ia" if d > 0 else "foto", empate=int(d == 0))


def acuracia_balanceada(y_true: list[str], y_pred: list[str]) -> float:
    y, p = np.array(y_true), np.array(y_pred)
    sens = np.mean(p[y == "ia"] == "ia") if np.any(y == "ia") else np.nan
    espec = np.mean(p[y == "foto"] == "foto") if np.any(y == "foto") else np.nan
    return float((sens + espec) / 2)


# =============================================================================
# Experimento
# =============================================================================
def executar(derivados_csv=None, saida=None, piloto=False, cond_treino="ref",
             metodos=("A", "B", "C", "C0"), escala="nativa", recortes=1):
    derivados_csv = derivados_csv or config.caminhos_derivados(escala, recortes)[1]
    nome = "piloto" if piloto else "principal" if cond_treino == "ref" else f"treino_{cond_treino}"
    saida = Path(saida or (config.RAIZ / "resultados" / f"{nome}{config.sufixo(escala, recortes)}"))
    saida.mkdir(parents=True, exist_ok=True)
    linhas = carregar_tabela(derivados_csv)
    if piloto:
        linhas = reparticionar_piloto(linhas)

    def sel(part, cond, cenario=None):
        return [r for r in linhas if r["particao"] == part and r["condicao"] == cond
                and (cenario is None or r["cenario"] == cenario)]

    treino = sel("treino", cond_treino, "principal")
    valid = sel("validacao", cond_treino, "principal")
    if not treino or not valid:
        raise SystemExit(f"Sem dados de treino/validação na condição {cond_treino}.")
    conds_teste = CONDICOES if cond_treino == "ref" else [cond_treino]
    print(f"Treino: {len(treino)} imagens | validação: {len(valid)} | condições de teste: {conds_teste}")

    sim = Simbolos()
    tempos, escolhido, acc_val, linhas_val, pares = {}, {}, {}, [], {}

    # --- treino e escolha de K na validação -------------------------------------
    for m in metodos:
        rep, _, ordens = METODOS[m]
        melhor = None
        for K in ordens:
            t0 = time.perf_counter()
            modelos = treinar_par(m, K, treino, sim)
            t1 = time.perf_counter()
            ys, ps = [], []
            for r in valid:
                s = pontuar(modelos, r, rep, sim)
                ys.append(r["classe"]); ps.append(s["decisao"])
                linhas_val.append(_linha(r, m, K, s, "principal", cond_treino))
            ab = acuracia_balanceada(ys, ps)
            acc_val[f"{m}_K{K}"] = ab
            tempos[f"{m}_K{K}"] = dict(treino_s=round(t1 - t0, 2),
                                       validacao_img_s=round(len(valid) / max(time.perf_counter() - t1, 1e-9), 1),
                                       contextos=getattr(modelos["foto"], "num_contextos", None))
            print(f"  {m} K={K}: acurácia balanceada na validação = {ab:.3f}  ({tempos[f'{m}_K{K}']})")
            if melhor is None or ab > melhor[0]:              # empate -> mantém a menor ordem
                melhor = (ab, K, modelos)
        escolhido[m] = melhor[1]
        pares[m] = melhor[2]
        print(f"  -> {m}: K = {melhor[1]}")

    # --- teste: parâmetros congelados ------------------------------------------
    linhas_out = []
    t0 = time.perf_counter()
    for cond in conds_teste:
        imgs = sel("teste", cond)
        for r in imgs:
            for m in metodos:
                rep = METODOS[m][0]
                s = pontuar(pares[m], r, rep, sim)
                if r["classe"] == "foto":
                    # a mesma foto entra nos dois cenários (gerador conhecido e reservado)
                    linhas_out.append(_linha(r, m, escolhido[m], s, "principal", cond, reutilizada=0))
                    linhas_out.append(_linha(r, m, escolhido[m], s, "externo", cond, reutilizada=1))
                else:
                    linhas_out.append(_linha(r, m, escolhido[m], s, r["cenario"], cond))
        print(f"  teste {cond}: {len(imgs)} imagens")
    t_teste = time.perf_counter() - t0

    _escrever(saida / "escores.csv", linhas_out)
    _escrever(saida / "validacao.csv", linhas_val)
    info = dict(modo="piloto" if piloto else "principal", condicao_treino=cond_treino, escala_fotos=escala, recortes=recortes,
                K_escolhido=escolhido, acuracia_validacao=acc_val, tempos=tempos,
                teste_segundos=round(t_teste, 1), n_treino=len(treino), n_validacao=len(valid),
                pico_memoria_mb=pico_memoria_mb(),
                empates_teste=sum(r["empate"] for r in linhas_out),
                versoes=dict(python=platform.python_version(), numpy=np.__version__),
                regra="d = h_foto - h_IA; d > 0 -> IA; d <= 0 -> foto (empate atribuído a foto)")
    (saida / "execucao.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nEscores: {saida / 'escores.csv'} ({len(linhas_out)} linhas). Empates: {info['empates_teste']}. "
          f"Pico de memória: {info['pico_memoria_mb']} MB.")
    return saida


def _linha(r, metodo, K, s, cenario, cond, reutilizada=0):
    return dict(id_imagem=r["id_imagem"], id_cena=r["id_cena"], fonte=r["fonte"], classe=r["classe"],
                cenario=cenario, foto_reutilizada=reutilizada, particao=r["particao"], qualidade=cond,
                metodo=metodo, ordem=K, N=s["N"], h_foto=f"{s['h_foto']:.6f}", h_IA=f"{s['h_IA']:.6f}",
                margem=f"{s['margem']:.6f}", decisao=s["decisao"], empate=s["empate"])


def _escrever(p: Path, linhas: list[dict]) -> None:
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        w.writerows(linhas)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--piloto", action="store_true")
    ap.add_argument("--treino", default="ref", choices=CONDICOES,
                    help="condição usada no treino e na validação (padrão: ref)")
    ap.add_argument("--metodos", nargs="+", default=["A", "B", "C", "C0"], choices=list(METODOS))
    ap.add_argument("--escala-fotos", default="nativa", choices=config.ESCALAS_FOTOS,
                    help="reduzida: usa data/derivados_reduzida.csv e grava em resultados/<modo>_reduzida")
    ap.add_argument("--recortes", type=int, default=1, choices=config.RECORTES_OPCOES,
                    help="4: usa data/derivados[_reduzida]_r4.csv e grava em resultados/<modo>[_reduzida]_r4")
    ap.add_argument("--saida", type=Path)
    a = ap.parse_args()
    executar(saida=a.saida, piloto=a.piloto, cond_treino=a.treino, metodos=a.metodos, escala=a.escala_fotos,
             recortes=a.recortes)


if __name__ == "__main__":
    main()
