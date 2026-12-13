"""PPM estático por classe (escape C + exclusão), núcleo em C++.

Uso:
    m = PPM(alfabeto=511, K=2)
    m.treinar(linhas)            # matriz int (n_linhas × comprimento)
    bits = m.custo(linhas)       # float, soma de -log2 p (contexto reinicia por linha)

O núcleo fica em src/ppm_estatico/ e reaproveita o submodule ppm-c (ver ppm-c.docx).
A biblioteca é compilada automaticamente na primeira importação, se necessário.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]   # raiz do repositório
_NOME = "ppm_estatico.dll" if os.name == "nt" else "libppm_estatico.so"
_LIB_PATH = RAIZ / "build" / _NOME
_FONTES = [RAIZ / "src" / "ppm_estatico" / "ppm_capi.cpp", RAIZ / "src" / "ppm_estatico" / "StaticPPM.hpp",
           RAIZ / "ppm-c" / "src" / "PPMModel.hpp"]


def compilar(forcar: bool = False) -> Path:
    """Compila a biblioteca compartilhada se ela não existir ou estiver desatualizada."""
    if not (RAIZ / "ppm-c" / "src" / "PPMModel.hpp").exists():
        raise RuntimeError("Submodule ppm-c ausente. Rode: git submodule update --init")
    if (not forcar and _LIB_PATH.exists()
            and _LIB_PATH.stat().st_mtime >= max(f.stat().st_mtime for f in _FONTES)):
        return _LIB_PATH
    _LIB_PATH.parent.mkdir(exist_ok=True)
    cxx = os.environ.get("CXX", "g++")
    cmd = [cxx, "-O3", "-std=c++17", "-shared", "-I", str(RAIZ / "ppm-c" / "src"),
           "-o", str(_LIB_PATH), str(_FONTES[0])]
    if os.name != "nt":
        cmd.insert(3, "-fPIC")
    else:
        # -static também embute libwinpthread-1.dll (o Python 3.8+ não procura DLLs no PATH)
        cmd += ["-static"]
    subprocess.run(cmd, check=True)
    return _LIB_PATH


def _carregar():
    lib = ctypes.CDLL(str(compilar()))
    vp, i32p, dp = ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double)
    i64 = ctypes.c_int64
    lib.ppm_criar.restype = vp; lib.ppm_criar.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.ppm_liberar.argtypes = [vp]
    lib.ppm_treinar.argtypes = [vp, i32p, i64, i64]
    lib.ppm_custo.argtypes = [vp, i32p, i64, i64, dp]
    lib.ppm_probabilidade.argtypes = [vp, i32p, i64, ctypes.c_int32, dp]
    lib.ppm_num_contextos.restype = ctypes.c_uint64; lib.ppm_num_contextos.argtypes = [vp]
    lib.ppm_contagem.restype = ctypes.c_uint64
    lib.ppm_contagem.argtypes = [vp, ctypes.c_int, i32p, ctypes.c_int32]
    lib.ppm_ultimo_erro.restype = ctypes.c_char_p
    return lib


_lib = _carregar()


def _matriz(linhas) -> np.ndarray:
    a = np.ascontiguousarray(linhas, dtype=np.int32)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2:
        raise ValueError("esperado matriz 2-D (linhas × comprimento)")
    return a


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _ok(codigo: int):
    if codigo != 0:
        raise ValueError(_lib.ppm_ultimo_erro().decode("utf-8", "replace"))


class PPM:
    def __init__(self, alfabeto: int, K: int):
        self.alfabeto, self.K = alfabeto, K
        self._h = _lib.ppm_criar(alfabeto, K)
        if not self._h:
            raise ValueError(_lib.ppm_ultimo_erro().decode())

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            _lib.ppm_liberar(h)
            self._h = None

    def treinar(self, linhas) -> None:
        a = _matriz(linhas)
        _ok(_lib.ppm_treinar(self._h, _ptr(a), a.shape[0], a.shape[1]))

    def custo(self, linhas) -> float:
        """Custo total em bits; divida pelo número de símbolos para obter h."""
        a = _matriz(linhas)
        out = ctypes.c_double()
        _ok(_lib.ppm_custo(self._h, _ptr(a), a.shape[0], a.shape[1], ctypes.byref(out)))
        return out.value

    def probabilidade(self, historico, alvo: int) -> float:
        h = np.ascontiguousarray(historico, dtype=np.int32).ravel()
        out = ctypes.c_double()
        _ok(_lib.ppm_probabilidade(self._h, _ptr(h), h.size, int(alvo), ctypes.byref(out)))
        return out.value

    def contagem(self, contexto, simbolo: int) -> int:
        c = np.ascontiguousarray(contexto, dtype=np.int32).ravel()
        return int(_lib.ppm_contagem(self._h, c.size, _ptr(c), int(simbolo)))

    @property
    def num_contextos(self) -> int:
        return int(_lib.ppm_num_contextos(self._h))


if __name__ == "__main__":
    compilar(forcar="--forcar" in sys.argv)
    print("biblioteca:", _LIB_PATH)
