"""Implementação de referência em Python puro, transcrita do pseudocódigo da
página 5 do protocolo. É lenta e serve só para conferir o núcleo em C++ nos testes."""
from collections import defaultdict


class PPMReferencia:
    def __init__(self, alfabeto: int, K: int):
        self.A, self.K = alfabeto, K
        self.tab = defaultdict(lambda: defaultdict(int))  # ctx (tupla) -> {símbolo: contagem}

    def treinar(self, linhas):
        for linha in linhas:
            linha = list(map(int, linha))
            for i, s in enumerate(linha):
                for k in range(0, min(self.K, i) + 1):
                    self.tab[tuple(linha[i - k:i])][s] += 1

    def probabilidade(self, alvo, historico):
        massa, excl = 1.0, set()
        historico = list(map(int, historico))
        for k in range(min(self.K, len(historico)), -1, -1):
            ctx = tuple(historico[len(historico) - k:]) if k else ()
            C = {s: c for s, c in self.tab.get(ctx, {}).items() if c > 0 and s not in excl}
            T, F = len(C), sum(C.values())
            if T == 0:
                continue
            U = self.A - len(excl)
            E = 0 if T == U else T
            if alvo in C:
                return massa * C[alvo] / (F + E)
            massa *= E / (F + E)
            excl |= C.keys()
        return massa / (self.A - len(excl))
