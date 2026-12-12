// =============================================================================
// StaticPPM.hpp — PPM ESTÁTICO (escape C + exclusão) para classificação
// =============================================================================
//
// Adaptado do PPMModel.hpp do projeto anterior (submodule ../ppm-c, commit
// 3ac163c). O submodule NÃO é alterado: reaproveitamos dele a função de
// espalhamento MixHash e seguimos a mesma organização (uma tabela hash por
// ordem, chave de 64 bits com os últimos k símbolos, listas esparsas de
// símbolos por contexto, exclusão com vetor de marcas + lista para limpar).
//
// Diferenças em relação ao PPMModel (ver ppm-c.docx para a justificativa):
//   1. Alfabeto arbitrário (até 65.536 símbolos), não só 2/16/256.
//      Pixels usam 256; resíduos usam 511.
//   2. Modelo ESTÁTICO: treinar() acumula as contagens; custo() só lê.
//   3. No treino, incrementa TODOS os sufixos de ordem 0..K (protocolo, p. 5),
//      em vez da "exclusão de atualização" do PPMC adaptativo.
//   4. Contadores de 32 bits e total de 64 bits, SEM rescale.
//   5. Saída é o custo ideal Σ -log2 p em double; não usa codificador aritmético.
//   6. O histórico (contexto) reinicia a cada linha da imagem; as contagens não.
// =============================================================================
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "PPMModel.hpp"   // de ppm-c/src (submodule): reaproveita MixHash

namespace estatico {

struct Entrada {
    uint16_t simbolo;
    uint32_t contagem;
};

struct Contexto {
    std::vector<Entrada> entradas;   // só os símbolos vistos
    uint64_t total = 0;              // soma das contagens, sem exclusões
};

class StaticPPM {
public:
    // Com 16 bits por símbolo, 4 símbolos cabem numa chave de 64 bits.
    static constexpr int K_MAXIMO = 4;

    StaticPPM(int tamanhoAlfabeto, int K)
        : A_(tamanhoAlfabeto), K_(K), tabelas_(K + 1),
          excluido_(tamanhoAlfabeto, 0) {
        if (A_ < 1 || A_ > 65536) throw std::invalid_argument("alfabeto fora de 1..65536");
        if (K_ < 0 || K_ > K_MAXIMO) throw std::invalid_argument("K fora de 0..4");
    }

    int alfabeto() const { return A_; }
    int ordem() const { return K_; }

    // -------------------------------------------------------------------------
    // TREINO: para cada linha, a cada posição i, incrementa o símbolo em todos
    // os contextos de ordem 0..min(K, i). O histórico recomeça em cada linha,
    // então nenhuma transição entre linhas é registrada.
    // -------------------------------------------------------------------------
    void treinarLinha(const int32_t* s, int64_t n) {
        for (int64_t i = 0; i < n; i++) {
            checar(s[i]);
            int kmax = static_cast<int>(std::min<int64_t>(K_, i));
            for (int k = 0; k <= kmax; k++) {
                incrementar(tabelas_[k][chave(s, i, k)], static_cast<uint16_t>(s[i]));
            }
        }
    }

    // -------------------------------------------------------------------------
    // CUSTO de uma linha em bits: Σ -log2 P(s_i | contexto_i). Não altera nada.
    // -------------------------------------------------------------------------
    double custoLinha(const int32_t* s, int64_t n) const {
        double bits = 0.0;
        for (int64_t i = 0; i < n; i++) {
            checar(s[i]);
            bits -= std::log2(probabilidade(s, i, s[i]));
        }
        return bits;
    }

    // -------------------------------------------------------------------------
    // P(alvo | os min(K, i) símbolos anteriores a s[i]), exatamente como o
    // pseudocódigo da página 5 do protocolo.
    // -------------------------------------------------------------------------
    double probabilidade(const int32_t* s, int64_t i, int32_t alvo) const {
        double massa = 1.0;
        excluidos_.clear();
        int kmax = static_cast<int>(std::min<int64_t>(K_, i));
        double resultado = -1.0;

        for (int k = kmax; k >= 0 && resultado < 0; k--) {
            auto it = tabelas_[k].find(chave(s, i, k));
            if (it == tabelas_[k].end()) continue;
            const Contexto& ctx = it->second;

            uint64_t F = 0, T = 0, cAlvo = 0;
            for (const Entrada& e : ctx.entradas) {
                if (excluido_[e.simbolo]) continue;        // EXCLUSÃO
                F += e.contagem;
                T++;
                if (e.simbolo == alvo) cAlvo = e.contagem;
            }
            if (T == 0) continue;

            uint64_t U = static_cast<uint64_t>(A_) - excluidos_.size();
            uint64_t E = (T == U) ? 0 : T;                  // escape C
            double denom = static_cast<double>(F + E);

            if (cAlvo > 0) {
                resultado = massa * static_cast<double>(cAlvo) / denom;
                break;
            }
            massa *= static_cast<double>(E) / denom;
            for (const Entrada& e : ctx.entradas) {
                if (!excluido_[e.simbolo]) {
                    excluido_[e.simbolo] = 1;
                    excluidos_.push_back(e.simbolo);
                }
            }
        }
        if (resultado < 0) {   // ordem -1: uniforme entre os permitidos
            resultado = massa / static_cast<double>(A_ - static_cast<int64_t>(excluidos_.size()));
        }
        for (uint16_t x : excluidos_) excluido_[x] = 0;
        excluidos_.clear();
        return resultado;
    }

    uint64_t numContextos() const {
        uint64_t n = 0;
        for (const auto& t : tabelas_) n += t.size();
        return n;
    }

    uint64_t contagem(int k, const int32_t* ctx, int32_t simbolo) const {
        // ctx: os k símbolos do contexto, do mais antigo ao mais recente.
        std::vector<int32_t> buf(ctx, ctx + k);
        buf.push_back(simbolo);
        auto it = tabelas_[k].find(chave(buf.data(), k, k));
        if (it == tabelas_[k].end()) return 0;
        for (const Entrada& e : it->second.entradas)
            if (e.simbolo == simbolo) return e.contagem;
        return 0;
    }

private:
    void checar(int32_t x) const {
        if (x < 0 || x >= A_) throw std::out_of_range("símbolo fora do alfabeto");
    }

    // Chave do contexto de ordem k para a posição i: os k símbolos s[i-k..i-1],
    // 16 bits cada (o mais recente nos bits baixos). Ordem 0 -> chave 0.
    static uint64_t chave(const int32_t* s, int64_t i, int k) {
        uint64_t c = 0;
        for (int j = k; j >= 1; j--) c = (c << 16) | static_cast<uint64_t>(s[i - j]);
        return c;
    }

    static void incrementar(Contexto& ctx, uint16_t sym) {
        for (Entrada& e : ctx.entradas) {
            if (e.simbolo == sym) { e.contagem++; ctx.total++; return; }
        }
        ctx.entradas.push_back({sym, 1});
        ctx.total++;
    }

    int A_;
    int K_;
    std::vector<std::unordered_map<uint64_t, Contexto, MixHash>> tabelas_;

    // Estado temporário da exclusão (mutable: custo() é const para o modelo).
    mutable std::vector<uint8_t> excluido_;
    mutable std::vector<uint16_t> excluidos_;
};

}  // namespace estatico
