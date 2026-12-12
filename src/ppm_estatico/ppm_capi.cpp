// Interface C do StaticPPM, para ser chamada do Python via ctypes.
// Matrizes de símbolos chegam como int32 contíguos: n_linhas × comprimento.
// Todas as funções devolvem um código: 0 = ok, -1 = erro (ver ppm_ultimo_erro).

#include <cstring>
#include <exception>
#include <string>

#include "StaticPPM.hpp"

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

using estatico::StaticPPM;

static thread_local std::string ultimo_erro;

API const char* ppm_ultimo_erro() { return ultimo_erro.c_str(); }

API void* ppm_criar(int alfabeto, int K) {
    try { return new StaticPPM(alfabeto, K); }
    catch (const std::exception& e) { ultimo_erro = e.what(); return nullptr; }
}

API void ppm_liberar(void* m) { delete static_cast<StaticPPM*>(m); }

API int ppm_treinar(void* m, const int32_t* dados, int64_t n_linhas, int64_t comprimento) {
    try {
        auto* p = static_cast<StaticPPM*>(m);
        for (int64_t r = 0; r < n_linhas; r++) p->treinarLinha(dados + r * comprimento, comprimento);
        return 0;
    } catch (const std::exception& e) { ultimo_erro = e.what(); return -1; }
}

// Custo total em bits de todas as linhas (cada uma com contexto reiniciado).
API int ppm_custo(void* m, const int32_t* dados, int64_t n_linhas, int64_t comprimento, double* saida) {
    try {
        auto* p = static_cast<StaticPPM*>(m);
        double total = 0.0;
        for (int64_t r = 0; r < n_linhas; r++) total += p->custoLinha(dados + r * comprimento, comprimento);
        *saida = total;
        return 0;
    } catch (const std::exception& e) { ultimo_erro = e.what(); return -1; }
}

// P(alvo | histórico). 'hist' tem n_hist símbolos; usa os últimos min(K, n_hist).
API int ppm_probabilidade(void* m, const int32_t* hist, int64_t n_hist, int32_t alvo, double* saida) {
    try {
        auto* p = static_cast<StaticPPM*>(m);
        std::vector<int32_t> buf(hist, hist + n_hist);
        buf.push_back(alvo);
        *saida = p->probabilidade(buf.data(), n_hist, alvo);
        return 0;
    } catch (const std::exception& e) { ultimo_erro = e.what(); return -1; }
}

API uint64_t ppm_num_contextos(void* m) { return static_cast<StaticPPM*>(m)->numContextos(); }

API uint64_t ppm_contagem(void* m, int k, const int32_t* ctx, int32_t simbolo) {
    return static_cast<StaticPPM*>(m)->contagem(k, ctx, simbolo);
}
