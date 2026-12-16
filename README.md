# Fotografia ou imagem de IA? — Classificação por compressão PPM

Projeto final da disciplina **Introdução à Teoria da Informação** (dez/2026).

Investiga se um modelo PPM (*Prediction by Partial Matching*) treinado por classe distingue
fotografias de câmera de imagens geradas por IA, comparando três representações
(pixels, histograma de resíduos e PPM de resíduos) sob diferentes qualidades JPEG.
O protocolo completo está em [`docs/Projeto_PPM_Imagens_e_JPEG.pdf`](docs/Projeto_PPM_Imagens_e_JPEG.pdf).

| Documento | Conteúdo |
|---|---|
| [`docs/Projeto_PPM_Imagens_e_JPEG.pdf`](docs/Projeto_PPM_Imagens_e_JPEG.pdf) | protocolo experimental |
| [`docs/plano_melhorias.md`](docs/plano_melhorias.md) | melhorias ao protocolo: controle de escala (feito, com resultado), roteiro da amostra maior, ... |
| [`docs/limitacoes_classificador_geral.md`](docs/limitacoes_classificador_geral.md) | limitações para um classificador geral; experimento com celulares e WhatsApp real (VISION), roteamento por canal, abstenção e método D |
| [`docs/relatorio/relatorio.md`](docs/relatorio/relatorio.md) | relatório completo com os resultados da amostra 180/60/60 e a extensão para celular, WhatsApp e IA de 2025 (seção 5; revisar antes de entregar) |
| [`docs/apresentacao/slides.pdf`](docs/apresentacao/slides.pdf) | slides da apresentação (11), do laboratório ao classificador final, gerados de `slides.html` por `gerar_slides.py` |
| [`docs/apresentacao/roteiro_dupla.md`](docs/apresentacao/roteiro_dupla.md) | falas da apresentação de 10 min divididas entre duas pessoas, com a demonstração ao vivo ([PDF](docs/apresentacao/roteiro_dupla.pdf)) |
| [`docs/apresentacao/roteiro.md`](docs/apresentacao/roteiro.md) | planejamento antigo da apresentação (13 slides); versões anteriores do deck em `slides_v1.pdf` e `slides_v2.pdf` |
| [`docs/ppm-c.docx`](docs/ppm-c.docx) | como o PPM-C do projeto anterior foi reaproveitado |

## Ideia em uma linha

Para cada imagem, dois modelos (um treinado em fotos e outro em imagens de IA) medem quantos
bits por símbolo gastariam para codificá-la. Vence o que gasta menos:

```
d(x) = h_foto(x) - h_IA(x)      d > 0 → IA      d ≤ 0 → fotografia
```

---

## Conjuntos de dados necessários

O projeto precisa de **dois** conjuntos públicos. Nenhum deles é versionado neste repositório
porque são grandes e têm licenças próprias.

| Conjunto | Papel no projeto | Tamanho aprox. |
|---|---|---|
| **RAISE-1k** | Classe **fotografia**: 1.000 fotos RAW (NEF) de câmeras Nikon, nunca processadas. | ~40–50 GB |
| **Synthbuster** | Classe **IA**: 9 geradores × 1.000 imagens, criadas a partir de descrições das cenas do RAISE-1k. | 12,4 GB (zip) |

### Por que esses dois?

- **RAISE-1k** oferece fotos *camera-native* em RAW. Revelando-as nós mesmos com uma
  configuração fixa (rawpy/LibRaw → sRGB 8 bits), controlamos toda a cadeia de processamento
  e garantimos que a referência não tem JPEG prévio desconhecido.
- **Synthbuster** foi construído **a partir das cenas do RAISE-1k**: para cada foto, gerou-se
  uma descrição e, a partir dela, uma imagem em cada gerador. Assim cada imagem sintética tem uma
  foto "irmã" de mesmo tema. Isso permite dividir os dados **por cena** (a mesma cena nunca
  aparece em treino e teste) e fazer comparações pareadas. Atenção: o pareamento é temático,
  não pixel a pixel.

Os geradores do Synthbuster são DALL·E 2, DALL·E 3, Adobe Firefly, Midjourney v5,
Stable Diffusion 1.3, 1.4, 2 e XL, e Glide. Neste projeto usamos:

| Papel | Gerador |
|---|---|
| Conhecido (treino/validação/teste) | Stable Diffusion XL |
| Conhecido (treino/validação/teste) | DALL·E 2 |
| **Reservado** (só teste externo, para medir generalização) | Midjourney v5 |

### Como baixar

**1. RAISE-1k**

1. Acesse a página de download do RAISE: <http://loki.disi.unitn.it/RAISE/download.html>
2. Clique em **RAISE-1k**. Você recebe um `.csv` com os metadados e os links de cada imagem
   (colunas com o nome do arquivo, câmera, resolução, links para NEF/TIFF).
3. Salve o CSV como `data/raw/raise/RAISE_1k.csv`.
4. **Depois** de rodar `python src/preparar.py sortear` (ver abaixo), baixe só os NEF sorteados:
   ```bash
   python scripts/baixar_raise.py --particoes piloto   # 20 fotos, para o piloto
   python scripts/baixar_raise.py                      # as 320 fotos do manifesto
   python scripts/baixar_raise.py --todos              # as 1.000 (~15 GB), se quiser
   ```
   O script roda 4 downloads em paralelo, retoma arquivos interrompidos, confere se cada arquivo é
   um NEF válido e pode ser rodado de novo para tentar só os que falharam. Não precisa dos TIFF.

O RAISE é liberado apenas para **pesquisa não comercial e uso educacional**, e pede a citação
do artigo original.

**2. Synthbuster**

1. Acesse o registro no Zenodo: <https://zenodo.org/records/10066460>
2. Baixe `synthbuster.zip` (12,4 GB; md5 `0695bd328e16ea21c5c9cc2ae1d994ff`).
3. Confira a integridade e descompacte:
   ```bash
   md5sum synthbuster.zip          # Windows: certutil -hashfile synthbuster.zip MD5
   unzip synthbuster.zip -d data/raw/synthbuster
   ```
4. O `preparar.py sortear` encontra sozinho as pastas `SDXL`, `DALL·E 2` e `Midjourney v5`,
   qualquer que seja o nível em que estejam dentro de `data/raw/synthbuster/`. Ele liga cada imagem
   à cena do RAISE pelo ID no nome do arquivo (`r…t`) ou, se não houver, pelo `prompts.csv`. Se
   uma pasta não for encontrada, a mensagem de erro lista as pastas vistas: ajuste
   `NOMES_PASTA` em `src/config.py`.
5. O `preparar.py auditar` gera `data/amostra_pareamento.png`, com cenas lado a lado
   (foto | gerador conhecido | Midjourney). Confira se os temas correspondem.

### Estrutura esperada

```
data/
├── raw/
│   ├── raise/
│   │   ├── RAISE_1k.csv
│   │   └── nef/                 # r000da54ft.NEF, ...
│   └── synthbuster/             # conteúdo do synthbuster.zip (pastas detectadas sozinhas)
├── manifesto.csv                # uma linha por original (preparar.py sortear, semente 42)
├── exclusoes.csv                # cenas descartadas e o motivo
├── derivados.csv                # uma linha por recorte × condição
├── derivados/
│   ├── ref/  q95/  q85/  q70/   # recortes 256×256 (PNG) e JPEGs
│   └── parametros.json          # versões e parâmetros de revelação e JPEG
├── auditoria.txt
└── amostra_pareamento.png
```

Só `manifesto.csv`, `exclusoes.csv` e `auditoria.txt` devem ser versionados; o resto de `data/`
está no `.gitignore`.

---

## Instalação do ambiente

Requisitos: Python 3.10+ e um compilador C (gcc/clang, ou MSVC/MinGW no Windows) para o
núcleo PPM.

O repositório usa o PPM do projeto anterior como **submodule git** (`ppm-c/`), então
clone com `--recursive`:

```bash
git clone --recursive <url-do-repo> ppm-image-forensics
cd ppm-image-forensics
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make test                        # compila o núcleo C++ e roda os testes
```

No Windows, veja [Windows](#windows) abaixo.

Se você já clonou sem `--recursive`, a pasta `ppm-c/` estará vazia. Para baixá-la:

```bash
git submodule update --init
```

Dependências principais: `numpy`, `pillow`, `rawpy` (LibRaw), `scikit-learn`, `matplotlib`, `pytest`.

O `ppm.py` compila a biblioteca sozinho na primeira importação: `build/libppm_estatico.so` no
Linux ou `build/ppm_estatico.dll` no Windows. Se algo der errado na compilação, apague o arquivo
em `build/`; ele é refeito na próxima importação.

### Windows

Use o `g++` do [MSYS2](https://www.msys2.org/) (ambiente UCRT64) ou o WSL. Com o MSYS2:

1. No terminal do MSYS2 UCRT64, instale o compilador: `pacman -S mingw-w64-ucrt-x86_64-gcc`.
2. Ponha `C:\msys64\ucrt64\bin` no `PATH` do Windows (*Configurações → Variáveis de ambiente*)
   ou só na sessão do PowerShell:

   ```powershell
   $env:Path = "C:\msys64\ucrt64\bin;$env:Path"
   g++ --version
   ```

3. Instale e teste. O `make` costuma não existir no Windows; chame o pytest direto, a partir da
   raiz do repositório:

   ```powershell
   git submodule update --init
   python -m venv .venv
   .venv\Scripts\Activate.ps1      # se for bloqueado: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   pip install -r requirements.txt
   python -m pytest -q tests
   ```

Os comandos da [ordem de execução](#ordem-de-execução) funcionam iguais no PowerShell.

No Windows a DLL é compilada com `-static`, sem depender de nenhuma DLL do MinGW: desde o
Python 3.8, o `ctypes` não procura dependências no `PATH`, e uma DLL que precise de
`libwinpthread-1.dll` falha ao carregar com `FileNotFoundError ... (or one of its dependencies)`.

### Reaproveitamento do PPM-C

O submodule `ppm-c/` aponta para o commit `3ac163c` do
[PPM-C](https://github.com/kaiocesarb15/PPM-C) e **não é modificado**. O modelo estático usado
na classificação fica em `src/ppm_estatico/StaticPPM.hpp`, que inclui `ppm-c/src/PPMModel.hpp`
para reaproveitar a função de espalhamento e segue a mesma estrutura de contextos e exclusão.
As diferenças e os motivos de cada uma estão em [`docs/ppm-c.docx`](docs/ppm-c.docx).

---

## Organização do repositório

```
ppm-image-forensics/
├── docs/                      # protocolo, plano de melhorias, relatório e ppm-c.docx
├── ppm-c/                     # submodule: PPM do projeto anterior (não modificado)
├── src/
│   ├── config.py              # parâmetros fixos: semente, partições, geradores, JPEG, RAW
│   ├── preparar.py            # manifesto, recortes, JPEGs e auditoria
│   ├── experimento.py         # treino, escolha de K na validação e escores por imagem
│   ├── avaliar.py             # métricas, bootstrap por cena e figuras
│   ├── simbolos.py            # imagem -> pixels ou resíduos
│   ├── ppm.py                 # PPM estático (interface Python do núcleo C++)
│   ├── ppm_referencia.py      # o mesmo PPM em Python puro, só para os testes
│   └── ppm_estatico/          # núcleo C++: StaticPPM.hpp + ppm_capi.cpp
├── scripts/
│   └── baixar_raise.py        # baixa os NEF do RAISE-1k
├── tests/                     # python -m pytest -q
├── data/                      # dados (fora do git, exceto o manifesto)
├── resultados/                # escores, métricas e figuras de cada execução
└── build/                     # biblioteca compilada (gerada)
```

## Ordem de execução

```bash
python src/preparar.py sortear                      # 1. manifesto: 20 cenas de piloto + 180/60/60
python scripts/baixar_raise.py --particoes piloto   # 2. NEF do piloto
python src/preparar.py derivados --particoes piloto # 3. recortes e JPEGs do piloto
python src/preparar.py auditar                      # 4. checagens + amostra visual
python scripts/baixar_raise.py                      # 5. NEF restantes
python src/preparar.py derivados                    # 6. todos os derivados
python src/preparar.py auditar
```

Depois do passo 4 já dá para ensaiar o resto do fluxo só com o piloto:

```bash
python src/experimento.py --piloto       # 20 cenas: 10 treino / 5 validação / 5 teste
python src/avaliar.py resultados/piloto
```

E com todos os derivados prontos:

```bash
python src/experimento.py                # treina na referência, escolhe K, testa em ref/Q95/Q85/Q70
python src/avaliar.py                    # resultados/principal: métricas, comparações e figuras
python src/experimento.py --treino q85   # extensão: diagnóstico de queda forte (seção 06)
python src/avaliar.py resultados/treino_q85
```

Controle de escala ([`docs/plano_melhorias.md`](docs/plano_melhorias.md), item 1): as fotos são
reduzidas até o lado menor da imagem sintética da mesma cena antes do recorte, e o experimento
roda de novo sobre esses derivados (as sintéticas não mudam).

```bash
python src/preparar.py derivados --escala-fotos reduzida   # data/derivados_reduzida/
python src/preparar.py auditar --escala-fotos reduzida     # data/auditoria_reduzida.txt
python src/experimento.py --escala-fotos reduzida          # resultados/principal_reduzida
python src/avaliar.py resultados/principal_reduzida
```

| Saída | Conteúdo |
|---|---|
| `escores.csv` | uma linha por imagem × método × condição × cenário: `h_foto`, `h_IA`, margem, decisão |
| `validacao.csv`, `execucao.json` | escores da validação para cada K, K escolhido, tempos e versões |
| `metricas.csv` / `metricas.md` | matriz de confusão, sensibilidade, especificidade, acurácia balanceada com IC 95%, ROC-AUC |
| `comparacoes.csv` | C−A, C−B, C−C0 e Q70−referência, pareados por cena (2.000 réplicas) |
| `fig1_exemplo.png` | recortes e resíduos na referência e em Q70, com escala fixa |
| `fig2_robustez.png` | acurácia balanceada por condição, uma curva por método |
| `fig3_margens_<método>.png` | distribuição das margens por origem e qualidade |

### Classificar uma imagem qualquer

Depois do experimento, o `classificar.py` treina os pares de modelos (alguns segundos) e aplica a
mesma regra a imagens avulsas: recorte central de 256 × 256, d = h_foto − h_IA.

```bash
python src/classificar.py foto.jpg imagem_ia.png               # modelos da escala nativa
python src/classificar.py --escala-fotos reduzida foto.jpg     # modelos do controle de escala
python src/classificar.py --pasta minhas_imagens/
```

Os modelos só viram três câmeras Nikon e dois geradores: fora dessas fontes, é uma demonstração.

### Fotos de celular e WhatsApp (VISION)

```bash
python scripts/baixar_vision.py                  # 40 pares nat/WhatsApp por celular (~3 GB; servidor lento)
python scripts/experimento_celular.py tudo       # ~40 min: treinos nat, wa, misto; roteamento; abstenção
python src/classificar.py --modelo celular foto.jpg   # especialista do canal + "inconclusivo"
python scripts/experimento_escala.py tudo        # ~45 min: IA ampliada × escala normalizada
python scripts/baixar_openfake.py core --shards 0             # IA de 2025 (OpenFake, ~5 GB)
python scripts/baixar_openfake.py reddit --shards 0 --reais   # IA e fotos do Reddit (~5 GB)
python scripts/experimento_openfake.py tudo      # ~40 min: treino com e sem OpenFake
python scripts/baixar_openfake.py core-treino --shards 0 3 --so-reais --modelos pexels
# depois de experimento_fotos.py mistura (abaixo): classificador recomendado para origem desconhecida
python src/classificar.py --modelo geral foto.jpg imagem_ia.png   # celular + câmera × IA 2022–2025
python src/classificar.py --modelo geral --interativo            # treina 1 vez e pede imagens (demonstração)
python scripts/baixar_openfake.py reddit --shards 1 --so-reais
python scripts/baixar_openfake.py core --shards 0 --so-reais --modelos docci
python scripts/experimento_fotos.py tudo         # ~45 min: fotos variadas e dois modelos de foto
```

Resultados em `resultados/celular_resumo.md`, `resultados/escala_resumo.md` e
`resultados/openfake_resumo.md` e `resultados/fotos_resumo.md`; leitura em
[`docs/limitacoes_classificador_geral.md`](docs/limitacoes_classificador_geral.md). O VISION
(Shullani et al., 2017) tem licença CC BY-SA 4.0.

### Amostra e resultados

O sorteio usa a semente 42 e só considera cenas que têm imagem legível de pelo menos 256 × 256 nos
três geradores usados, excluindo as 6 fotos que o RAISE-1k repete com IDs diferentes. O piloto (20 cenas) é separado das 300 do experimento. Em cada partição,
metade das cenas recebe a imagem do SDXL e metade a do DALL·E 2; as cenas de teste e de piloto
também recebem a do Midjourney v5 (cenário `externo`).

## Reprodutibilidade

- Semente **42** no sorteio das partições; manifesto salvo e versionado.
- Partição por **cena**: nenhuma cena aparece em duas partições.
- Versões, revelação RAW e codificador JPEG ficam em `data/derivados/parametros.json` (rawpy 0.27.1,
  LibRaw 0.22.1, Pillow 12.3.0, libjpeg 6.2 na rodada do relatório).
- Os resultados do relatório estão versionados em `resultados/` (`principal`, `principal_reduzida`,
  `treino_q85`, `piloto`), junto com `data/manifesto.csv`, `data/exclusoes.csv` e as auditorias.

## Referências

1. Frank, Chui e Witten (2000). *Text Categorization Using Compression Models.*
2. Moffat (1990). *Implementing the PPM Data Compression Scheme.*
3. Corvi et al. (2023). *Intriguing Properties of Synthetic Images.*
4. Dang-Nguyen et al. (2015). *RAISE: A Raw Images Dataset for Digital Image Forensics.* ACM MMSys.
5. Bammey (2023). *Synthbuster: Towards Detection of Diffusion Model Generated Images.* IEEE OJSP.
6. Wallace (1992). *The JPEG Still Picture Compression Standard.*
7. Grommelt et al. (2024). *Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets.*
