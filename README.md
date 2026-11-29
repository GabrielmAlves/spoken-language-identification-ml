# spoken-language-identification-ml

Identificação do idioma falado (pt_br, en_us, es_419, fr_fr, de_de) em arquivos WAV. O modelo é treinado em PyTorch, exportado para ONNX e executado em C++ com ONNX Runtime.

```
WAV 16 kHz mono → log-Mel 64 × 498 (5 s) → ensemble de 3 CNNs VGG4 com CMVN (ONNX) → softmax calibrado → idioma
```

## Resultados (teste do FLEURS, 4.012 clipes)

| Sistema | macro-F1 | acurácia |
|---|---|---|
| MFCC + regressão logística (baseline) | 0,332 | 0,332 |
| VGG4 sem CMVN (ensemble) | 0,353 | 0,342 |
| **VGG4 + CMVN, ensemble de 3 sementes (C++)** | **0,596** | **0,611** |

- O pipeline C++ reproduz o PyTorch: log-Mel idêntico ao do Python e as mesmas previsões nos 4.012 clipes.
- Calibração por temperatura (T = 2,04): ECE de 0,182 para 0,025.
- Latência de 42–74 ms por clipe em CPU (i5-13400F), cold start de ~80–105 ms, modelo de 6,8 MiB.
- Limitações: acurácia bem menor em vozes masculinas (0,54 × 0,87), herdada do viés de gênero entre os splits do FLEURS, e fragilidade a ruído (macro-F1 de 0,42 a 20 dB de SNR).

**Relatório técnico do projeto: [`relatorio.md`](relatorio.md).** Saída bruta da avaliação no teste: [`reports/eval/report.md`](reports/eval/report.md). Benchmark: [`reports/benchmark/`](reports/benchmark/).

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `python/src/lid/` | Manifestos, contrato de pré-processamento, log-Mel, cache, dados, modelo, treino, export ONNX e avaliação |
| `python/scripts/` | Download do FLEURS e conversão de áudio para WAV 16 kHz mono |
| `cpp/src/` | Leitor WAV, log-Mel, classificador ONNX Runtime, executável `lid`, testes de equivalência e benchmark |
| `configs/experiments/` | Configuração YAML de cada experimento |
| `manifests/` | Manifestos dos splits oficiais do FLEURS |
| `models/` | `preprocessing.json`, `labels.json` e o modelo exportado (`model.json`, `calibration.json`, `fixtures/`) |
| `notebooks/` | `colab.ipynb` (cache, baselines, treino, export) e `colab_test_logits.ipynb` (logits do teste para comparação) |
| `reports/` | Avaliação no teste e benchmark |

## Requisitos

- Linux (testado no Ubuntu 24.04 no WSL2), CMake ≥ 3.20, GCC com C++17
- [ONNX Runtime](https://onnxruntime.ai) 1.32.0 para C++ em `~/opt/onnxruntime` (ou outro caminho via `-DONNXRUNTIME_ROOT=...`)
- Python 3.12 com [uv](https://docs.astral.sh/uv/), para o pacote `lid`
- Treino e export: Google Colab (PyTorch); o ambiente local não precisa de torch

## Baixar o modelo

O `lid_cnn.onnx` (6,8 MiB) não fica no git: ele está anexado ao [release v1.0](https://github.com/GabrielmAlves/spoken-language-identification-ml/releases/tag/v1.0).

```bash
curl -L -o models/e3_1_vgg4_cmvn_ensemble/lid_cnn.onnx \
  https://github.com/GabrielmAlves/spoken-language-identification-ml/releases/download/v1.0/lid_cnn.onnx
echo "ef738393ecec603b831e3fcfe11c5e632a1e65809b0bf4e7c59fdfd52213e9e9  models/e3_1_vgg4_cmvn_ensemble/lid_cnn.onnx" | sha256sum -c
```

Para gerar o modelo do zero, rode a seção 5 do `notebooks/colab.ipynb`.

## Compilar

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
```

## Identificar o idioma de um áudio

```bash
./cpp/build/lid models/e3_1_vgg4_cmvn_ensemble arquivo.wav [mais.wav ...]
```

```
modelo carregado em 52.3 ms | temperatura 2.036 (calibration.json)

arquivo.wav
  idioma: pt_br (93.0%)
    de_de      0.9%
    en_us      4.4%
    es_419     0.3%
    fr_fr      1.3%
    pt_br     93.0%
  tempo: pré-processamento 29.2 ms, inferência 25.8 ms
```

O `lid` aceita WAV PCM 16 bits ou float 32 bits, 16 kHz, mono, e usa os 5 s centrais do áudio. Para outros formatos (MP3, OGG, FLAC, outra taxa, estéreo), converta antes:

```bash
cd python && uv sync && cd ..
python/.venv/bin/python python/scripts/to_wav16k.py meu_audio.ogg
./cpp/build/lid models/e3_1_vgg4_cmvn_ensemble meu_audio_16k.wav
```

## Testes de equivalência e benchmark

```bash
./cpp/build/check_onnx models/e3_1_vgg4_cmvn_ensemble/lid_cnn.onnx models/e3_1_vgg4_cmvn_ensemble/fixtures
./cpp/build/check_pipeline ~/data/fleurs models/e3_1_vgg4_cmvn_ensemble
./cpp/bench.sh models/e3_1_vgg4_cmvn_ensemble arquivo.wav
cd python && .venv/bin/python -m pytest -q
```

- `check_onnx`: ONNX Runtime C++ × logits do PyTorch.
- `check_pipeline`: WAV → log-Mel C++ → ONNX × log-Mel e logits do Python.
- `bench.sh`: cold start, latência por etapa (p50/p95) e memória → `reports/benchmark/`.

## Reproduzir a avaliação

```bash
python/.venv/bin/python python/scripts/download_fleurs.py --root ~/data/fleurs
M=models/e3_1_vgg4_cmvn_ensemble E=reports/eval
./cpp/build/lid_logits $M ~/data/fleurs manifests/dev.csv $E/dev_logits.bin
./cpp/build/lid_logits $M ~/data/fleurs manifests/test.csv $E/test_logits.bin
for S in 20 10 5 0; do ./cpp/build/lid_logits $M ~/data/fleurs manifests/test.csv $E/test_snr${S}_logits.bin --snr $S --seed 0; done
```

Depois, rode `python -m lid.evaluate` (comando completo na última célula de `notebooks/colab_test_logits.ipynb`).

## Dados e licença

[FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., 2022), licença CC-BY 4.0, splits oficiais. O FLEURS não tem identificador de falante, por isso não é possível garantir falantes disjuntos entre os splits.
