# Identificação de idioma falado: de PyTorch a C++ com ONNX Runtime

**Autor:** Gabriel M. Alves · **Disciplina:** Machine Learning — Prática (Mestrado) · **Entrega:** 30/11/2026
**Código:** branch `develop` · avaliação no teste gerada no commit `43f3c22`

---

## Resumo

Este trabalho identifica o idioma falado (português brasileiro, inglês americano, espanhol latino-americano, francês e alemão) em 5 s de áudio. O modelo é treinado em PyTorch e executado em C++ com ONNX Runtime. Usamos o FLEURS com os splits oficiais. A principal dificuldade foi um viés de gênero entre os splits: em português e alemão, o treino é majoritariamente feminino e a validação e o teste são 100% masculinos. Com isso, um modelo que aprende a voz do falante em vez do idioma é punido justamente na avaliação. Baselines clássicos e CNNs com normalização global não passaram de macro-F1 0,34 no dev. A normalização de média e variância por enunciado (CMVN) foi o maior ganho, de +21 pontos. O sistema final é um ensemble de 3 CNNs VGG4 com CMVN e chega a **macro-F1 0,596 no teste** (acurácia 0,611), contra 0,332 do baseline MFCC + regressão logística (Δ +0,264, IC 95% [0,245; 0,282]). A implementação em C++ reproduz o PyTorch: o log-Mel é idêntico e as previsões coincidem nos 4.012 clipes do teste. Cada clipe leva de 42 a 74 ms em CPU, com um modelo de 6,8 MiB, e a calibração por temperatura reduz o ECE de 0,182 para 0,025. O modelo ainda depende da voz (acurácia de 0,87 em vozes femininas contra 0,54 em masculinas) e é frágil a ruído (macro-F1 0,42 a 20 dB de SNR).

---

## 1. Introdução

A identificação de idioma falado (*spoken language identification*, LID) costuma ser a primeira etapa de sistemas de fala multilíngues. Ela decide qual reconhecedor de fala usar, para qual atendente encaminhar uma chamada ou em que idioma gerar uma legenda. Em produção, o modelo precisa ser pequeno, rápido em CPU e embarcável em aplicações que geralmente não rodam Python.

O projeto tem dois objetivos:

1. **Pesquisa reproduzível de modelos.** Comparar arquiteturas e técnicas com baselines, 3 sementes por configuração, seleção só no conjunto de validação e o conjunto de teste usado uma única vez, com o modelo já congelado.
2. **Engenharia de implantação.** Levar o modelo de PyTorch para ONNX e executá-lo em C++ com ONNX Runtime, com o pré-processamento de áudio reimplementado em C++ e verificado numericamente contra o Python em cada etapa.

O escopo é de 5 idiomas, fala monolíngue e janela de 5 s. Reconhecimento de fala, streaming e identificação de falante ficam de fora.

As contribuições são:

- um **contrato de pré-processamento versionado** (`models/preprocessing.json`), cujo hash acompanha o modelo exportado;
- uma implementação C++ do log-Mel **igual bit a bit** à do Python, em float32;
- o **diagnóstico de um atalho de voz** no FLEURS e a medida do quanto o CMVN o reduz;
- a **calibração por temperatura** aplicada também no executável C++, que imprime probabilidades calibradas.

---

## 2. Dados

### 2.1 FLEURS

O plano original usava o Mozilla Common Voice. Ele foi trocado porque hoje só é distribuído pelo Mozilla Data Collective, que exige conta, e os pacotes de inglês, alemão e francês têm dezenas de GB, o que não cabia no prazo de 14 dias. O FLEURS (`google/fleurs`, Conneau et al., 2022) tem licença CC-BY 4.0, vem em 16 kHz e tem splits oficiais de treino, dev e teste, mantidos sem alteração. São ~11,4 GB para os 5 idiomas.

| idioma | treino (clipes / horas) | dev (clipes / frases) | teste (clipes) | duração mediana |
|---|---|---|---|---|
| pt_br | 2.793 / 10,2 h | 386 / 147 | 919 | 12,5 s |
| en_us | 2.602 / 7,5 h | 394 / 150 | 647 | 9,8 s |
| es_419 | 2.796 / 8,8 h | 408 / 150 | 908 | 10,9 s |
| fr_fr | 3.193 / 10,3 h | 289 / 137 | 676 | 11,2 s |
| de_de | 2.987 / 9,0 h | 363 / 147 | 862 | 10,4 s |
| **total** | **14.371 / 45,8 h** | **1.840** | **4.012** | |

- Nenhuma frase é compartilhada entre splits ou entre idiomas. Há 327 frases de teste lidas nos 5 idiomas, então o assunto não serve de pista.
- Os clipes têm em média ~10–12 s. A janela de 5 s quase sempre recorta o áudio, e clipes mais curtos que ela são completados com zeros.
- Os manifestos CSV (`manifests/`) registram o sha256 dos arquivos de origem, e `models/labels.json` fixa a ordem das classes. O cache de features recusa um manifesto ou contrato diferente do usado para gerá-lo.

### 2.2 Viés de gênero entre os splits

| | treino | dev | teste |
|---|---|---|---|
| pt_br | 71% feminino | 100% masculino | 100% masculino |
| de_de | 85% feminino | 100% masculino | 100% masculino |
| en_us | 60% feminino | 62% feminino | 64% feminino |
| fr_fr | 73% feminino | 79% masculino | 74% masculino |

O FLEURS não tem identificador de falante, então não dá para garantir falantes disjuntos entre os splits nem contar quantos falantes há em cada um. Dev e teste 100% masculinos em pt_br e de_de sugerem que esses splits têm **poucos falantes**, possivelmente um ou dois por idioma. Isso é uma inferência, não um dado confirmado.

A consequência é direta: o treino tem centenas de clipes de cada falante, e reconhecer o falante já basta para zerar a loss de treino. Um modelo que aprende a voz acerta o treino e erra a avaliação, porque o alemão do treino é quase só feminino e o do teste é só masculino. Esse viés é o fio condutor dos resultados: explica por que os baselines e as primeiras CNNs falham (seção 5), por que o CMVN funciona e por que as métricas por gênero são tão diferentes (seção 6).

---

## 3. Pré-processamento (contrato v1)

Arquivo: `models/preprocessing.json`. O hash dele é gravado no `model.json` do export.

| Item | Valor |
|---|---|
| Áudio | mono, 16 kHz, float32 |
| Janela | 5 s = 80.000 amostras; crop central ou zeros à direita |
| STFT | n_fft = 400, hop = 160, Hann **periódica**, `center=False` → 498 frames, 201 bins |
| Potência | \|X\|² |
| Mel | 64 bandas, 0–8000 Hz, escala **HTK** (`2595·log10(1 + f/700)`), filtros sem normalização |
| Log | `log(max(mel, 1e-6))` |
| Entrada ONNX | `log_mel [batch, 1, 64, 498]` float32 |
| Saída ONNX | `logits [batch, 5]` |

O pré-processamento roda duas vezes: em Python, no treino, e em C++, na inferência. Se as duas versões calcularem features diferentes, o modelo recebe na implantação uma entrada que nunca viu, e o erro não aparece em nenhuma mensagem: só a acurácia cai. Por isso cada escolha que costuma variar entre bibliotecas foi fixada:

- **Janela de Hann periódica** (denominador N) em vez de simétrica (N − 1), que é o padrão do `torch.hann_window`, mas não do `numpy.hanning`.
- **Escala Mel HTK** em vez da Slaney, que é o padrão do librosa, e filtros triangulares sem normalização de área.
- **`center=False`**, sem padding refletido nas bordas, e crop central em vez de aleatório na inferência.

O banco de filtros reproduz o `torchaudio.functional.melscale_fbanks(norm=None, mel_scale="htk")`, o que permitiu conferir a implementação no Colab. Durante essa conferência apareceu um detalhe instrutivo: a ida e volta Hz → Mel → Hz devolve 8000,0000000001 em vez de 8000, e o bin de 8000 Hz recebe peso ~5e-15 em vez de 0. É arredondamento de ponto flutuante, e o torchaudio faz o mesmo. A lição foi comparar implementações com tolerância (`allclose`) e não com igualdade exata, e foi isso que o teste de equivalência do C++ passou a fazer. Mesmo assim, a versão final chegou à igualdade exata (seção 9.2).

O cache de features guarda dev e teste já com o crop central de 5 s. Para o treino, guarda o **clipe inteiro** em float16 (14.371 clipes, ~1.146 frames em média), o que permite fazer tanto o crop central (E1) quanto o aleatório (E2) direto no domínio dos frames, sem recalcular o log-Mel.

---

## 4. Metodologia

### 4.1 Modelos

| Modelo | Descrição | Parâmetros |
|---|---|---|
| E0.1 | Classe majoritária | — |
| E0.2 | MFCC (20 coef., média + desvio) + regressão logística | — |
| E0.3 | MFCC + SVM RBF (C = 10) | — |
| E1.1 `cnn_small` | CNN pequena | 5.013 |
| E1.2 `vgg4` | 4 blocos VGG (2 convs por bloco) | 582.949 |

A normalização fica **dentro do modelo** para ir junto no ONNX, e assim o C++ só precisa entregar o log-Mel cru. Há duas opções: `global` (média e desvio por banda Mel calculados no treino e guardados como buffers) ou `cmvn` (média e desvio por banda do próprio enunciado, calculados na inferência).

### 4.2 Treino

- AdamW (weight decay 0,01), OneCycleLR, lr 1e-3 (`vgg4`) / 3e-3 (`cnn_small`), batch 64, precisão mista (AMP), até 30 épocas, early stopping com paciência de 8 pelo macro-F1 no dev.
- Augmentation (E2): crop aleatório de 5 s + SpecAugment (2 máscaras de frequência de até 8 bandas, 2 de tempo de até 40 frames).
- **3 sementes** por configuração; checkpoint a cada época com retomada, porque o Colab gratuito (GPU T4) interrompe sessões.
- O treino inteiro fica na GPU em float16 (~2,1 GB), e o crop é uma indexação, sem `DataLoader`. Cada configuração, com config, histórico por época, checkpoint e logits do dev, é registrada em `reports/experiments.csv`.

### 4.3 Protocolo de avaliação

- Métrica principal: **macro-F1**, que dá o mesmo peso a cada idioma e não esconde um idioma ruim atrás da média. Também reportamos acurácia, F1 por idioma, matriz de confusão e acurácia por gênero.
- Toda escolha de modelo foi feita **só pelo dev**. O **teste foi usado uma única vez**, com o modelo congelado.
- Comparação entre sistemas: **bootstrap pareado** (10.000 reamostragens de clipes) da diferença de macro-F1. O pareamento usa os mesmos clipes nos dois sistemas e isola a diferença entre os modelos.
- Calibração (E7): temperature scaling ajustado por NLL no dev; ECE com 15 bins.
- Robustez (E8): ruído branco gaussiano a 20, 10, 5 e 0 dB de SNR, somado ao áudio no pipeline C++ com semente fixa.

---

## 5. Experimentos no dev

### 5.1 E0 — baselines

| Modelo | macro-F1 | acurácia | acurácia treino | gap |
|---|---|---|---|---|
| E0.1 majoritária | 0,054 | 0,157 | — | — |
| **E0.2 MFCC + LogReg** | **0,326** | 0,335 | 0,795 | 0,46 |
| E0.3 MFCC + SVM | 0,262 | 0,291 | 1,000 | 0,71 |

| Idioma | recall (E0.2) | dev: % masculino | treino: % masculino |
|---|---|---|---|
| de_de | 0,121 | 100% | 15% |
| es_419 | 0,230 | 68% | 41% |
| pt_br | 0,391 | 100% | 29% |
| fr_fr | 0,401 | 79% | 27% |
| en_us | 0,536 | 38% | 40% |

O E0.2 fica bem acima do acaso (0,20), o que mostra que features e rótulos estão alinhados, mas o valor absoluto é baixo. O SVM ilustra o problema: ele decora o treino (100%) e generaliza pior que a regressão logística. A tabela por idioma mostra que o recall cai na proporção da mudança de gênero entre treino e dev. de_de, com o maior deslocamento (15% → 100% masculino), é o pior. en_us, com a proporção estável, é o melhor. Por gênero, a acurácia no dev é de 0,551 em vozes femininas e 0,267 em masculinas. Em fr_fr, a diferença vai de 0,984 a 0,242. A conclusão é que média e desvio dos MFCC resumem o timbre e o canal, ou seja, captam a voz e não o idioma.

### 5.2 E1 — arquiteturas

| exp_id | parâmetros | s/época (T4) | macro-F1 (3 sementes) | melhores épocas |
|---|---|---|---|---|
| E0.2 | — | — | 0,326 | — |
| E1.1 `cnn_small` | 5.013 | 5 | 0,343 ± 0,038 | 23, 1, 2 |
| E1.2 `vgg4` | 582.949 | 23 | 0,332 ± 0,030 | 1, 13, 3 |

Nenhuma CNN supera o baseline além do desvio entre sementes, e 100× mais parâmetros não muda nada: o gargalo não é a capacidade. O histórico por época mostra o motivo. A `vgg4` zera a loss de treino em 2 a 3 épocas (0,22 na época 2 e ~0 depois) enquanto a loss do dev sobe para 3–8: ela reconhece falantes, não idiomas. As melhores épocas caem quase sempre no começo do treino, e o macro-F1 do dev oscila muito entre épocas (de 0,07 a 0,35 na mesma execução). Escolher a melhor época por esse valor é otimista, e por isso o número de referência é o do teste.

Por causa desse resultado, o plano mudou: em vez de seguir comparando arquiteturas (E1.3 e E1.4 foram cortados), o esforço foi para atacar o atalho, com normalização e augmentation.

### 5.3 Normalização × augmentation (desenho 2×2)

| | sem augmentation | crop aleatório + SpecAugment |
|---|---|---|
| `global` | E1.2: 0,332 ± 0,030 | E2.5: 0,325 ± 0,031 |
| `cmvn` | **E3.1: 0,540 ± 0,021** | E2.5c: 0,477 ± 0,069 |

O CMVN por enunciado é o grande ganho: +21 pontos, cerca de 10 vezes o desvio entre sementes. Subtrair a média espectral de cada clipe remove os componentes constantes ao longo do enunciado, que são a resposta do canal e boa parte do timbre médio do falante. Sobram as variações no tempo, onde está a informação fonética.

A augmentation não ajudou. Com normalização `global` o efeito é nulo, e as 3 sementes do E2.5 escolheram a época 1. Com CMVN, piorou o resultado e aumentou a instabilidade. Uma explicação plausível é que nem o crop aleatório nem o SpecAugment removem a identidade do falante, e o crop aleatório ainda gera mais vistas dos mesmos falantes. Ressalva: só uma intensidade de augmentation foi testada, então o resultado vale para essa configuração e não para augmentation em geral.

### 5.4 Ensemble e modelo final

| Sistema | macro-F1 dev | feminino | masculino |
|---|---|---|---|
| E3.1 melhor semente (s2) | 0,559 | — | — |
| E3.1 média das sementes | 0,540 | ~0,78 | ~0,50 |
| **E3.1 ensemble (média dos logits)** | **0,591** | 0,828 | 0,546 |
| E2.5c ensemble | 0,532 | — | — |

O recall por idioma muda muito entre as sementes do E3.1. Em de_de, por exemplo, ele foi 0,003, 0,35 e 0,41. Como os erros das sementes são diferentes, a média dos logits corrige parte deles, e o ensemble supera a melhor semente isolada em 3 pontos. Decisão: exportar o ensemble do E3.1 como um único grafo ONNX (3 × 583 mil parâmetros, 6,8 MiB). Como ele foi escolhido olhando o dev, o número honesto é o do teste.

---

## 6. Resultados no teste

Os logits foram calculados **pelo pipeline C++** (WAV → log-Mel → ONNX Runtime), isto é, pelo sistema que seria implantado. Fonte: `reports/eval/report.md` e `summary.json`.

### 6.1 Métricas gerais e comparação

| split | n | macro-F1 | acurácia |
|---|---|---|---|
| dev | 1.840 | 0,591 | 0,613 |
| **teste** | **4.012** | **0,596** | **0,611** |

| E3.1 ensemble (C++) contra | macro-F1 do outro | Δ macro-F1 | IC 95% | p |
|---|---|---|---|---|
| E0.2 MFCC + LogReg | 0,332 | +0,264 | [+0,245; +0,282] | < 0,001 |
| E1.2 VGG4 sem CMVN | 0,353 | +0,244 | [+0,226; +0,261] | < 0,001 |
| E2.5c CMVN + augmentation | 0,510 | +0,087 | [+0,070; +0,103] | < 0,001 |
| E3.1 semente 2 | 0,559 | +0,037 | [+0,024; +0,051] | < 0,001 |
| E3.1 ensemble pelo torch | 0,596 | 0,000 | [0; 0] | 1,0 |

O macro-F1 no teste (0,596) é praticamente igual ao do dev (0,591), então a seleção pelo dev não foi otimista. As conclusões tiradas no dev se repetem no teste: a CNN com CMVN supera o baseline clássico, o CMVN é o fator decisivo, a augmentation atrapalha e o ensemble supera a melhor semente. A última linha é uma checagem de engenharia: o ensemble executado pelo C++ dá exatamente as mesmas previsões que o PyTorch nos 4.012 clipes.

Ressalva sobre os intervalos: o bootstrap reamostra clipes, mas os clipes de um mesmo falante não são independentes. Com poucos falantes por idioma, a incerteza real é maior do que o IC indica. As diferenças grandes (contra E0.2, E1.2 e E2.5c) resistem bem a isso. A vantagem do ensemble sobre a semente única (+0,037) é a conclusão mais frágil.

### 6.2 Por idioma

| idioma | precisão | recall | F1 | n |
|---|---|---|---|---|
| de_de | 0,616 | 0,270 | 0,376 | 862 |
| en_us | 0,531 | 0,813 | 0,643 | 647 |
| es_419 | 0,921 | 0,696 | 0,793 | 908 |
| fr_fr | 0,475 | 0,568 | 0,518 | 676 |
| pt_br | 0,588 | 0,736 | 0,653 | 919 |

Pares mais confundidos: de_de → fr_fr (27,8%), de_de → pt_br (26,7%), fr_fr → en_us (27,8%), es_419 → pt_br (21,7%), de_de → en_us (13,3%).

![Matriz de confusão no teste](reports/eval/figures/confusion_test.png)

Só a confusão es → pt é a esperada entre línguas próximas (ambas ibero-românicas). Confundir alemão com francês e português, línguas de famílias e fonologias bem diferentes, não se explica pela fonética. Isso indica que o modelo ainda usa características do falante. O alemão, com o maior deslocamento de gênero entre treino e teste, é o pior idioma (recall 0,27), assim como já acontecia no E0.

### 6.3 Por gênero

| idioma | feminino | masculino |
|---|---|---|
| de_de | — | 0,270 |
| en_us | 0,755 | 0,915 |
| es_419 | 0,977 | 0,555 |
| fr_fr | 0,971 | 0,427 |
| pt_br | — | 0,736 |
| **total** | **0,873** (n = 891) | **0,536** (n = 3.121) |

Dentro do mesmo idioma, a diferença entre gêneros chega a 54 pontos (fr_fr: 0,971 × 0,427). A exceção é en_us, o único idioma com proporção de gênero parecida entre treino e teste, e nele as vozes masculinas são até as mais bem classificadas. Comparado ao E0.2 no dev (0,551 × 0,267), o CMVN reduziu o atalho de voz, mas não o eliminou. Ressalva: como há poucos falantes por idioma, gênero e identidade do falante estão confundidos. "Masculino" pode significar "o falante X", e não um efeito do gênero em si.

### 6.4 Erros mais confiantes

A tabela no fim de `reports/eval/report.md` lista os 20 erros com maior confiança calibrada, entre 0,89 e 0,98. Não fizemos a análise auditiva desses clipes, mas o padrão na tabela é claro: 16 dos 20 são de vozes masculinas, e 9 são de francês masculino, 7 deles previstos como inglês. Os 3 erros de alemão e 2 dos 3 de português na lista vão para outro idioma distante. Isso é consistente com a hipótese de que o modelo associa um falante específico do teste a um idioma, e não com confusões fonéticas. Ouvir esses clipes e categorizar a causa (sem fala, rótulo errado, sotaque, voz) fica como trabalho futuro.

---

## 7. Calibração (E7)

| split | NLL antes → depois | ECE antes → depois |
|---|---|---|
| dev (ajuste) | 1,193 → 0,983 | 0,179 → 0,042 |
| **teste** | 1,228 → 1,008 | **0,182 → 0,025** |

Temperatura **T = 2,036**. Confiança média no teste: 0,793 → 0,619, para uma acurácia de 0,611.

| cobertura | acurácia | confiança mínima |
|---|---|---|
| 100% | 0,611 | 0,236 |
| 90% | 0,644 | 0,363 |
| 80% | 0,676 | 0,421 |
| 70% | 0,719 | 0,474 |
| 50% | 0,801 | 0,595 |

![Diagrama de confiabilidade](reports/eval/figures/reliability_test.png)
![Cobertura × acurácia](reports/eval/figures/coverage_test.png)

O modelo é superconfiante: diz 79% em média e acerta 61%. Um único escalar, ajustado no dev, reduz o ECE do teste em 7 vezes. Como dividir os logits por T não muda o argmax, as previsões e o macro-F1 continuam iguais. A temperatura foi levada para o C++: o `lid` lê o `calibration.json` e aplica T antes do softmax, então as probabilidades que ele imprime são calibradas. A curva de cobertura mostra a troca possível num produto: com rejeição por limiar, respondendo só os 50% de clipes com maior confiança, a acurácia vai de 61% para 80%.

---

## 8. Robustez a ruído (E8)

| condição | macro-F1 | acurácia | ECE (T calibrada) |
|---|---|---|---|
| limpo | 0,596 | 0,611 | 0,025 |
| 20 dB | 0,421 | 0,468 | 0,209 |
| 10 dB | 0,203 | 0,312 | 0,458 |
| 5 dB | 0,163 | 0,275 | 0,495 |
| 0 dB | 0,147 | 0,258 | 0,472 |

![Macro-F1 × SNR](reports/eval/figures/snr_test.png)

O modelo é muito frágil a ruído. Perde 17 pontos de macro-F1 já a 20 dB, um ruído leve, e a 10 dB fica perto do acaso (0,20). É o esperado: o FLEURS foi gravado em condições limpas e o E2 não teve augmentation de ruído, cortada por prazo. A calibração também não se mantém fora da distribuição de treino. O ECE volta a 0,21 a 20 dB e passa de 0,45 abaixo de 10 dB, ou seja, o modelo continua confiante enquanto erra. Ressalva: o teste usa ruído branco, com a SNR medida sobre o clipe inteiro. Ruídos reais (fala de fundo, música, reverberação) podem ter efeito diferente.

---

## 9. Implantação em C++

### 9.1 Arquitetura

| Componente | Função |
|---|---|
| `wav.cpp` | Leitor RIFF: PCM 16 bits e float 32 bits, 16 kHz, mono; recusa o resto com mensagem clara |
| `log_mel.cpp` | Crop/pad, Hann periódica, **DFT direta** (tabela de índices `(k·n) mod 400`), banco Mel HTK, log; tudo em `double` |
| `classifier.cpp` | Sessão ONNX Runtime 1.32.0; nomes e shapes lidos do modelo |
| `lid` | Executável final: idioma + probabilidades calibradas |
| `check_onnx`, `check_pipeline` | Testes de equivalência |
| `lid_logits`, `lid_bench` | Logits de um manifesto inteiro (com ruído opcional) e benchmark |

Decisões de projeto:

- **DFT direta em vez de FFT.** Com n_fft = 400, que não é potência de 2, uma FFT exigiria uma biblioteca de tamanho misto (pocketfft, FFTW). A DFT direta não tem dependências externas, e uma tabela de índices `(k·n) mod 400` busca cada cosseno numa tabela base de 400 valores sem acumular erro de recorrência. Calcular tudo em `double` e converter para `float` só no fim, como faz o `features.py`, foi o que permitiu a igualdade bit a bit.
- **Formato de entrada.** O plano inicial aceitava só PCM 16 bits, mas os WAVs do próprio FLEURS são float 32 bits, e o leitor passou a aceitar os dois. Estéreo, outras taxas de amostragem, PCM 24 bits e arquivos que não são WAV são recusados com mensagem clara. O resampling ficou fora do C++ porque é a etapa com maior risco de divergência numérica. O script `python/scripts/to_wav16k.py` converte outros formatos antes.
- **Ensemble num único grafo.** As 3 sementes e a normalização CMVN estão dentro do `.onnx`, com os pesos embutidos (`external_data=False`). O C++ não precisa saber que o modelo é um ensemble.
- **ONNX Runtime.** A versão 1.32.0 é a mesma em Python e em C++. O pacote C++ veio do NuGet porque as releases do GitHub não estavam acessíveis na rede usada. O pacote do NuGet não traz o link `libonnxruntime.so.1` exigido pelo SONAME. Sem ele, o programa compila e linka, mas falha ao iniciar.

### 9.2 Equivalência numérica

| Teste | Resultado |
|---|---|
| ONNX Runtime C++ × torch (10 fixtures, batch 10 e batch 1) | max_abs_diff 4,8e-5; argmax 10/10 |
| log-Mel C++ × Python (63 clipes, incluindo PCM 16 e clipes curtos) | **max_abs_diff = 0** |
| WAV → C++ → ONNX × torch (10 clipes) | max_abs_diff 4,8e-5; argmax 10/10 |
| macro-F1 do dev, C++ × torch (1.840 clipes) | 0,591 = 0,591 |
| previsões no teste, C++ × torch (4.012 clipes) | idênticas (Δ macro-F1 = 0) |

A verificação foi feita em etapas, separando as fontes de erro. Primeiro, só a inferência: o C++ recebe o tensor de log-Mel gerado pelo Python. Depois, só o pré-processamento: o log-Mel do C++ comparado com o do Python. Por fim, o pipeline completo. Os 4,8e-5 que restam vêm só da inferência, por diferenças de ordem de soma em float32 entre os kernels do PyTorch e do ONNX Runtime, e não mudam nenhuma previsão.

### 9.3 Benchmark

i5-13400F, WSL2 Ubuntu 24.04, GCC 13.3, ORT 1.32.0, Release, clipe de 11,8 s, batch 1, mediana de 5 processos × 200 repetições.

| | 1 thread | padrão do ORT |
|---|---|---|
| Cold start (processo → 1º resultado) | 105 ms | 79 ms |
| Criação da sessão | 28 ms | 31 ms |
| Leitura do WAV (p50) | 1,1 ms | 1,3 ms |
| log-Mel com DFT direta (p50 / p95) | 18,9 / 20,5 ms | 23,0 / 25,1 ms |
| `Session::Run` (p50 / p95) | 53,8 / 56,5 ms | 16,7 / 21,3 ms |
| **Total aquecido (p50 / p95)** | **74 / 79 ms** | **42 / 47 ms** |
| Pico de memória (RSS) | ~84 MB | ~84 MB |
| Tamanho do modelo | 6,8 MiB | 6,8 MiB |

Classificar uma janela de 5 s leva de 42 a 74 ms, de 70 a 120 vezes mais rápido que o tempo real, e o processo inteiro, da inicialização ao primeiro resultado, leva cerca de 0,1 s. Com várias threads, a inferência fica 3 vezes mais rápida, e o gargalo passa a ser o log-Mel: a DFT direta, O(N²) por frame, ocupa 26% do tempo com 1 thread e ~55% no padrão do ORT. Com as threads do ORT disputando a CPU, o log-Mel também fica ~20% mais lento (19 → 23 ms). Uma FFT reduziria essa etapa a poucos milissegundos. Como comparação informal, o PyTorch em CPU no Colab, numa máquina diferente, levou ~80 ms por clipe para cada modelo do ensemble.

---

## 10. Limitações

- **Sem identificador de falante no FLEURS.** Não dá para garantir falantes disjuntos entre os splits nem medir a variância entre falantes. O bootstrap por clipe subestima a incerteza, e o dev pequeno (~150 frases por idioma, provavelmente poucos falantes) deixa a seleção de modelo ruidosa.
- **Gênero confundido com idioma nos splits.** Mesmo com CMVN, o modelo ainda usa a voz como pista (0,87 × 0,54). Parte do macro-F1 medido reflete quais falantes estão em cada split, e não só a capacidade de reconhecer idiomas.
- **Treino só com áudio limpo.** O modelo colapsa a 10 dB de SNR, e a calibração não vale sob ruído.
- **Classificador fechado.** Não há classe "outro" nem detecção de atividade de voz, e não testamos áudio fora do escopo (outro idioma, música, silêncio). O `lid` sempre escolhe um dos 5 idiomas.
- **C++.** Não faz resampling (aceita só 16 kHz mono), usa DFT direta, tem o contrato de pré-processamento fixo no código em vez de lido do `preprocessing.json` e não verifica o hash gravado no `model.json`. O `check_pipeline` protege contra divergência, mas só quando é executado.
- **Cortes de prazo.** Ficaram de fora E1.3/E1.4 (pooling só em frequência, ResNet), E1.5 (CNN + GRU), E5 (ECAPA-TDNN zero-shot como teto), augmentation de ruído, quantização INT8 e a análise auditiva dos erros.

## 11. Trabalho futuro

- Augmentation com ruído real e reverberação, para atacar a fragilidade da seção 8, e perturbação de voz (pitch, VTLP) contra o atalho de gênero.
- Dados com mais falantes por idioma (Common Voice, VoxLingua107) e splits por falante.
- Referência pré-treinada (ECAPA-TDNN no VoxLingua107) para saber a distância até o estado da arte, e destilação dela para a CNN.
- C++: resampling, FFT (pocketfft), leitura do contrato a partir do `preprocessing.json` com verificação de hash e quantização INT8.
- Classe de rejeição ("outro") e detecção de atividade de voz, avaliadas com áudio fora do escopo.

## 12. Conclusão

O sistema final, um ensemble de 3 CNNs VGG4 com CMVN por enunciado, identifica 5 idiomas com **macro-F1 de 0,596** no teste, 26 pontos acima do baseline clássico. Ele roda em C++ em menos de 75 ms por clipe, com 6,8 MiB, e dá probabilidades calibradas. O que mais funcionou foi a normalização por enunciado (+21 pontos), seguida do ensemble (+3 pontos) e da calibração por temperatura (ECE 7 vezes menor sem mudar nenhuma previsão). Na engenharia, a verificação em etapas levou a um pré-processamento C++ igual bit a bit ao do Python e às mesmas previsões do PyTorch em todo o teste. O projeto deixou duas lições. A primeira é que, com poucos falantes por idioma, o atalho de reconhecer o falante domina o treino. Nesse cenário, mais parâmetros ou mais augmentation não ajudaram, mas remover o canal e o timbre ajudou, e métricas por subgrupo foram essenciais para enxergar o problema. A segunda é que reimplementar o pré-processamento noutra linguagem é a parte mais arriscada da implantação, e só testes de equivalência em cada etapa garantem que o modelo implantado é o mesmo que foi avaliado. As principais limitações são a dependência da voz e a fragilidade a ruído, que definem o trabalho futuro.

---

## Apêndice A — Reprodução

O modelo `lid_cnn.onnx` não fica no git: ele está anexado ao release `v1.0` do repositório (instruções e sha256 no README).

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j
./cpp/build/check_onnx models/e3_1_vgg4_cmvn_ensemble/lid_cnn.onnx models/e3_1_vgg4_cmvn_ensemble/fixtures
./cpp/build/check_pipeline ~/data/fleurs models/e3_1_vgg4_cmvn_ensemble
./cpp/build/lid models/e3_1_vgg4_cmvn_ensemble <arquivo.wav>
python/.venv/bin/python python/scripts/to_wav16k.py <áudio.mp3|ogg|flac|wav>
./cpp/bench.sh models/e3_1_vgg4_cmvn_ensemble <arquivo.wav>
```

Treino e export: `notebooks/colab.ipynb` (seções 0–5). Logits do teste dos sistemas comparados: `notebooks/colab_test_logits.ipynb`. Os arquivos `.npy` desses logits não são versionados e precisam ser gerados pelo notebook antes de rodar o bootstrap. Avaliação: `python -m lid.evaluate` (comando completo na última célula desse notebook).

## Referências

CONNEAU, A.; MA, M.; KHANUJA, S.; ZHANG, Y.; AXELROD, V.; DALMIA, S.; RIESA, J.; RIVERA, C.; BAPNA, A. FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech. In: *IEEE Spoken Language Technology Workshop (SLT)*, 2022.

DAVIS, S.; MERMELSTEIN, P. Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, v. 28, n. 4, p. 357–366, 1980.

DESPLANQUES, B.; THIENPONDT, J.; DEMUYNCK, K. ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification. In: *Interspeech*, 2020.

EFRON, B.; TIBSHIRANI, R. J. *An Introduction to the Bootstrap*. New York: Chapman & Hall, 1993.

GUO, C.; PLEISS, G.; SUN, Y.; WEINBERGER, K. Q. On Calibration of Modern Neural Networks. In: *International Conference on Machine Learning (ICML)*, 2017.

LOSHCHILOV, I.; HUTTER, F. Decoupled Weight Decay Regularization. In: *International Conference on Learning Representations (ICLR)*, 2019.

NAEINI, M. P.; COOPER, G.; HAUSKRECHT, M. Obtaining Well Calibrated Probabilities Using Bayesian Binning. In: *AAAI Conference on Artificial Intelligence*, 2015.

PARK, D. S.; CHAN, W.; ZHANG, Y.; CHIU, C.-C.; ZOPH, B.; CUBUK, E. D.; LE, Q. V. SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition. In: *Interspeech*, 2019.

PASZKE, A. et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. In: *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.

SIMONYAN, K.; ZISSERMAN, A. Very Deep Convolutional Networks for Large-Scale Image Recognition. In: *International Conference on Learning Representations (ICLR)*, 2015.

SMITH, L. N.; TOPIN, N. Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates. In: *Artificial Intelligence and Machine Learning for Multi-Domain Operations Applications*, SPIE, 2019.

VALK, J.; ALUMÄE, T. VoxLingua107: a Dataset for Spoken Language Recognition. In: *IEEE Spoken Language Technology Workshop (SLT)*, 2021.

VIIKKI, O.; LAURILA, K. Cepstral domain segmental feature vector normalization for noise robust speech recognition. *Speech Communication*, v. 25, n. 1–3, p. 133–147, 1998.

ONNX RUNTIME DEVELOPERS. *ONNX Runtime*. Disponível em: https://onnxruntime.ai. Acesso em: 29 nov. 2026.
