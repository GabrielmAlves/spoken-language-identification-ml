# Avaliação no teste — E3.1 ensemble (C++)

Gerado em 2026-11-28T18:47:24 (commit 43f3c22). Logits calculados pelo pipeline C++ (wav → log-Mel → ONNX Runtime).

## Métricas gerais

| split | n | macro_f1 | accuracy |
|---|---|---|---|
| dev | 1840 | 0.591 | 0.613 |
| teste | 4012 | 0.596 | 0.611 |

## Por idioma (teste)

| language | precision | recall | f1 | support |
|---|---|---|---|---|
| de_de | 0.616 | 0.270 | 0.376 | 862 |
| en_us | 0.531 | 0.813 | 0.643 | 647 |
| es_419 | 0.921 | 0.696 | 0.793 | 908 |
| fr_fr | 0.475 | 0.568 | 0.518 | 676 |
| pt_br | 0.588 | 0.736 | 0.653 | 919 |

Pares mais confundidos: de_de → fr_fr (240, 27.8%); de_de → pt_br (230, 26.7%); es_419 → pt_br (197, 21.7%); fr_fr → en_us (188, 27.8%); de_de → en_us (115, 13.3%)

## Por gênero (teste)

| gender | accuracy | n |
|---|---|---|
| FEMALE | 0.873 | 891 |
| MALE | 0.536 | 3121 |

Acurácia (= recall) por idioma e gênero:

| language | FEMALE | MALE |
|---|---|---|
| de_de | — | 0.270 |
| en_us | 0.755 | 0.915 |
| es_419 | 0.977 | 0.555 |
| fr_fr | 0.971 | 0.427 |
| pt_br | — | 0.736 |

## Calibração (E7)

Temperatura ajustada no dev: **T = 2.036**.

| split | NLL antes | NLL depois | ECE antes | ECE depois |
|---|---|---|---|---|
| dev | 1.193 | 0.983 | 0.179 | 0.042 |
| test | 1.228 | 1.008 | 0.182 | 0.025 |

Confiança média no teste: 0.793 → 0.619 (acurácia 0.611).

Rejeição por limiar (probabilidades calibradas):

| coverage | accuracy | min_confidence |
|---|---|---|
| 1.000 | 0.611 | 0.236 |
| 0.950 | 0.629 | 0.326 |
| 0.900 | 0.644 | 0.363 |
| 0.800 | 0.676 | 0.421 |
| 0.700 | 0.719 | 0.474 |
| 0.500 | 0.801 | 0.595 |

## Robustez a ruído branco (E8)

| condition | n | macro_f1 | accuracy | ece_calibrated |
|---|---|---|---|---|
| limpo | 4012 | 0.596 | 0.611 | 0.025 |
| 20 dB | 4012 | 0.421 | 0.468 | 0.209 |
| 10 dB | 4012 | 0.203 | 0.312 | 0.458 |
| 5 dB | 4012 | 0.163 | 0.275 | 0.495 |
| 0 dB | 4012 | 0.147 | 0.258 | 0.472 |

## Comparação com outros sistemas (bootstrap pareado)

| system | n | macro_f1 | accuracy |
|---|---|---|---|
| E3.1 ensemble (C++) | 4012 | 0.596 | 0.611 |
| E0.2 | 4012 | 0.332 | 0.332 |
| E1.2 | 4012 | 0.353 | 0.342 |
| E2.5c | 4012 | 0.510 | 0.532 |
| E3.1_s2 | 4012 | 0.559 | 0.567 |
| E3.1_torch | 4012 | 0.596 | 0.611 |

| comparado com | delta_macro_f1 | ci95_low | ci95_high | p_value | n_boot |
|---|---|---|---|---|---|
| E0.2 | 0.264 | 0.245 | 0.282 | 0.000 | 10000 |
| E1.2 | 0.244 | 0.226 | 0.261 | 0.000 | 10000 |
| E2.5c | 0.087 | 0.070 | 0.103 | 0.000 | 10000 |
| E3.1_s2 | 0.037 | 0.024 | 0.051 | 0.000 | 10000 |
| E3.1_torch | 0.000 | 0.000 | 0.000 | 1.000 | 10000 |

Δ = macro-F1 do E3.1 menos o do outro sistema; p = fração das reamostragens com Δ ≤ 0. A reamostragem é por clipe: com poucos falantes por idioma, o intervalo real é mais largo.

## Erros com maior confiança (para ouvir)

| path | language | gender | predicted | confidence |
|---|---|---|---|---|
| fr_fr/test/14679599176309841444.wav | fr_fr | MALE | en_us | 0.975 |
| fr_fr/test/1257025013625665435.wav | fr_fr | MALE | en_us | 0.957 |
| es_419/test/11332717590072579276.wav | es_419 | FEMALE | pt_br | 0.951 |
| de_de/test/9257687699868112248.wav | de_de | MALE | pt_br | 0.943 |
| fr_fr/test/4287078376450508512.wav | fr_fr | MALE | en_us | 0.935 |
| en_us/test/15505806025419963341.wav | en_us | FEMALE | de_de | 0.933 |
| pt_br/test/12609917828233595690.wav | pt_br | MALE | fr_fr | 0.928 |
| en_us/test/4872682023567074953.wav | en_us | FEMALE | fr_fr | 0.925 |
| fr_fr/test/1632334286188799969.wav | fr_fr | MALE | de_de | 0.924 |
| fr_fr/test/3924252632671298139.wav | fr_fr | MALE | en_us | 0.924 |
| fr_fr/test/6466676489005590367.wav | fr_fr | MALE | de_de | 0.924 |
| fr_fr/test/13040218266669131237.wav | fr_fr | MALE | en_us | 0.923 |
| es_419/test/16657262115858380926.wav | es_419 | MALE | pt_br | 0.922 |
| en_us/test/3529855487992513201.wav | en_us | FEMALE | fr_fr | 0.912 |
| fr_fr/test/12134016059159477965.wav | fr_fr | MALE | en_us | 0.910 |
| pt_br/test/10182869931433112315.wav | pt_br | MALE | de_de | 0.899 |
| pt_br/test/13801903606129886756.wav | pt_br | MALE | en_us | 0.895 |
| de_de/test/230273595301736083.wav | de_de | MALE | pt_br | 0.892 |
| de_de/test/5260016815738444266.wav | de_de | MALE | pt_br | 0.887 |
| fr_fr/test/8777944623865547430.wav | fr_fr | MALE | en_us | 0.886 |
